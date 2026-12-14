#!/usr/bin/env python3
"""
OcuLens AI — exp004: Joint Multi-Center Domain-Generalization Training (JustRAIGS Replay + Chákṣu)

Hypothesis:
  exp003 lost -0.018 AUROC on unseen Spanish PAPILA due to mild catastrophic forgetting
  and domain specialization when fine-tuned exclusively on ~840 Chákṣu images with narrow
  photometric augmentation (color_shift_std=0.03).

Controlled Remedy (exp004):
  1. Initialize from exp002 (clean 76k JustRAIGS ConvNeXt-Tiny).
  2. Train jointly on Chákṣu Train (upsampled 4x) + JustRAIGS Train replay (6,000 images:
     all JustRAIGS train positives + 3,550 train negatives from splits_v3.4_seed42).
  3. Apply stronger camera/color domain-generalization augmentations (color_shift_std=0.10,
     wider brightness/contrast/gamma jitter).
  4. Select best checkpoint by mean internal validation AUROC (JustRAIGS val subset + Chákṣu val).
  5. Fit temperature scaling on pooled internal calibration splits.
  6. Evaluate strictly zero-shot on untouched Chákṣu official Test.zip (n=336) and
     unseen Spanish PAPILA (n=420 definite + 68 suspects).
"""

from __future__ import annotations

import argparse
import io
import json
import math
import random
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.prepare_chaksu_classification_manifest import _extract_partition_rows
from src.data.augmentations import AugmentationPolicy, apply_fundus_augmentation
from src.data.dataset import FundusScreeningDataset, load_manifest_df
from src.data.preprocessing import PreprocessConfig, preprocess_fundus_rgb, to_model_tensor_np
from src.evaluation.calibration import expected_calibration_error, fit_temperature_scaling, sigmoid_np
from src.evaluation.metrics import compute_auroc, compute_binary_metrics, compute_pr_auc, sensitivity_at_specificity
from src.models.backbones import build_model
from src.training.recovery import safe_torch_load


DG_AUG_POLICY = AugmentationPolicy(
    name="dg_multicenter_fundus_v2",
    hflip_prob=0.5,
    max_rotation_deg=15.0,
    max_translate_frac=0.05,
    scale_range=(0.90, 1.10),
    brightness_range=(0.75, 1.25),
    contrast_range=(0.75, 1.25),
    gamma_range=(0.78, 1.25),
    color_shift_std=0.10,
    blur_prob=0.25,
    jpeg_prob=0.30,
    jpeg_quality_range=(50, 95),
)


class ChaksuZipDataset(Dataset):
    """Worker-safe Chákṣu ZIP dataset matching FundusScreeningDataset output dict."""

    def __init__(
        self,
        zip_path: Path,
        rows: List[Dict[str, Any]],
        preprocess_cfg: PreprocessConfig,
        aug_policy: Optional[AugmentationPolicy] = None,
        seed: int = 42,
        repeat: int = 1,
    ) -> None:
        self.zip_path = Path(zip_path)
        self.rows = rows * max(1, int(repeat))
        self.preprocess_cfg = preprocess_cfg
        self.aug_policy = aug_policy
        self.seed = seed
        self.epoch = 0
        self._zf: Optional[zipfile.ZipFile] = None

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.rows)

    def _get_zf(self) -> zipfile.ZipFile:
        if self._zf is None:
            self._zf = zipfile.ZipFile(self.zip_path, "r")
        return self._zf

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.rows[idx]
        raw = self._get_zf().read(row["image_member"])
        rgb = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
        proc = preprocess_fundus_rgb(rgb, self.preprocess_cfg)
        if self.aug_policy is not None:
            rng = np.random.default_rng(self.seed + self.epoch * 100003 + idx * 97)
            proc = apply_fundus_augmentation(proc, self.aug_policy, rng)
        tensor = torch.from_numpy(to_model_tensor_np(proc, self.preprocess_cfg.normalize_imagenet)).float()
        return {"image": tensor, "image_id": str(row.get("sample_id", idx)), "source_archive": str(self.zip_path.name), "index": idx, "label": torch.tensor(int(row["label"]), dtype=torch.float32)}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evaluate_loader(model: nn.Module, loader: DataLoader, device: torch.device, use_amp: bool) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_all, labels_all = [], []
    with torch.no_grad():
        for batch in loader:
            x = batch["image"].to(device, non_blocking=True)
            with torch.amp.autocast(device_type="cuda", enabled=use_amp and device.type == "cuda"):
                lg = model(x).squeeze(-1)
            logits_all.append(lg.float().cpu().numpy())
            labels_all.append(batch["label"].numpy())
    return np.concatenate(logits_all), np.concatenate(labels_all).astype(int)


def eval_arrays(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    m50 = compute_binary_metrics(y_true, probs, threshold=0.50)
    s95, thr95 = sensitivity_at_specificity(y_true, probs, target_spec=0.95)
    return {
        "auroc": round(float(compute_auroc(y_true, probs)), 5),
        "auprc": round(float(compute_pr_auc(y_true, probs)), 5),
        "ece": round(float(expected_calibration_error(y_true, probs)["ece"]), 5),
        "brier": round(float(np.mean((probs - y_true) ** 2)), 5),
        "oracle_sens_at_95_spec": round(float(s95), 5),
        "at_0.50": {"sens": m50["sensitivity"], "spec": m50["specificity"], "f1": m50["f1"]},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="OcuLens AI — exp004 Joint Multi-Center DG Training")
    parser.add_argument("--justraigs-manifest", type=Path, default=Path("data/splits/justraigs_splits_v3.4_seed42.csv"))
    parser.add_argument("--chaksu-dir", type=Path, default=Path("data/chaksu"))
    parser.add_argument("--papila-dir", type=Path, default=Path("external_unseen_papila"))
    parser.add_argument("--init-ckpt", type=Path, default=Path("artifacts/checkpoints/exp002_convnext_tiny_384_v34_clean_best.pt"))
    parser.add_argument("--out-ckpt", type=Path, default=Path("artifacts/checkpoints/exp004_joint_multicenter_dg_convnext_tiny_384_best.pt"))
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--backbone-lr-mult", type=float, default=0.25)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--justraigs-neg-replay", type=int, default=3550)
    parser.add_argument("--chaksu-repeat", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_start = time.perf_counter()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    pp_cfg = PreprocessConfig(image_size=384, crop_fov=True, apply_clahe=False)

    print("[1/5] Preparing JustRAIGS replay (train/val/cal) & Chákṣu splits (zero test leakage)...")
    jr_df = load_manifest_df(args.justraigs_manifest)
    split_col = "split" if "split" in jr_df.columns else "partition"
    label_col = "label" if "label" in jr_df.columns else "final_label"
    image_col = "image_path" if "image_path" in jr_df.columns else "eye_id"

    jr_tr = jr_df[jr_df[split_col] == "train"].reset_index(drop=True)
    jr_tr_pos = jr_tr[jr_tr[label_col] == 1]
    jr_tr_neg = jr_tr[jr_tr[label_col] == 0].sample(n=min(args.justraigs_neg_replay, len(jr_tr[jr_tr[label_col] == 0])), random_state=args.seed)
    jr_tr_replay = pd.concat([jr_tr_pos, jr_tr_neg], ignore_index=True).sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    # Stratified internal val & cal subsets from JustRAIGS (fast per-epoch validation)
    def _strat_sample(df_sub: pd.DataFrame, n_neg: int = 1200) -> pd.DataFrame:
        p = df_sub[df_sub[label_col] == 1]
        n = df_sub[df_sub[label_col] == 0].sample(n=min(n_neg, len(df_sub[df_sub[label_col] == 0])), random_state=args.seed)
        return pd.concat([p, n], ignore_index=True)

    jr_val_sub = _strat_sample(jr_df[jr_df[split_col] == "val"].reset_index(drop=True), n_neg=1200)
    jr_cal_sub = _strat_sample(jr_df[jr_df[split_col] == "calibration"].reset_index(drop=True), n_neg=1200)

    # Chákṣu Train.zip splits (exact seed=42 match)
    ch_train_zip = args.chaksu_dir / "Train.zip"
    ch_test_zip = args.chaksu_dir / "Test.zip"
    ch_all_tr = pd.DataFrame(_extract_partition_rows(ch_train_zip, args.chaksu_dir, "train"))
    rng = np.random.default_rng(args.seed)
    ch_splits = np.array(["train"] * len(ch_all_tr), dtype=object)
    for lbl in (0, 1):
        idxs = np.where(ch_all_tr["label"].values == lbl)[0]
        perm = rng.permutation(idxs)
        n_v = max(1, int(round(len(perm) * 0.15)))
        n_c = max(1, int(round(len(perm) * 0.15)))
        ch_splits[perm[:n_v]] = "val"
        ch_splits[perm[n_v : n_v + n_c]] = "calibration"
    ch_all_tr["split"] = ch_splits

    ch_tr_rows = ch_all_tr[ch_all_tr["split"] == "train"].to_dict(orient="records")
    ch_val_rows = ch_all_tr[ch_all_tr["split"] == "val"].to_dict(orient="records")
    ch_cal_rows = ch_all_tr[ch_all_tr["split"] == "calibration"].to_dict(orient="records")
    ch_test_rows = _extract_partition_rows(ch_test_zip, args.chaksu_dir, "test")

    jr_train_ds = FundusScreeningDataset(jr_tr_replay, image_col=image_col, label_col=label_col, preprocess_cfg=pp_cfg, aug_policy=DG_AUG_POLICY, seed=args.seed)
    ch_train_ds = ChaksuZipDataset(ch_train_zip, ch_tr_rows, pp_cfg, aug_policy=DG_AUG_POLICY, seed=args.seed, repeat=args.chaksu_repeat)
    joint_train_ds = ConcatDataset([jr_train_ds, ch_train_ds])

    jr_val_ds = FundusScreeningDataset(jr_val_sub, image_col=image_col, label_col=label_col, preprocess_cfg=pp_cfg)
    jr_cal_ds = FundusScreeningDataset(jr_cal_sub, image_col=image_col, label_col=label_col, preprocess_cfg=pp_cfg)
    ch_val_ds = ChaksuZipDataset(ch_train_zip, ch_val_rows, pp_cfg)
    ch_cal_ds = ChaksuZipDataset(ch_train_zip, ch_cal_rows, pp_cfg)
    ch_test_ds = ChaksuZipDataset(ch_test_zip, ch_test_rows, pp_cfg)

    train_loader = DataLoader(joint_train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    jr_val_loader = DataLoader(jr_val_ds, batch_size=16, shuffle=False, num_workers=0)
    ch_val_loader = DataLoader(ch_val_ds, batch_size=16, shuffle=False, num_workers=0)
    jr_cal_loader = DataLoader(jr_cal_ds, batch_size=16, shuffle=False, num_workers=0)
    ch_cal_loader = DataLoader(ch_cal_ds, batch_size=16, shuffle=False, num_workers=0)
    ch_test_loader = DataLoader(ch_test_ds, batch_size=16, shuffle=False, num_workers=0)

    print(f"    Joint Train: {len(jr_train_ds)} JustRAIGS replay + {len(ch_train_ds)} Chákṣu ({args.chaksu_repeat}x) = {len(joint_train_ds)} samples/epoch")

    print("[2/5] Initializing ConvNeXt-Tiny from exp002 on", device, "...")
    ck_init = safe_torch_load(args.init_ckpt, map_location="cpu")
    model = build_model(architecture=ck_init["architecture"], pretrained=False, dropout=float(ck_init.get("dropout", 0.3))).to(device)
    model.load_state_dict(ck_init["state_dict"])

    pos_weight = torch.tensor([2.0], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    param_groups = model.parameter_groups(lr=args.lr, backbone_lr_mult=args.backbone_lr_mult)
    optimizer = torch.optim.AdamW(param_groups, weight_decay=0.02)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler(device="cuda", enabled=use_amp)

    print("[3/5] Training exp004 with DG augmentations...")
    best_score = -1.0
    best_epoch = 0
    best_state = None
    history = []

    for epoch in range(1, args.epochs + 1):
        jr_train_ds.set_epoch(epoch)
        ch_train_ds.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_batches = 0

        for step, batch in enumerate(train_loader, start=1):
            x = batch["image"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                logits = model(x).squeeze(-1)
                loss = criterion(logits, y) / args.grad_accum
            scaler.scale(loss).backward()
            running_loss += float(loss.item() * args.grad_accum)
            n_batches += 1

            if step % args.grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        scheduler.step()
        jr_v_lg, jr_v_y = evaluate_loader(model, jr_val_loader, device, use_amp)
        ch_v_lg, ch_v_y = evaluate_loader(model, ch_val_loader, device, use_amp)
        jr_auc = compute_auroc(jr_v_y, sigmoid_np(jr_v_lg))
        ch_auc = compute_auroc(ch_v_y, sigmoid_np(ch_v_lg))
        mean_auc = 0.5 * (jr_auc + ch_auc)
        avg_loss = running_loss / max(1, n_batches)

        print(f"Epoch {epoch:02d}/{args.epochs:02d} | loss={avg_loss:.4f} | jr_val_auroc={jr_auc:.4f} | chaksu_val_auroc={ch_auc:.4f} | mean_val={mean_auc:.4f}")
        history.append({"epoch": epoch, "loss": round(avg_loss, 5), "jr_val_auroc": round(jr_auc, 5), "chaksu_val_auroc": round(ch_auc, 5), "mean_val_auroc": round(mean_auc, 5)})

        if mean_auc > best_score:
            best_score = mean_auc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    print("[4/5] Fitting independent temperature scaling on pooled calibration splits...")
    jr_c_lg, jr_c_y = evaluate_loader(model, jr_cal_loader, device, use_amp)
    ch_c_lg, ch_c_y = evaluate_loader(model, ch_cal_loader, device, use_amp)
    T_cal = fit_temperature_scaling(np.concatenate([jr_c_lg, ch_c_lg]), np.concatenate([jr_c_y, ch_c_y]))

    args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "experiment_id": "exp004_joint_multicenter_dg_convnext_tiny_384",
            "architecture": ck_init["architecture"],
            "dropout": float(ck_init.get("dropout", 0.3)),
            "image_size": 384,
            "preprocess_cfg": {"image_size": 384, "crop_fov": True, "apply_clahe": False, "normalize_imagenet": True},
            "best_epoch": best_epoch,
            "temperature": T_cal,
            "cal_thr_youden": 0.50,
            "state_dict": best_state,
            "history": history,
        },
        args.out_ckpt,
    )

    print("[5/5] Zero-shot evaluation on untouched Chákṣu Test.zip (n=336) & Spanish PAPILA (n=420)...")
    ch_t_lg, ch_t_y = evaluate_loader(model, ch_test_loader, device, use_amp)
    ch_t_probs = sigmoid_np(ch_t_lg / max(T_cal, 1e-6))

    # Load PAPILA definite + suspect
    pap_dirs = sorted(args.papila_dir.glob("PapilaDB-PAPILA-*"))
    base = pap_dirs[0] if pap_dirs else args.papila_dir
    fundus_dir, clin_dir = base / "FundusImages", base / "ClinicalData"
    pap_bin, pap_sus = [], []
    for side, fname in [("OD", "patient_data_od.xlsx"), ("OS", "patient_data_os.xlsx")]:
        dfp = pd.read_excel(clin_dir / fname, header=None).iloc[3:]
        for _, row in dfp.iterrows():
            if pd.isna(row[0]) or pd.isna(row[3]):
                continue
            pid = str(row[0]).strip().lstrip("#").zfill(3)
            diag = int(row[3])
            p = fundus_dir / f"RET{pid}{side}.jpg"
            if not p.exists():
                continue
            if diag in (0, 1):
                pap_bin.append((p, diag))
            elif diag == 2:
                pap_sus.append(p)

    def _predict_paths(mdl: nn.Module, paths: List[Path], T: float) -> Tuple[np.ndarray, np.ndarray]:
        arrs = [to_model_tensor_np(preprocess_fundus_rgb(np.asarray(Image.open(p).convert("RGB")), pp_cfg)) for p in paths]
        xt = torch.from_numpy(np.stack(arrs)).float()
        lgs = []
        with torch.no_grad():
            for i in range(0, len(xt), 16):
                lgs.append(mdl(xt[i : i + 16].to(device)).squeeze(-1).cpu().numpy())
        lg = np.concatenate(lgs)
        return lg, sigmoid_np(lg / max(T, 1e-6))

    pap_lg4, pap_p4 = _predict_paths(model, [p for p, _ in pap_bin], T_cal)
    _, pap_p4_sus = _predict_paths(model, pap_sus, T_cal)
    y_pap = np.array([lbl for _, lbl in pap_bin], dtype=int)

    # Also compute zero-tuning logit ensemble (exp002 + exp004) on PAPILA
    m002 = build_model(ck_init["architecture"], pretrained=False, dropout=float(ck_init.get("dropout", 0.3))).to(device)
    m002.load_state_dict(ck_init["state_dict"]); m002.eval()
    t002 = float(ck_init.get("temperature", 1.0))
    pap_lg2, _ = _predict_paths(m002, [p for p, _ in pap_bin], t002)
    pap_ens24 = sigmoid_np(0.5 * (pap_lg2 / max(t002, 1e-6) + pap_lg4 / max(T_cal, 1e-6)))

    summary = {
        "experiment_id": "exp004_joint_multicenter_dg_convnext_tiny_384",
        "best_epoch": best_epoch,
        "cal_temperature": T_cal,
        "duration_min": round((time.perf_counter() - t_start) / 60.0, 2),
        "checkpoint_path": str(args.out_ckpt),
        "chaksu_official_test": eval_arrays(ch_t_y, ch_t_probs),
        "papila_unseen_external": {
            **eval_arrays(y_pap, pap_p4),
            "mean_prob_healthy": round(float(pap_p4[y_pap == 0].mean()), 4),
            "mean_prob_suspect": round(float(pap_p4_sus.mean()), 4),
            "mean_prob_glaucoma": round(float(pap_p4[y_pap == 1].mean()), 4),
        },
        "papila_ensemble_exp002_plus_exp004_logit": eval_arrays(y_pap, pap_ens24),
    }

    out_json = Path("artifacts/papila_audit/exp004_results.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
