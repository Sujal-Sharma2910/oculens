#!/usr/bin/env python3
"""
OcuLens AI — Transfer Learning: JustRAIGS (exp002 clean v3.4) -> Chákṣu Official Train.zip.

Strict Zero-Leakage Protocol:
  - Uses ONLY `data/chaksu/Train.zip` for training (70%), internal validation (15%),
    and independent calibration / threshold selection (15%), stratified by (camera, label).
  - Initializes ConvNeXt-Tiny @ 384px from `artifacts/checkpoints/exp002_convnext_tiny_384_v34_clean_best.pt`.
  - Evaluates ONCE at the end on the completely held-out 336-image `data/chaksu/Test.zip`
    (single-pass + 4-view flip TTA), reporting AUROC, AUPRC, Sens@95%Spec, F1, ECE, and Brier.
  - Saves to a new checkpoint (`exp003_justraigs_to_chaksu_convnext_tiny_384_best.pt`)
    without touching `exp001`, `exp002`, or any prior Chákṣu checkpoints.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.prepare_chaksu_classification_manifest import _extract_partition_rows
from src.data.preprocessing import PreprocessConfig, preprocess_fundus_rgb, to_model_tensor_np
from src.evaluation.calibration import expected_calibration_error, fit_temperature_scaling, sigmoid_np
from src.evaluation.metrics import (
    compute_auroc,
    compute_binary_metrics,
    compute_pr_auc,
    sensitivity_at_specificity,
)
from src.models.backbones import build_model
from src.training.recovery import safe_torch_load


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_zip_preprocessed(
    zip_path: Path,
    rows: List[Dict[str, Any]],
    cfg: PreprocessConfig,
) -> np.ndarray:
    """Preprocess all RGB images from a Chákṣu ZIP into uint8 (N, H, W, 3) array in RAM."""
    imgs: List[np.ndarray] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for r in rows:
            rgb = np.asarray(Image.open(io.BytesIO(zf.read(r["image_member"]))).convert("RGB"))
            imgs.append(preprocess_fundus_rgb(rgb, cfg))
    return np.stack(imgs, axis=0)


def stratified_camera_label_split(
    rows: List[Dict[str, Any]],
    val_frac: float = 0.15,
    cal_frac: float = 0.15,
    seed: int = 42,
) -> Tuple[List[int], List[int], List[int]]:
    """Stratified train/val/cal split by (camera, label) inside Train.zip."""
    rng = np.random.default_rng(seed)
    buckets: Dict[Tuple[str, int], List[int]] = {}
    for idx, r in enumerate(rows):
        key = (str(r["camera"]), int(r["label"]))
        buckets.setdefault(key, []).append(idx)

    train_idx: List[int] = []
    val_idx: List[int] = []
    cal_idx: List[int] = []
    for key in sorted(buckets.keys()):
        idxs = np.array(buckets[key], dtype=int)
        rng.shuffle(idxs)
        n = len(idxs)
        n_val = max(1, int(round(n * val_frac))) if n >= 3 else 0
        n_cal = max(1, int(round(n * cal_frac))) if n >= 4 else 0
        val_idx.extend(idxs[:n_val].tolist())
        cal_idx.extend(idxs[n_val : n_val + n_cal].tolist())
        train_idx.extend(idxs[n_val + n_cal :].tolist())
    return sorted(train_idx), sorted(val_idx), sorted(cal_idx)


class ChaksuMemoryDataset(Dataset):
    def __init__(self, images_uint8: np.ndarray, labels: np.ndarray, augment: bool = False) -> None:
        self.images = images_uint8
        self.labels = labels.astype(np.float32)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img = self.images[idx].copy()
        if self.augment:
            if random.random() < 0.5:
                img = np.ascontiguousarray(img[:, ::-1, :])
            if random.random() < 0.5:
                img = np.ascontiguousarray(img[::-1, :, :])
            # Mild random 90-degree rotation or small brightness/contrast shift for camera invariance
            k = random.randint(0, 3)
            if k > 0:
                img = np.ascontiguousarray(np.rot90(img, k))
            alpha = random.uniform(0.88, 1.12)
            beta = random.uniform(-12.0, 12.0)
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        tensor = torch.from_numpy(to_model_tensor_np(img, normalize_imagenet=True)).float()
        return tensor, torch.tensor(self.labels[idx], dtype=torch.float32)


@torch.no_grad()
def predict_logits(
    model: nn.Module,
    images_uint8: np.ndarray,
    device: torch.device,
    batch_size: int = 16,
    use_tta: bool = False,
) -> np.ndarray:
    model.eval()
    all_logits: List[np.ndarray] = []
    n = len(images_uint8)
    for start in range(0, n, batch_size):
        chunk = images_uint8[start : start + batch_size]
        views = [chunk]
        if use_tta:
            views.append(np.ascontiguousarray(chunk[:, :, ::-1, :]))
            views.append(np.ascontiguousarray(chunk[:, ::-1, :, :]))
            views.append(np.ascontiguousarray(chunk[:, ::-1, ::-1, :]))
        view_logits = []
        for v in views:
            x = torch.from_numpy(
                np.stack([to_model_tensor_np(im, normalize_imagenet=True) for im in v])
            ).float().to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out = model(x).squeeze(-1)
            view_logits.append(out.float().cpu().numpy())
        all_logits.append(np.mean(view_logits, axis=0))
    return np.concatenate(all_logits, axis=0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tune JustRAIGS exp002 ConvNeXt-Tiny on Chákṣu Train.zip")
    parser.add_argument(
        "--pretrained-ckpt",
        type=Path,
        default=Path("artifacts/checkpoints/exp002_convnext_tiny_384_v34_clean_best.pt"),
    )
    parser.add_argument("--chaksu-dir", type=Path, default=Path("data/chaksu"))
    parser.add_argument(
        "--out-ckpt",
        type=Path,
        default=Path("artifacts/checkpoints/exp003_justraigs_to_chaksu_convnext_tiny_384_best.pt"),
    )
    parser.add_argument(
        "--out-report",
        type=Path,
        default=Path("reports/exp003_justraigs_to_chaksu_eval.json"),
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--backbone-lr", type=float, default=2e-5)
    parser.add_argument("--head-lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.02)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = PreprocessConfig(image_size=384, crop_fov=True, apply_clahe=False)

    train_zip = args.chaksu_dir / "Train.zip"
    test_zip = args.chaksu_dir / "Test.zip"
    print(f"[1/5] Loading Chákṣu Train.zip & Test.zip ({device})...")
    train_rows = _extract_partition_rows(train_zip, args.chaksu_dir, "train")
    test_rows = _extract_partition_rows(test_zip, args.chaksu_dir, "test")

    train_imgs = load_zip_preprocessed(train_zip, train_rows, cfg)
    train_labels = np.array([int(r["label"]) for r in train_rows], dtype=int)
    test_imgs = load_zip_preprocessed(test_zip, test_rows, cfg)
    test_labels = np.array([int(r["label"]) for r in test_rows], dtype=int)

    tr_idx, va_idx, ca_idx = stratified_camera_label_split(train_rows, val_frac=0.15, cal_frac=0.15, seed=args.seed)
    print(
        f"      Train.zip split -> train={len(tr_idx)} (pos={int(train_labels[tr_idx].sum())}), "
        f"val={len(va_idx)} (pos={int(train_labels[va_idx].sum())}), "
        f"cal={len(ca_idx)} (pos={int(train_labels[ca_idx].sum())}) | "
        f"Held-out Test.zip={len(test_rows)} (pos={int(test_labels.sum())})"
    )

    print(f"[2/5] Initializing ConvNeXt-Tiny from {args.pretrained_ckpt}...")
    ck = safe_torch_load(args.pretrained_ckpt, map_location="cpu")
    arch = str(ck.get("architecture", "convnext_tiny"))
    dropout = float(ck.get("dropout", 0.35))
    model = build_model(architecture=arch, pretrained=False, dropout=dropout).to(device)
    model.load_state_dict(ck["state_dict"])

    # Compute balanced positive weight strictly on Chákṣu train split
    n_pos = max(int(train_labels[tr_idx].sum()), 1)
    n_neg = max(len(tr_idx) - n_pos, 1)
    pos_weight = float(min(n_neg / n_pos, 6.0))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))

    # Separate head vs backbone parameters
    head_params = []
    backbone_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "head" in name or "classifier" in name or "fc" in name:
            head_params.append(p)
        else:
            backbone_params.append(p)
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.backbone_lr},
            {"params": head_params, "lr": args.head_lr},
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    tr_loader = DataLoader(
        ChaksuMemoryDataset(train_imgs[tr_idx], train_labels[tr_idx], augment=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    print(f"[3/5] Fine-tuning for up to {args.epochs} epochs (pos_weight={pos_weight:.2f})...")
    best_val_auroc = -1.0
    best_epoch = 0
    best_state = None
    no_improve = 0
    history: List[Dict[str, Any]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        for step, (xb, yb) in enumerate(tr_loader, 1):
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(xb).squeeze(-1)
                loss = criterion(logits, yb) / args.grad_accum
            scaler.scale(loss).backward()
            if step % args.grad_accum == 0 or step == len(tr_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            running_loss += float(loss.item() * args.grad_accum)
        scheduler.step()

        val_logits = predict_logits(model, train_imgs[va_idx], device=device, batch_size=16, use_tta=False)
        val_probs = sigmoid_np(val_logits)
        val_auroc = float(compute_auroc(train_labels[va_idx], val_probs))
        val_auprc = float(compute_pr_auc(train_labels[va_idx], val_probs))
        avg_loss = running_loss / max(len(tr_loader), 1)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_loss, 5),
                "val_auroc": round(val_auroc, 5),
                "val_auprc": round(val_auprc, 5),
            }
        )
        print(f"Epoch {epoch:02d}/{args.epochs} | loss={avg_loss:.4f} | val_auroc={val_auroc:.4f} | val_auprc={val_auprc:.4f}")

        if val_auroc > best_val_auroc + 1e-5:
            best_val_auroc = val_auroc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}, val_auroc={best_val_auroc:.4f}).")
                break

    assert best_state is not None
    model.load_state_dict(best_state)

    print("[4/5] Fitting temperature scaling & operating threshold on Chákṣu internal calibration split...")
    cal_logits = predict_logits(model, train_imgs[ca_idx], device=device, batch_size=16, use_tta=True)
    cal_temp = float(fit_temperature_scaling(cal_logits, train_labels[ca_idx]))
    cal_probs = sigmoid_np(cal_logits / max(cal_temp, 1e-6))
    cal_ece = float(expected_calibration_error(train_labels[ca_idx], cal_probs)["ece"])
    _, cal_thr95 = sensitivity_at_specificity(train_labels[ca_idx], cal_probs, target_spec=0.95)
    # Youden-J threshold strictly from calibration split
    best_j, cal_thr_j = -1.0, 0.5
    for thr in np.linspace(0.05, 0.95, 91):
        m = compute_binary_metrics(train_labels[ca_idx], cal_probs, threshold=float(thr))
        j = float(m["sensitivity"]) + float(m["specificity"]) - 1.0
        if j > best_j:
            best_j = j
            cal_thr_j = float(thr)

    args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "experiment_id": "exp003_justraigs_to_chaksu_convnext_tiny_384",
            "source_pretrained_ckpt": str(args.pretrained_ckpt),
            "architecture": arch,
            "dropout": dropout,
            "image_size": 384,
            "best_epoch": best_epoch,
            "best_val_auroc": best_val_auroc,
            "temperature": cal_temp,
            "cal_thr_youden": cal_thr_j,
            "cal_thr_95spec": float(cal_thr95),
            "state_dict": best_state,
            "history": history,
        },
        args.out_ckpt,
    )

    print("[5/5] Final lockbox evaluation on untouched official 336-image Chákṣu Test.zip...")
    eval_summary: Dict[str, Any] = {
        "experiment_id": "exp003_justraigs_to_chaksu_convnext_tiny_384",
        "pretrained_from": str(args.pretrained_ckpt),
        "checkpoint_path": str(args.out_ckpt),
        "best_epoch": best_epoch,
        "internal_val_auroc": round(best_val_auroc, 5),
        "cal_temperature": round(cal_temp, 5),
        "cal_ece": round(cal_ece, 5),
        "cal_thr_youden": round(cal_thr_j, 4),
        "cal_thr_95spec": round(float(cal_thr95), 4),
        "duration_min": round((time.time() - t0) / 60.0, 2),
        "official_test_n": int(len(test_labels)),
        "official_test_positives": int(test_labels.sum()),
    }

    for mode, use_tta in [("single_pass", False), ("tta_4view", True)]:
        te_logits = predict_logits(model, test_imgs, device=device, batch_size=16, use_tta=use_tta)
        te_probs = sigmoid_np(te_logits / max(cal_temp, 1e-6))
        s95, thr95_te = sensitivity_at_specificity(test_labels, te_probs, target_spec=0.95)
        m50 = compute_binary_metrics(test_labels, te_probs, threshold=0.50)
        mj = compute_binary_metrics(test_labels, te_probs, threshold=cal_thr_j)
        eval_summary[f"official_test_{mode}"] = {
            "auroc": round(float(compute_auroc(test_labels, te_probs)), 5),
            "auprc": round(float(compute_pr_auc(test_labels, te_probs)), 5),
            "sens_at_95_spec": round(float(s95), 5),
            "ece": float(expected_calibration_error(test_labels, te_probs)["ece"]),
            "brier": round(float(np.mean((te_probs - test_labels) ** 2)), 5),
            "at_0.50": {
                "sensitivity": round(float(m50["sensitivity"]), 5),
                "specificity": round(float(m50["specificity"]), 5),
                "f1": round(float(m50["f1"]), 5),
            },
            "at_cal_youden_thr": {
                "threshold": round(cal_thr_j, 4),
                "sensitivity": round(float(mj["sensitivity"]), 5),
                "specificity": round(float(mj["specificity"]), 5),
                "f1": round(float(mj["f1"]), 5),
            },
        }

    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(json.dumps(eval_summary, indent=2), encoding="utf-8")
    print(json.dumps(eval_summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())