#!/usr/bin/env python3
"""
OcuLens AI — Local RTX 4050 Chunked Chákṣu Glaucoma Screening Classifier Trainer & Evaluator.

Features:
  - Zero-extraction ZIP streaming directly from `data/chaksu/Train.zip` and `Test.zip`.
  - Pretrained backbone via `timm` (`resnet50` default; also supports `efficientnet_b0`, `convnext_tiny`).
  - Automatic class-imbalance `pos_weight` BCEWithLogitsLoss + FP16 AMP + gradient accumulation.
  - 4-epoch chunked training (`--epochs-per-chunk 4`, `--checkpoint-every 4`) with atomic
    `weights_only=True`-safe checkpoints and auto-resume (including CPU ByteTensor RNG safety).
  - Post-training temperature scaling on the dedicated `calibration` split.
  - Final held-out evaluation on the untouched official `Test.zip` (AUROC, AUPRC, Sensitivity @ 95% Spec,
    Specificity, F1, ECE) saved to `reports/chaksu_classifier_test_metrics.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import cv2
import numpy as np
import pandas as pd

from src.data.augmentations import AugmentationPolicy, apply_fundus_augmentation
from src.data.preprocessing import PreprocessConfig, preprocess_fundus_rgb, to_model_tensor_np
from src.evaluation.calibration import expected_calibration_error, fit_temperature_scaling, sigmoid_np
from src.evaluation.metrics import compute_binary_metrics
from src.segmentation.dataset import _WorkerSafeZipCache
from src.training.recovery import capture_rng_states, compute_accum_group_size, restore_rng_states, safe_torch_load
from src.utils.hpc_env import atomic_torch_save


class ZipFundusClassificationDataset:
    def __init__(
        self,
        df: pd.DataFrame,
        base_dir: Path,
        image_size: int = 256,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.base_dir = Path(base_dir)
        self.pp_cfg = PreprocessConfig(image_size=int(image_size), crop_fov=True, apply_clahe=False)
        self.aug = AugmentationPolicy() if augment else None
        self.seed = int(seed)
        self.epoch = 0
        self._zcache = _WorkerSafeZipCache()

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.df)

    def close(self) -> None:
        self._zcache.close()

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        import torch

        row = self.df.iloc[idx]
        arc = self.base_dir / str(row["image_archive"])
        raw = self._zcache.read_member(arc, str(row["image_member"]))
        bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Failed to decode {row['image_member']} from {arc}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = preprocess_fundus_rgb(rgb, self.pp_cfg)
        if self.aug is not None:
            rng = np.random.default_rng(self.seed + self.epoch * 100003 + idx)
            rgb = apply_fundus_augmentation(rgb, self.aug, rng)
        chw = to_model_tensor_np(rgb, normalize_imagenet=True)
        return {
            "image": torch.from_numpy(chw),
            "label": torch.tensor(float(row["label"]), dtype=torch.float32),
        }


def _predict_logits(model: Any, loader: Any, device: str) -> tuple[np.ndarray, np.ndarray]:
    import torch

    model.eval()
    all_logits, all_targets = [], []
    with torch.no_grad():
        for batch in loader:
            x = batch["image"].to(device)
            y = batch["label"].numpy()
            out = model(x).reshape(-1).detach().cpu().numpy()
            all_logits.append(np.atleast_1d(out))
            all_targets.append(np.atleast_1d(y))
    return np.concatenate(all_logits), np.concatenate(all_targets)


def train_and_evaluate_chaksu_classifier(
    manifest_csv: Path,
    test_manifest_csv: Path,
    data_dir: Path,
    checkpoint_dir: Path = Path("artifacts/checkpoints"),
    report_json: Path = Path("reports/chaksu_classifier_test_metrics.json"),
    architecture: str = "resnet50",
    image_size: int = 256,
    epochs: int = 20,
    epochs_per_chunk: int = 4,
    checkpoint_every: int = 4,
    batch_size: int = 8,
    grad_accum_steps: int = 2,
    lr: float = 3e-4,
    num_workers: int = 0,
    cooldown_seconds: int = 10,
    mode: str = "all-chunks",
    seed: int = 42,
) -> Dict[str, Any]:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from src.models.backbones import build_model

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_enabled = device == "cuda"

    df = pd.read_csv(manifest_csv)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    cal_df = df[df["split"] == "calibration"].reset_index(drop=True)

    pos_n = max(1, int((train_df["label"] == 1).sum()))
    neg_n = max(1, int((train_df["label"] == 0).sum()))
    pos_weight = float(neg_n / pos_n)

    train_ds = ZipFundusClassificationDataset(train_df, data_dir, image_size=image_size, augment=True, seed=seed)
    val_ds = ZipFundusClassificationDataset(val_df, data_dir, image_size=image_size, augment=False, seed=seed)
    cal_ds = ZipFundusClassificationDataset(cal_df, data_dir, image_size=image_size, augment=False, seed=seed)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    cal_loader = DataLoader(cal_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model = build_model(architecture=architecture, pretrained=True, dropout=0.3).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled) if amp_enabled else None

    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = checkpoint_dir / f"glaucoma_{architecture}_chaksu_best.pt"
    latest_ckpt = checkpoint_dir / f"glaucoma_{architecture}_chaksu_latest.pt"

    start_epoch = 1
    best_auroc = -1.0
    history: List[Dict[str, Any]] = []

    if latest_ckpt.is_file():
        ck = safe_torch_load(latest_ckpt, map_location=device)
        model.load_state_dict(ck["state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        if ck.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(ck["scheduler_state_dict"])
        if scaler is not None and ck.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ck["scaler_state_dict"])
        start_epoch = int(ck["epoch"]) + 1
        best_auroc = float(ck.get("best_auroc", -1.0))
        history = list(ck.get("history", []))
        if ck.get("rng_states"):
            restore_rng_states(ck["rng_states"])
        print(f"[RESUME] Resuming {architecture} from epoch {start_epoch}/{epochs} (best val AUROC={best_auroc:.4f})")

    chunk_done = 0
    total_steps = len(train_loader)
    try:
        for epoch in range(start_epoch, epochs + 1):
            train_ds.set_epoch(epoch)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            for step_idx, batch in enumerate(train_loader, start=1):
                x = batch["image"].to(device)
                y = batch["label"].to(device)
                gdiv = compute_accum_group_size(step_idx, total_steps, grad_accum_steps)
                is_bound = (step_idx % grad_accum_steps == 0) or (step_idx == total_steps)
                if amp_enabled and scaler is not None:
                    with torch.amp.autocast("cuda", enabled=True):
                        loss = criterion(model(x).reshape(-1), y) / gdiv
                    scaler.scale(loss).backward()
                    if is_bound:
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                else:
                    loss = criterion(model(x).reshape(-1), y) / gdiv
                    loss.backward()
                    if is_bound:
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
            scheduler.step()

            v_logits, v_y = _predict_logits(model, val_loader, device)
            v_probs = sigmoid_np(v_logits)
            vm = compute_binary_metrics(v_y, v_probs)
            auroc = float(vm["auroc"])
            auprc = float(vm["pr_auc"])
            history.append({"epoch": epoch, "val_auroc": auroc, "val_auprc": auprc, "val_f1": float(vm["f1"])})
            print(f"Cls Epoch {epoch:02d}/{epochs} | val AUROC={auroc:.4f} | AUPRC={auprc:.4f} | F1={vm['f1']:.4f}")

            is_best = auroc > best_auroc
            if is_best:
                best_auroc = auroc

            payload = {
                "task": "glaucoma_screening",
                "dataset_id": "chaksu",
                "architecture": architecture,
                "image_size": image_size,
                "epoch": epoch,
                "total_epochs": epochs,
                "completed": epoch >= epochs,
                "best_auroc": best_auroc,
                "val_metrics": vm,
                "history": history,
                "state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
                "rng_states": capture_rng_states(),
            }
            atomic_torch_save(payload, latest_ckpt)
            if is_best:
                atomic_torch_save(payload, best_ckpt)
            if checkpoint_every > 1 and (epoch % checkpoint_every == 0 or epoch == epochs):
                m_path = best_ckpt.with_name(f"{best_ckpt.stem}_epoch_{epoch:04d}.pt")
                atomic_torch_save(payload, m_path)
                print(f"[CHECKPOINT] Saved {checkpoint_every}-epoch milestone: {m_path}")

            if device == "cuda":
                torch.cuda.empty_cache()

            chunk_done += 1
            if epoch < epochs and chunk_done >= epochs_per_chunk:
                if mode == "single-chunk":
                    print(f"[CHUNK COMPLETED] Finished {epochs_per_chunk}-epoch chunk (epoch {epoch}/{epochs}). Re-run to continue.")
                    return {"status": "CHUNK_COMPLETED", "last_completed_epoch": epoch, "best_val_auroc": best_auroc}
                chunk_done = 0
                if cooldown_seconds > 0:
                    print(f"[COOLDOWN] Pausing {cooldown_seconds}s before next chunk...")
                    time.sleep(cooldown_seconds)

        # Calibration on dedicated calibration split + final evaluation on untouched official Test.zip
        best_ck = safe_torch_load(best_ckpt, map_location=device)
        model.load_state_dict(best_ck["state_dict"])
        cal_logits, cal_y = _predict_logits(model, cal_loader, device)
        temperature = float(fit_temperature_scaling(cal_logits, cal_y))
        best_ck["temperature"] = temperature
        atomic_torch_save(best_ck, best_ckpt)

        test_df = pd.read_csv(test_manifest_csv)
        test_ds = ZipFundusClassificationDataset(test_df, data_dir, image_size=image_size, augment=False, seed=seed)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        try:
            t_logits, t_y = _predict_logits(model, test_loader, device)
        finally:
            test_ds.close()

        t_probs_raw = sigmoid_np(t_logits)
        t_probs_cal = sigmoid_np(t_logits / temperature)
        test_metrics = compute_binary_metrics(t_y, t_probs_cal)
        test_metrics["ece_raw"] = round(float(expected_calibration_error(t_y, t_probs_raw)["ece"]), 5)
        test_metrics["ece_calibrated"] = round(float(expected_calibration_error(t_y, t_probs_cal)["ece"]), 5)
        test_metrics["temperature"] = round(temperature, 4)

        result = {
            "status": "COMPLETED",
            "evaluation": "official_chaksu_test_glaucoma_screening",
            "architecture": architecture,
            "device": device,
            "sample_count": int(len(test_df)),
            "best_val_auroc": round(best_auroc, 5),
            "checkpoint": str(best_ckpt),
            "test_metrics": test_metrics,
            "warning": "Single-dataset research evaluation on Chákṣu majority-vote labels; not clinical validation.",
        }
        report_json = Path(report_json)
        report_json.parent.mkdir(parents=True, exist_ok=True)
        report_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result
    finally:
        train_ds.close()
        val_ds.close()
        cal_ds.close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="RTX 4050 Chunked Chákṣu Glaucoma Classifier Trainer & Evaluator")
    parser.add_argument("--manifest-csv", type=Path, default=Path("artifacts/manifests/chaksu_cls_train_val_cal.csv"))
    parser.add_argument("--test-manifest-csv", type=Path, default=Path("artifacts/manifests/chaksu_cls_train_val_cal_official_test.csv"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/chaksu"))
    parser.add_argument("--architecture", type=str, default="resnet50")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--epochs-per-chunk", type=int, default=4)
    parser.add_argument("--checkpoint-every", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--cooldown-seconds", type=int, default=10)
    parser.add_argument("--mode", choices=["single-chunk", "all-chunks"], default="all-chunks")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    out = train_and_evaluate_chaksu_classifier(
        manifest_csv=args.manifest_csv,
        test_manifest_csv=args.test_manifest_csv,
        data_dir=args.data_dir,
        architecture=args.architecture,
        image_size=args.image_size,
        epochs=args.epochs,
        epochs_per_chunk=args.epochs_per_chunk,
        checkpoint_every=args.checkpoint_every,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        lr=args.lr,
        num_workers=args.num_workers,
        cooldown_seconds=args.cooldown_seconds,
        mode=args.mode,
        seed=args.seed,
    )
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
