#!/usr/bin/env python3
"""
OcuLens AI — High-Accuracy 384x384 Augmented OD/OC Segmentation U-Net + TTA (RTX 4050 6 GB).

Upgrades over the 256px baseline (Mean Dice 0.8068):
  - Higher resolution: 384x384 (2.25x more pixels on the Optic Cup boundary).
  - Synchronized geometric + photometric fundus augmentations (horizontal flip, +/-15 deg rotation,
    mild scale/shift, brightness/contrast jitter) applied identically to image & OD/OC masks.
  - Test-Time Augmentation (TTA: original + horizontal flip) during validation and official Test.zip eval.
  - 4-epoch chunking with durable 4-epoch milestone checkpoints, FP16 AMP, and auto-resume.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import cv2
import numpy as np
import pandas as pd

from src.data.preprocessing import PreprocessConfig, preprocess_fundus_rgb, to_model_tensor_np
from src.segmentation.dataset import _WorkerSafeZipCache, compute_dice_iou
from src.training.recovery import capture_rng_states, compute_accum_group_size, restore_rng_states, safe_torch_load
from src.utils.hpc_env import atomic_torch_save


def apply_sync_seg_augmentation(
    rgb: np.ndarray,
    od_mask: np.ndarray,
    oc_mask: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply identical geometric transforms to image & masks + photometric jitter to image only."""
    h, w = rgb.shape[:2]

    # 1. Random horizontal flip (50%)
    if rng.random() < 0.5:
        rgb = np.ascontiguousarray(rgb[:, ::-1, :])
        od_mask = np.ascontiguousarray(od_mask[:, ::-1])
        oc_mask = np.ascontiguousarray(oc_mask[:, ::-1])

    # 2. Random rotation (+/-15 deg) + mild scale (0.92..1.08) + shift (+/-4%)
    angle = float(rng.uniform(-15.0, 15.0))
    scale = float(rng.uniform(0.92, 1.08))
    tx = float(rng.uniform(-0.04, 0.04)) * w
    ty = float(rng.uniform(-0.04, 0.04)) * h
    mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
    mat[0, 2] += tx
    mat[1, 2] += ty

    rgb = cv2.warpAffine(rgb, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    od_mask = cv2.warpAffine(od_mask, mat, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    oc_mask = cv2.warpAffine(oc_mask, mat, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # 3. Mild brightness / contrast jitter on RGB only
    alpha = float(rng.uniform(0.88, 1.12))
    beta = float(rng.uniform(-12.0, 12.0))
    rgb = np.clip(rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    return rgb, od_mask, oc_mask


class AugmentedZipSegDataset:
    def __init__(
        self,
        df: pd.DataFrame,
        base_dir: Path,
        image_size: int = 384,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.base_dir = Path(base_dir)
        self.image_size = int(image_size)
        self.pp_cfg = PreprocessConfig(image_size=self.image_size, crop_fov=False, normalize_imagenet=True)
        self.augment = augment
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
        bgr = cv2.imdecode(
            np.frombuffer(self._zcache.read_member(self.base_dir / str(row["image_archive"]), str(row["image_member"])), np.uint8),
            cv2.IMREAD_COLOR,
        )
        od = cv2.imdecode(
            np.frombuffer(self._zcache.read_member(self.base_dir / str(row["od_mask_archive"]), str(row["od_mask_member"])), np.uint8),
            cv2.IMREAD_GRAYSCALE,
        )
        oc = cv2.imdecode(
            np.frombuffer(self._zcache.read_member(self.base_dir / str(row["oc_mask_archive"]), str(row["oc_mask_member"])), np.uint8),
            cv2.IMREAD_GRAYSCALE,
        )
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = preprocess_fundus_rgb(rgb, self.pp_cfg)
        od = cv2.resize(od, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)
        oc = cv2.resize(oc, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)

        if self.augment:
            rng = np.random.default_rng(self.seed + self.epoch * 100003 + idx)
            rgb, od, oc = apply_sync_seg_augmentation(rgb, od, oc, rng)

        chw = to_model_tensor_np(rgb, normalize_imagenet=True)
        masks = np.stack([(od > 127).astype(np.float32), (oc > 127).astype(np.float32)], axis=0)
        return {"image": torch.from_numpy(chw), "mask": torch.from_numpy(masks)}


def evaluate_seg_with_tta(model: Any, loader: Any, device: str, use_tta: bool = True) -> Dict[str, float]:
    import torch

    model.eval()
    od_d, od_i, od_p, od_r = [], [], [], []
    oc_d, oc_i, oc_p, oc_r = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            imgs = batch["image"].to(device)
            masks = batch["mask"].numpy()
            probs = torch.sigmoid(model(imgs))
            if use_tta:
                imgs_flip = torch.flip(imgs, dims=[3])
                probs_flip = torch.flip(torch.sigmoid(model(imgs_flip)), dims=[3])
                probs = 0.5 * (probs + probs_flip)
            preds = (probs.cpu().numpy() >= 0.5).astype(np.uint8)
            for i in range(preds.shape[0]):
                m_od = compute_dice_iou(preds[i, 0], masks[i, 0])
                m_oc = compute_dice_iou(preds[i, 1], masks[i, 1])
                od_d.append(m_od["dice"]); od_i.append(m_od["iou"]); od_p.append(m_od["precision"]); od_r.append(m_od["recall"])
                oc_d.append(m_oc["dice"]); oc_i.append(m_oc["iou"]); oc_p.append(m_oc["precision"]); oc_r.append(m_oc["recall"])
    mean_dice = 0.5 * (float(np.mean(od_d)) + float(np.mean(oc_d)))
    return {
        "od_dice": round(float(np.mean(od_d)), 5),
        "od_iou": round(float(np.mean(od_i)), 5),
        "od_precision": round(float(np.mean(od_p)), 5),
        "od_recall": round(float(np.mean(od_r)), 5),
        "oc_dice": round(float(np.mean(oc_d)), 5),
        "oc_iou": round(float(np.mean(oc_i)), 5),
        "oc_precision": round(float(np.mean(oc_p)), 5),
        "oc_recall": round(float(np.mean(oc_r)), 5),
        "mean_dice": round(mean_dice, 5),
    }


def train_seg_384(
    manifest_csv: Path = Path("artifacts/manifests/chaksu_train_val.csv"),
    test_manifest_csv: Path = Path("artifacts/manifests/chaksu_train_val_official_test.csv"),
    data_dir: Path = Path("data/chaksu"),
    checkpoint_dir: Path = Path("artifacts/checkpoints"),
    report_json: Path = Path("reports/chaksu_seg_384_test_metrics.json"),
    image_size: int = 384,
    epochs: int = 32,
    epochs_per_chunk: int = 4,
    checkpoint_every: int = 4,
    batch_size: int = 2,
    grad_accum_steps: int = 4,
    lr: float = 1e-3,
    num_workers: int = 0,
    cooldown_seconds: int = 10,
    mode: str = "all-chunks",
    seed: int = 42,
) -> Dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader
    from src.segmentation.od_oc_unet import ODOCSegmentationUNet, soft_dice_bce_loss

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_enabled = device == "cuda"

    df = pd.read_csv(manifest_csv)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    train_ds = AugmentedZipSegDataset(train_df, data_dir, image_size=image_size, augment=True, seed=seed)
    val_ds = AugmentedZipSegDataset(val_df, data_dir, image_size=image_size, augment=False, seed=seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model = ODOCSegmentationUNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled) if amp_enabled else None

    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = checkpoint_dir / f"od_oc_unet_chaksu_{image_size}_best.pt"
    latest_ckpt = checkpoint_dir / f"od_oc_unet_chaksu_{image_size}_latest.pt"

    start_epoch = 1
    best_dice = -1.0
    best_metrics: Dict[str, float] = {}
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
        best_dice = float(ck.get("best_dice", -1.0))
        best_metrics = dict(ck.get("best_val_metrics", {}))
        history = list(ck.get("history", []))
        if ck.get("rng_states"):
            restore_rng_states(ck["rng_states"])
        print(f"[RESUME] Resuming 384px Augmented U-Net from epoch {start_epoch}/{epochs} (best val Mean Dice={best_dice:.4f})")

    total_steps = len(train_loader)
    chunk_done = 0
    try:
        for epoch in range(start_epoch, epochs + 1):
            train_ds.set_epoch(epoch)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            for step_idx, batch in enumerate(train_loader, start=1):
                imgs = batch["image"].to(device)
                masks = batch["mask"].to(device)
                gdiv = compute_accum_group_size(step_idx, total_steps, grad_accum_steps)
                is_bound = (step_idx % grad_accum_steps == 0) or (step_idx == total_steps)
                if amp_enabled and scaler is not None:
                    with torch.amp.autocast("cuda", enabled=True):
                        loss = soft_dice_bce_loss(model(imgs), masks) / gdiv
                    scaler.scale(loss).backward()
                    if is_bound:
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                else:
                    loss = soft_dice_bce_loss(model(imgs), masks) / gdiv
                    loss.backward()
                    if is_bound:
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
            scheduler.step()

            vm = evaluate_seg_with_tta(model, val_loader, device, use_tta=True)
            history.append({"epoch": epoch, **vm})
            print(f"Seg384 Epoch {epoch:02d}/{epochs} | OD Dice={vm['od_dice']:.4f} | OC Dice={vm['oc_dice']:.4f} | Mean Dice={vm['mean_dice']:.4f} (TTA)")

            is_best = vm["mean_dice"] > best_dice
            if is_best:
                best_dice = vm["mean_dice"]
                best_metrics = dict(vm)

            payload = {
                "task": "od_oc_segmentation",
                "dataset_id": "chaksu",
                "architecture": "od_oc_unet",
                "image_size": image_size,
                "augmented": True,
                "tta_evaluated": True,
                "validated_segmentation": True,
                "epoch": epoch,
                "total_epochs": epochs,
                "completed": epoch >= epochs,
                "best_dice": best_dice,
                "val_metrics": vm,
                "best_val_metrics": best_metrics,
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
                print(f"[CHECKPOINT] Saved 4-epoch milestone: {m_path}")

            if device == "cuda":
                torch.cuda.empty_cache()

            chunk_done += 1
            if epoch < epochs and chunk_done >= epochs_per_chunk:
                if mode == "single-chunk":
                    return {"status": "CHUNK_COMPLETED", "last_completed_epoch": epoch, "best_val_mean_dice": best_dice}
                chunk_done = 0
                if cooldown_seconds > 0:
                    print(f"[COOLDOWN] Pausing {cooldown_seconds}s before next 4-epoch chunk...")
                    time.sleep(cooldown_seconds)

        # Final held-out evaluation on untouched 336-image Test.zip with TTA
        best_ck = safe_torch_load(best_ckpt, map_location=device)
        model.load_state_dict(best_ck["state_dict"])
        test_df = pd.read_csv(test_manifest_csv)
        test_ds = AugmentedZipSegDataset(test_df, data_dir, image_size=image_size, augment=False, seed=seed)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        try:
            tm = evaluate_seg_with_tta(model, test_loader, device, use_tta=True)
        finally:
            test_ds.close()

        result = {
            "status": "COMPLETED",
            "evaluation": "official_chaksu_test_seg_384_aug_tta",
            "image_size": image_size,
            "sample_count": int(len(test_df)),
            "best_val_mean_dice": round(best_dice, 5),
            "checkpoint": str(best_ckpt),
            "test_metrics": tm,
            "baseline_256_mean_dice": 0.80683,
            "delta_mean_dice_vs_256": round(tm["mean_dice"] - 0.80683, 5),
            "warning": "Single-dataset research evaluation on Chákṣu STAPLE masks; not clinical validation.",
        }
        report_json = Path(report_json)
        report_json.parent.mkdir(parents=True, exist_ok=True)
        report_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result
    finally:
        train_ds.close()
        val_ds.close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="High-Accuracy 384px Augmented Chákṣu Segmentation Trainer (RTX 4050)")
    parser.add_argument("--image-size", type=int, default=384)
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--epochs-per-chunk", type=int, default=4)
    parser.add_argument("--checkpoint-every", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--cooldown-seconds", type=int, default=10)
    parser.add_argument("--mode", choices=["single-chunk", "all-chunks"], default="all-chunks")
    args = parser.parse_args(argv)
    out = train_seg_384(
        image_size=args.image_size,
        epochs=args.epochs,
        epochs_per_chunk=args.epochs_per_chunk,
        checkpoint_every=args.checkpoint_every,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        lr=args.lr,
        cooldown_seconds=args.cooldown_seconds,
        mode=args.mode,
    )
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
