#!/usr/bin/env python3
"""
OcuLens AI — EXP006 Diabetic Retinopathy Trainer & Calibrator (RTX 4050 6 GB VRAM).

Architecture:
  - Backbone: ConvNeXt-Tiny (convnext_tiny.fb_in22k_ft_in1k_384, ~106 MB checkpoint)
  - Dual Clinical Head:
      1) 5-class ICDR logits (0: No DR, 1: Mild, 2: Moderate, 3: Severe, 4: Proliferative DR)
      2) Binary Referable DR logit (ICDR >= 2, standard clinical screening cutoff)
  - Loss:
      CrossEntropy(label_smoothing=0.05) + 0.35 * SmoothL1(expected_grade, y_grade)
      + 0.50 * BCEWithLogits(referable_logit, y_referable)
      -> Simultaneously optimizes 5-grade Quadratic Weighted Kappa (QWK) AND Referable DR AUROC.
  - RTX 4050 6 GB VRAM optimizations:
      AMP FP16, batch_size=8 with grad_accum=4 (effective batch 32), EMA (decay=0.995),
      WeightedRandomSampler for rare Severe/PDR classes, Windows-safe DataLoader,
      --pilot (1-epoch sanity + real peak VRAM check), and --resume support.
  - Post-Hoc Calibration:
      Fits separate temperature scalars (T_icdr and T_referable) on the held-out APTOS
      validation fold and stores them directly in the best checkpoint.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import minimize_scalar
from sklearn.metrics import average_precision_score, cohen_kappa_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

try:
    from src.data.preprocessing import PreprocessConfig, preprocess_fundus_rgb, to_model_tensor_np
except ImportError:
    PreprocessConfig = None
    preprocess_fundus_rgb = None
    to_model_tensor_np = None

try:
    from experiments.exp005.dg_augmentations import PhotometricDGPolicy, apply_photometric_dg_augmentation
except ImportError:
    PhotometricDGPolicy = None
    apply_photometric_dg_augmentation = None


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def crop_fundus_fov_fallback(rgb: np.ndarray, image_size: int = 384) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mask = gray > 10
    if mask.mean() > 0.05:
        ys, xs = np.where(mask)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        rgb = rgb[y0:y1, x0:x1]
    return cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)


def preprocess_rgb(rgb: np.ndarray, image_size: int = 384) -> np.ndarray:
    if preprocess_fundus_rgb is not None and PreprocessConfig is not None:
        return preprocess_fundus_rgb(rgb, PreprocessConfig(image_size=image_size, crop_fov=True))
    return crop_fundus_fov_fallback(rgb, image_size=image_size)


def to_tensor_np(rgb_u8: np.ndarray) -> np.ndarray:
    if to_model_tensor_np is not None:
        return to_model_tensor_np(rgb_u8)
    arr = rgb_u8.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(arr, (2, 0, 1)).astype(np.float32)


def augment_dr_fundus(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Ophthalmic-safe DR augmentations: horizontal flip ONLY (no vflip), mild rotation, color/contrast jitter."""
    out = rgb.copy()
    h, w = out.shape[:2]

    # Horizontal flip (OD <-> OS symmetry)
    if rng.random() < 0.5:
        out = np.ascontiguousarray(out[:, ::-1, :])

    # Mild rotation & zoom (+/- 15 deg, 0.92-1.08x)
    angle = float(rng.uniform(-15.0, 15.0))
    scale = float(rng.uniform(0.93, 1.07))
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    out = cv2.warpAffine(out, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))

    # Reuse EXP005 photometric DG if available, else clean brightness/contrast/gamma jitter
    if apply_photometric_dg_augmentation is not None and PhotometricDGPolicy is not None:
        out = apply_photometric_dg_augmentation(out, PhotometricDGPolicy(), rng=rng)
    else:
        alpha = float(rng.uniform(0.88, 1.12))
        beta = float(rng.uniform(-12.0, 12.0))
        out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        if rng.random() < 0.35:
            gamma = float(rng.uniform(0.85, 1.18))
            lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8)
            out = cv2.LUT(out, lut)

    return out


class DRFundusDataset(Dataset):
    def __init__(self, df: pd.DataFrame, image_size: int = 384, train: bool = False, seed: int = 42):
        self.df = df.reset_index(drop=True)
        self.image_size = image_size
        self.train = train
        self.seed = seed

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        img_path = Path(row["image_path"])
        with Image.open(img_path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)

        proc = preprocess_rgb(rgb, image_size=self.image_size)
        if self.train:
            rng = np.random.default_rng()
            proc = augment_dr_fundus(proc, rng)

        tensor = torch.from_numpy(to_tensor_np(proc))
        grade = int(row["dr_grade"])
        referable = float(grade >= 2)
        return {
            "image": tensor,
            "grade": torch.tensor(grade, dtype=torch.long),
            "referable": torch.tensor(referable, dtype=torch.float32),
            "image_id": str(row["image_id"]),
        }


class DualHeadDRModel(nn.Module):
    """ConvNeXt-Tiny backbone with 5-class ICDR head + binary Referable DR head."""

    def __init__(self, backbone_name: str = "convnext_tiny.fb_in22k_ft_in1k_384", pretrained: bool = True, drop_rate: float = 0.25):
        super().__init__()
        self.backbone_name = backbone_name
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0, drop_rate=drop_rate)
        feat_dim = self.backbone.num_features
        self.dropout = nn.Dropout(p=drop_rate)
        self.icdr_head = nn.Linear(feat_dim, 5)
        self.referable_head = nn.Linear(feat_dim, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.backbone(x)
        feat = self.dropout(feat)
        icdr_logits = self.icdr_head(feat)
        ref_logit = self.referable_head(feat).squeeze(-1)
        return icdr_logits, ref_logit


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(msd[k])


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if mask.any():
            acc = labels[mask].mean()
            conf = probs[mask].mean()
            ece += (mask.sum() / n) * abs(acc - conf)
    return float(ece)


def fit_temperature_binary(logits: np.ndarray, labels: np.ndarray) -> float:
    y = labels.astype(np.float64)
    z = logits.astype(np.float64)

    def nll(t: float) -> float:
        s = z / t
        loss = np.maximum(s, 0) - s * y + np.log1p(np.exp(-np.abs(s)))
        return float(np.mean(loss))

    res = minimize_scalar(nll, bounds=(0.25, 6.0), method="bounded")
    return float(res.x)


def fit_temperature_multiclass(logits: np.ndarray, labels: np.ndarray) -> float:
    t_logits = torch.from_numpy(logits.astype(np.float32))
    t_labels = torch.from_numpy(labels.astype(np.int64))

    def nll(t: float) -> float:
        return float(F.cross_entropy(t_logits / t, t_labels).item())

    res = minimize_scalar(nll, bounds=(0.25, 6.0), method="bounded")
    return float(res.x)


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, Any]:
    model.eval()
    all_icdr_logits, all_ref_logits, all_grades = [], [], []
    for batch in loader:
        imgs = batch["image"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            icdr_logits, ref_logit = model(imgs)
        all_icdr_logits.append(icdr_logits.float().cpu().numpy())
        all_ref_logits.append(ref_logit.float().cpu().numpy())
        all_grades.append(batch["grade"].numpy())

    icdr_logits = np.concatenate(all_icdr_logits, axis=0)
    ref_logits = np.concatenate(all_ref_logits, axis=0)
    grades = np.concatenate(all_grades, axis=0)
    ref_labels = (grades >= 2).astype(np.int32)

    probs_5 = torch.softmax(torch.from_numpy(icdr_logits), dim=-1).numpy()
    exp_grade = (probs_5 * np.arange(5, dtype=np.float32)[None, :]).sum(axis=1)
    pred_grade = np.clip(np.rint(exp_grade), 0, 4).astype(np.int32)
    qwk = float(cohen_kappa_score(grades, pred_grade, weights="quadratic"))

    # Blend direct referable head + sum(probs[2..4]) for robust screening score
    ref_probs_head = 1.0 / (1.0 + np.exp(-np.clip(ref_logits, -30, 30)))
    ref_probs_icdr = probs_5[:, 2:].sum(axis=1)
    ref_probs_blend = 0.5 * ref_probs_head + 0.5 * ref_probs_icdr

    ref_auroc = float(roc_auc_score(ref_labels, ref_probs_blend))
    ref_auprc = float(average_precision_score(ref_labels, ref_probs_blend))
    ref_ece = compute_ece(ref_probs_blend, ref_labels)
    composite = 0.5 * qwk + 0.5 * ref_auroc

    return {
        "qwk": qwk,
        "ref_auroc": ref_auroc,
        "ref_auprc": ref_auprc,
        "ref_ece": ref_ece,
        "composite": composite,
        "icdr_logits": icdr_logits,
        "ref_logits": ref_logits,
        "grades": grades,
        "ref_labels": ref_labels,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train EXP006 ConvNeXt-Tiny 384 Dual-Head DR model on RTX 4050.")
    parser.add_argument("--train-csv", type=Path, default=Path("experiments/exp006/artifacts/aptos_train.csv"))
    parser.add_argument("--val-csv", type=Path, default=Path("experiments/exp006/artifacts/aptos_val.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/exp006/artifacts"))
    parser.add_argument("--backbone", type=str, default="convnext_tiny.fb_in22k_ft_in1k_384")
    parser.add_argument("--image-size", type=int, default=384)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pilot", action="store_true", help="Run a fast 1-epoch sanity check and measure peak VRAM.")
    parser.add_argument("--resume", action="store_true", help="Resume from rolling checkpoint if present.")
    args = parser.parse_args()

    seed_everything(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[EXP006] Device: {device} | Backbone: {args.backbone} | Size: {args.image_size} | Pilot: {args.pilot}")

    train_df = pd.read_csv(args.train_csv)
    val_df = pd.read_csv(args.val_csv)
    if args.pilot:
        train_df = train_df.sample(min(128, len(train_df)), random_state=args.seed).reset_index(drop=True)
        val_df = val_df.sample(min(64, len(val_df)), random_state=args.seed).reset_index(drop=True)
        args.epochs = 1

    # Class-balanced sampler (sqrt-inverse frequency to boost Severe/PDR without overfitting)
    counts = train_df["dr_grade"].value_counts().to_dict()
    sample_weights = [1.0 / math.sqrt(counts[int(g)]) for g in train_df["dr_grade"]]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    train_ds = DRFundusDataset(train_df, image_size=args.image_size, train=True, seed=args.seed)
    val_ds = DRFundusDataset(val_df, image_size=args.image_size, train=False, seed=args.seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = DualHeadDRModel(backbone_name=args.backbone, pretrained=True).to(device)
    ema = ModelEMA(model, decay=0.995)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == "cuda"))

    total_steps = max(1, (len(train_loader) // args.grad_accum) * args.epochs)
    warmup_steps = max(1, int(0.1 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    ce_loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    bce_loss_fn = nn.BCEWithLogitsLoss()
    grade_bins = torch.arange(5, device=device, dtype=torch.float32)

    best_path = args.out_dir / "exp006_dr_convnext_tiny_384_best.pt"
    rolling_path = args.out_dir / "exp006_dr_convnext_tiny_384_last.pt"
    start_epoch = 1
    best_score = -1.0
    history: List[Dict[str, Any]] = []

    if args.resume and rolling_path.exists():
        ckpt = torch.load(rolling_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        ema.ema.load_state_dict(ckpt["ema_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_score = float(ckpt.get("best_score", -1.0))
        history = ckpt.get("history", [])
        print(f"[EXP006] Resumed from epoch {start_epoch - 1} (best_composite={best_score:.4f})")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_batches = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            imgs = batch["image"].to(device, non_blocking=True)
            grades = batch["grade"].to(device, non_blocking=True)
            refs = batch["referable"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                icdr_logits, ref_logit = model(imgs)
                loss_ce = ce_loss_fn(icdr_logits, grades)
                probs = torch.softmax(icdr_logits, dim=-1)
                exp_grade = (probs * grade_bins).sum(dim=-1)
                loss_ord = F.smooth_l1_loss(exp_grade, grades.float())
                loss_ref = bce_loss_fn(ref_logit, refs)
                loss = (loss_ce + 0.35 * loss_ord + 0.50 * loss_ref) / args.grad_accum

            scaler.scale(loss).backward()
            running_loss += float(loss.item() * args.grad_accum)
            n_batches += 1

            if step_idx % args.grad_accum == 0 or step_idx == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                ema.update(model)

        eval_model = ema.ema if not args.pilot else model
        val_res = evaluate_loader(eval_model, val_loader, device)
        elapsed = time.perf_counter() - t0
        peak_gb = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0

        row_log = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(1, n_batches), 4),
            "val_qwk": round(val_res["qwk"], 4),
            "val_ref_auroc": round(val_res["ref_auroc"], 4),
            "val_ref_auprc": round(val_res["ref_auprc"], 4),
            "val_ref_ece": round(val_res["ref_ece"], 4),
            "composite": round(val_res["composite"], 4),
            "peak_vram_gb": round(peak_gb, 2),
            "epoch_sec": round(elapsed, 1),
        }
        history.append(row_log)
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | loss={row_log['train_loss']:.4f} | "
            f"QWK={row_log['val_qwk']:.4f} | RefAUROC={row_log['val_ref_auroc']:.4f} | "
            f"ECE={row_log['val_ref_ece']:.4f} | VRAM={row_log['peak_vram_gb']:.2f}GB | {row_log['epoch_sec']:.1f}s"
        )

        # Save rolling checkpoint
        torch.save(
            {
                "epoch": epoch,
                "backbone": args.backbone,
                "image_size": args.image_size,
                "state_dict": model.state_dict(),
                "ema_state_dict": ema.ema.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_score": max(best_score, val_res["composite"]),
                "history": history,
            },
            rolling_path,
        )

        if val_res["composite"] > best_score:
            best_score = val_res["composite"]
            t_icdr = fit_temperature_multiclass(val_res["icdr_logits"], val_res["grades"])
            t_ref = fit_temperature_binary(val_res["ref_logits"], val_res["ref_labels"])
            torch.save(
                {
                    "model_version": "exp006_dr_convnext_tiny_384_v1",
                    "backbone": args.backbone,
                    "image_size": args.image_size,
                    "best_epoch": epoch,
                    "state_dict": eval_model.state_dict(),
                    "temperature_icdr": t_icdr,
                    "temperature_referable": t_ref,
                    "val_metrics": row_log,
                    "icdr_classes": ["No DR", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "Proliferative DR"],
                },
                best_path,
            )
            print(f"  -> Saved new BEST checkpoint (composite={best_score:.4f}, T_icdr={t_icdr:.3f}, T_ref={t_ref:.3f})")

    with (args.out_dir / "exp006_train_history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"\n[EXP006] Done! Best checkpoint: {best_path}")


if __name__ == "__main__":
    main()
