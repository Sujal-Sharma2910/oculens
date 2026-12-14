#!/usr/bin/env python3
"""
OcuLens AI — EXP006b Multi-Center DR Trainer (APTOS + DDR, 512x512, RTX 4050 6 GB VRAM).

Upgrades over EXP006:
  1. Multi-center pooled training: APTOS 2019 (India) + DDR (147 Chinese hospitals) (~14,200 images).
  2. 512x512 input resolution (preserves tiny microaneurysms separating Grade 1 vs Grade 2).
  3. Reads pre-cached 512x512 JPEGs (~6-8x faster epochs on Windows + RTX 4050).
  4. Source- AND class-balanced sampling (prevents DDR 4:1 dominance & boosts Severe/PDR).
  5. Mild Ben Graham local-contrast augmentation (p=0.30) + photometric DG + horizontal flip only.
  6. 2-view horizontal-flip TTA + Temperature Scaling + Nelder-Mead Optimal Ordinal Thresholds.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, cohen_kappa_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from experiments.exp006.train_exp006_dr_convnext import (
    DualHeadDRModel,
    ModelEMA,
    augment_dr_fundus,
    compute_ece,
    fit_temperature_binary,
    fit_temperature_multiclass,
    seed_everything,
    to_tensor_np,
)


def apply_ben_graham_blend(rgb: np.ndarray, alpha: float = 0.35) -> np.ndarray:
    """Subtle local-contrast enhancement that highlights microaneurysms & hemorrhages across camera sensors."""
    blur = cv2.GaussianBlur(rgb, (0, 0), sigmaX=rgb.shape[1] / 30.0)
    bg = cv2.addWeighted(rgb, 4.0, blur, -4.0, 128.0)
    blended = cv2.addWeighted(rgb, 1.0 - alpha, bg, alpha, 0.0)
    return np.clip(blended, 0, 255).astype(np.uint8)


class CachedDRDataset(Dataset):
    def __init__(self, df: pd.DataFrame, train: bool = False):
        self.df = df.reset_index(drop=True)
        self.train = train
        self.path_col = "cache_path" if "cache_path" in self.df.columns else "image_path"

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        with Image.open(row[self.path_col]) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)

        if self.train:
            rng = np.random.default_rng()
            rgb = augment_dr_fundus(rgb, rng)
            if rng.random() < 0.30:
                rgb = apply_ben_graham_blend(rgb, alpha=float(rng.uniform(0.15, 0.35)))

        tensor = torch.from_numpy(to_tensor_np(rgb))
        grade = int(row["dr_grade"])
        return {
            "image": tensor,
            "grade": torch.tensor(grade, dtype=torch.long),
            "referable": torch.tensor(float(grade >= 2), dtype=torch.float32),
            "image_id": str(row["image_id"]),
        }


def apply_ordinal_thresholds(exp_grade: np.ndarray, thresholds: List[float]) -> np.ndarray:
    t0, t1, t2, t3 = sorted(thresholds)
    preds = np.zeros_like(exp_grade, dtype=np.int32)
    preds[exp_grade >= t0] = 1
    preds[exp_grade >= t1] = 2
    preds[exp_grade >= t2] = 3
    preds[exp_grade >= t3] = 4
    return preds


def fit_ordinal_thresholds(exp_grade: np.ndarray, y_true: np.ndarray) -> Tuple[List[float], float]:
    init = np.array([0.5, 1.5, 2.5, 3.5], dtype=np.float64)

    def neg_qwk(th: np.ndarray) -> float:
        if not (0.1 < th[0] < th[1] < th[2] < th[3] < 3.95):
            return 1.0
        preds = apply_ordinal_thresholds(exp_grade, th.tolist())
        return -float(cohen_kappa_score(y_true, preds, weights="quadratic"))

    res = minimize(neg_qwk, init, method="Nelder-Mead", options={"maxiter": 400})
    best_th = [round(float(x), 4) for x in sorted(res.x)]
    best_qwk = float(cohen_kappa_score(y_true, apply_ordinal_thresholds(exp_grade, best_th), weights="quadratic"))
    return best_th, best_qwk


@torch.no_grad()
def evaluate_loader_tta(model: nn.Module, loader: DataLoader, device: torch.device, use_tta: bool = True) -> Dict[str, Any]:
    model.eval()
    all_icdr, all_ref, all_grades = [], [], []
    for batch in loader:
        imgs = batch["image"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            icdr_1, ref_1 = model(imgs)
            if use_tta:
                icdr_2, ref_2 = model(torch.flip(imgs, dims=[3]))
                icdr_logits = 0.5 * (icdr_1 + icdr_2)
                ref_logit = 0.5 * (ref_1 + ref_2)
            else:
                icdr_logits, ref_logit = icdr_1, ref_1
        all_icdr.append(icdr_logits.float().cpu().numpy())
        all_ref.append(ref_logit.float().cpu().numpy())
        all_grades.append(batch["grade"].numpy())

    icdr_logits = np.concatenate(all_icdr, axis=0)
    ref_logits = np.concatenate(all_ref, axis=0)
    grades = np.concatenate(all_grades, axis=0)
    ref_labels = (grades >= 2).astype(np.int32)

    probs_5 = torch.softmax(torch.from_numpy(icdr_logits), dim=-1).numpy()
    exp_grade = (probs_5 * np.arange(5, dtype=np.float32)[None, :]).sum(axis=1)
    pred_grade_std = np.clip(np.rint(exp_grade), 0, 4).astype(np.int32)
    qwk = float(cohen_kappa_score(grades, pred_grade_std, weights="quadratic"))

    ref_probs = 0.5 * (1.0 / (1.0 + np.exp(-np.clip(ref_logits, -30, 30)))) + 0.5 * probs_5[:, 2:].sum(axis=1)
    ref_auroc = float(roc_auc_score(ref_labels, ref_probs))
    ref_auprc = float(average_precision_score(ref_labels, ref_probs))
    ref_ece = compute_ece(ref_probs, ref_labels)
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
    parser = argparse.ArgumentParser(description="Train EXP006b Multi-Center (APTOS+DDR) 512px DR model on RTX 4050.")
    parser.add_argument("--train-csv", type=Path, default=Path("experiments/exp006/artifacts/exp006b_train.csv"))
    parser.add_argument("--val-csv", type=Path, default=Path("experiments/exp006/artifacts/exp006b_val.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/exp006/artifacts"))
    parser.add_argument("--backbone", type=str, default="convnext_tiny.fb_in22k_ft_in1k_384")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--weight-decay", type=float, default=1.5e-2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[EXP006b] Device: {device} | Backbone: {args.backbone} | 512x512 Cached | Pilot: {args.pilot}")

    train_df = pd.read_csv(args.train_csv)
    val_df = pd.read_csv(args.val_csv)
    if args.pilot:
        train_df = train_df.sample(min(160, len(train_df)), random_state=args.seed).reset_index(drop=True)
        val_df = val_df.sample(min(80, len(val_df)), random_state=args.seed).reset_index(drop=True)
        args.epochs = 1

    # Joint source + class sqrt-inverse weighting so APTOS isn't overwhelmed by DDR and Severe/PDR are boosted
    pair_counts = train_df.groupby(["source", "dr_grade"]).size().to_dict()
    sample_weights = [1.0 / math.sqrt(pair_counts[(r["source"], int(r["dr_grade"]))]) for _, r in train_df.iterrows()]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    train_ds = CachedDRDataset(train_df, train=True)
    val_ds = CachedDRDataset(val_df, train=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )

    model = DualHeadDRModel(backbone_name=args.backbone, pretrained=True, drop_rate=0.30).to(device)
    ema = ModelEMA(model, decay=0.996)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == "cuda"))

    total_steps = max(1, (len(train_loader) // args.grad_accum) * args.epochs)
    warmup_steps = max(1, int(0.08 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    ce_loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    bce_loss_fn = nn.BCEWithLogitsLoss()
    grade_bins = torch.arange(5, device=device, dtype=torch.float32)

    best_path = args.out_dir / "exp006b_dr_multicenter_convnext_tiny_512_best.pt"
    rolling_path = args.out_dir / "exp006b_dr_multicenter_convnext_tiny_512_last.pt"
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
        print(f"[EXP006b] Resumed from epoch {start_epoch - 1} (best_composite={best_score:.4f})")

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
                loss = (loss_ce + 0.40 * loss_ord + 0.55 * loss_ref) / args.grad_accum

            scaler.scale(loss).backward()
            running_loss += float(loss.item() * args.grad_accum)
            n_batches += 1

            if step_idx % args.grad_accum == 0 or step_idx == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5)
                prev_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scaler.get_scale() >= prev_scale:
                    scheduler.step()
                ema.update(model)

        eval_model = ema.ema if not args.pilot else model
        val_res = evaluate_loader_tta(eval_model, val_loader, device, use_tta=True)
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

        torch.save(
            {
                "epoch": epoch,
                "backbone": args.backbone,
                "image_size": 512,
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
            probs_5_cal = torch.softmax(torch.from_numpy(val_res["icdr_logits"] / t_icdr), dim=-1).numpy()
            exp_grade_cal = (probs_5_cal * np.arange(5, dtype=np.float32)[None, :]).sum(axis=1)
            opt_th, opt_qwk = fit_ordinal_thresholds(exp_grade_cal, val_res["grades"])

            torch.save(
                {
                    "model_version": "exp006b_dr_multicenter_convnext_tiny_512_v1",
                    "backbone": args.backbone,
                    "image_size": 512,
                    "best_epoch": epoch,
                    "state_dict": eval_model.state_dict(),
                    "temperature_icdr": t_icdr,
                    "temperature_referable": t_ref,
                    "ordinal_thresholds": opt_th,
                    "val_qwk_tuned": round(opt_qwk, 4),
                    "val_metrics": row_log,
                    "icdr_classes": ["No DR", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "Proliferative DR"],
                },
                best_path,
            )
            print(
                f"  -> Saved new BEST checkpoint (composite={best_score:.4f}, "
                f"T_icdr={t_icdr:.3f}, T_ref={t_ref:.3f}, QWK_tuned={opt_qwk:.4f}, th={opt_th})"
            )

    with (args.out_dir / "exp006b_train_history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"\n[EXP006b] Done! Best checkpoint: {best_path}")


if __name__ == "__main__":
    main()
