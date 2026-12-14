#!/usr/bin/env python3
"""
OcuLens AI — 384px Multi-Backbone Glaucoma Screening Ensemble + TTA + Optimal Threshold (RTX 4050).

Trains `convnext_tiny` (384x384) and `tf_efficientnetv2_s` (384x384) in 4-epoch chunks with FP16 AMP,
combines them with your existing trained `glaucoma_resnet50_chaksu_best.pt` (256x256), applies
horizontal-flip Test-Time Augmentation (TTA), fits ensemble temperature scaling on `calibration`,
tunes the optimal F1 threshold strictly on `val`, and evaluates once on untouched official `Test.zip`.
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

import numpy as np
import pandas as pd

from platforms.local_vscode.train_chaksu_classifier_rtx4050 import (
    ZipFundusClassificationDataset,
    train_and_evaluate_chaksu_classifier,
)
from src.evaluation.calibration import expected_calibration_error, fit_temperature_scaling, sigmoid_np
from src.evaluation.metrics import compute_binary_metrics
from src.training.recovery import safe_torch_load


def _predict_logits_tta(model: Any, loader: Any, device: str, use_tta: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    import torch

    model.eval()
    all_logits, all_y = [], []
    with torch.no_grad():
        for batch in loader:
            x = batch["image"].to(device)
            y = batch["label"].numpy()
            l1 = model(x).reshape(-1)
            if use_tta:
                l2 = model(torch.flip(x, dims=[3])).reshape(-1)
                logits = 0.5 * (l1 + l2)
            else:
                logits = l1
            all_logits.append(np.atleast_1d(logits.detach().cpu().numpy()))
            all_y.append(np.atleast_1d(y))
    return np.concatenate(all_logits), np.concatenate(all_y)


def _find_best_f1_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.15, 0.85, 71):
        m = compute_binary_metrics(y_true, probs, threshold=float(t))
        if float(m["f1"]) > best_f1:
            best_f1 = float(m["f1"])
            best_t = float(t)
    return round(best_t, 3)


def run_ensemble_upgrade(
    manifest_csv: Path = Path("artifacts/manifests/chaksu_cls_train_val_cal.csv"),
    test_manifest_csv: Path = Path("artifacts/manifests/chaksu_cls_train_val_cal_official_test.csv"),
    data_dir: Path = Path("data/chaksu"),
    checkpoint_dir: Path = Path("artifacts/checkpoints"),
    report_json: Path = Path("reports/chaksu_ensemble_test_metrics.json"),
    epochs: int = 20,
    cooldown_seconds: int = 10,
    seed: int = 42,
) -> Dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader
    from src.models.backbones import build_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint_dir = Path(checkpoint_dir)

    # 1. Train 384px ConvNeXt-Tiny & EfficientNet-B2 in 4-epoch chunks (auto-resumes if already partially/fully trained)
    specs = [
        ("convnext_tiny", 384, 4, 4, 2e-4),
        ("tf_efficientnetv2_s", 384, 4, 4, 3e-4),
    ]
    for arch, img_sz, bs, acc, lr in specs:
        print(f"\n================ Training {arch} @ {img_sz}x{img_sz} (4-epoch chunks) ================")
        train_and_evaluate_chaksu_classifier(
            manifest_csv=manifest_csv,
            test_manifest_csv=test_manifest_csv,
            data_dir=data_dir,
            checkpoint_dir=checkpoint_dir,
            report_json=Path(f"reports/chaksu_{arch}_{img_sz}_test_metrics.json"),
            architecture=arch,
            image_size=img_sz,
            epochs=epochs,
            epochs_per_chunk=4,
            checkpoint_every=4,
            batch_size=bs,
            grad_accum_steps=acc,
            lr=lr,
            num_workers=0,
            cooldown_seconds=cooldown_seconds,
            mode="all-chunks",
            seed=seed,
        )

    # 2. Load all available trained models (ResNet-50 256px + ConvNeXt-Tiny 384px + EfficientNet-B2 384px)
    members = [
        ("resnet50", checkpoint_dir / "glaucoma_resnet50_chaksu_best.pt"),
        ("convnext_tiny", checkpoint_dir / "glaucoma_convnext_tiny_chaksu_best.pt"),
        ("tf_efficientnetv2_s", checkpoint_dir / "glaucoma_tf_efficientnetv2_s_chaksu_best.pt"),
    ]
    df_all = pd.read_csv(manifest_csv)
    val_df = df_all[df_all["split"] == "val"].reset_index(drop=True)
    cal_df = df_all[df_all["split"] == "calibration"].reset_index(drop=True)
    test_df = pd.read_csv(test_manifest_csv)

    val_logits_list, cal_logits_list, test_logits_list = [], [], []
    per_model_test: Dict[str, Any] = {}
    val_y = cal_y = test_y = None

    for arch, ckpt_p in members:
        if not ckpt_p.is_file():
            continue
        ck = safe_torch_load(ckpt_p, map_location=device)
        img_sz = int(ck.get("image_size", 256))
        model = build_model(architecture=arch, pretrained=False, dropout=0.3).to(device)
        model.load_state_dict(ck["state_dict"])

        val_ds = ZipFundusClassificationDataset(val_df, data_dir, image_size=img_sz, augment=False, seed=seed)
        cal_ds = ZipFundusClassificationDataset(cal_df, data_dir, image_size=img_sz, augment=False, seed=seed)
        test_ds = ZipFundusClassificationDataset(test_df, data_dir, image_size=img_sz, augment=False, seed=seed)
        try:
            vl, val_y = _predict_logits_tta(model, DataLoader(val_ds, batch_size=4, shuffle=False), device, use_tta=True)
            cl, cal_y = _predict_logits_tta(model, DataLoader(cal_ds, batch_size=4, shuffle=False), device, use_tta=True)
            tl, test_y = _predict_logits_tta(model, DataLoader(test_ds, batch_size=4, shuffle=False), device, use_tta=True)
        finally:
            val_ds.close(); cal_ds.close(); test_ds.close()

        val_logits_list.append(vl)
        cal_logits_list.append(cl)
        test_logits_list.append(tl)

        t_single = float(fit_temperature_scaling(cl, cal_y))
        m_single = compute_binary_metrics(test_y, sigmoid_np(tl / t_single))
        per_model_test[arch] = {
            "image_size": img_sz,
            "test_auroc_tta": m_single["auroc"],
            "test_pr_auc_tta": m_single["pr_auc"],
            "test_f1_at_05": m_single["f1"],
        }

    ens_val_logits = np.mean(np.stack(val_logits_list, axis=0), axis=0)
    ens_cal_logits = np.mean(np.stack(cal_logits_list, axis=0), axis=0)
    ens_test_logits = np.mean(np.stack(test_logits_list, axis=0), axis=0)

    ens_temp = float(fit_temperature_scaling(ens_cal_logits, cal_y))
    opt_thresh = _find_best_f1_threshold(val_y, sigmoid_np(ens_val_logits / ens_temp))

    test_probs_raw = sigmoid_np(ens_test_logits)
    test_probs_cal = sigmoid_np(ens_test_logits / ens_temp)
    ens_metrics_05 = compute_binary_metrics(test_y, test_probs_cal, threshold=0.5)
    ens_metrics_opt = compute_binary_metrics(test_y, test_probs_cal, threshold=opt_thresh)
    ens_metrics_opt["ece_raw"] = round(float(expected_calibration_error(test_y, test_probs_raw)["ece"]), 5)
    ens_metrics_opt["ece_calibrated"] = round(float(expected_calibration_error(test_y, test_probs_cal)["ece"]), 5)
    ens_metrics_opt["temperature"] = round(ens_temp, 4)

    result = {
        "status": "COMPLETED",
        "evaluation": "official_chaksu_test_3model_ensemble_tta",
        "ensemble_members": list(per_model_test.keys()),
        "per_model_test_tta": per_model_test,
        "val_tuned_threshold": opt_thresh,
        "ensemble_test_metrics_at_05": ens_metrics_05,
        "ensemble_test_metrics_at_val_tuned_threshold": ens_metrics_opt,
        "baseline_resnet50_256": {"auroc": 0.8646, "pr_auc": 0.49983, "f1": 0.60606},
        "delta_vs_baseline": {
            "auroc": round(float(ens_metrics_opt["auroc"]) - 0.8646, 5),
            "pr_auc": round(float(ens_metrics_opt["pr_auc"]) - 0.49983, 5),
            "f1": round(float(ens_metrics_opt["f1"]) - 0.60606, 5),
        },
        "warning": "Single-dataset research evaluation on Chákṣu majority-vote labels; not clinical validation.",
    }
    report_json = Path(report_json)
    report_json.parent.mkdir(parents=True, exist_ok=True)
    report_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="384px 3-Model Chákṣu Glaucoma Ensemble Trainer & Evaluator (RTX 4050)")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--cooldown-seconds", type=int, default=10)
    args = parser.parse_args(argv)
    out = run_ensemble_upgrade(epochs=args.epochs, cooldown_seconds=args.cooldown_seconds)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
