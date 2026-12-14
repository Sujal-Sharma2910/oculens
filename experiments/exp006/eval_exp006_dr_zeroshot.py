#!/usr/bin/env python3
"""
OcuLens AI — EXP006 External Zero-Shot Lockbox Evaluator (Messidor-2 + IDRiD).

Evaluates the calibrated EXP006 ConvNeXt-Tiny DR model strictly zero-shot on:
  - Messidor-2 (French clinical cohort)
  - IDRiD (Indian clinical cohort)

Reports with 1,000x bootstrap 95% CIs:
  - 5-Grade ICDR Quadratic Weighted Kappa (QWK)
  - Referable DR (>= Grade 2) AUROC, AUPRC, F1@0.50, Sensitivity@90%Spec, Sensitivity@95%Spec
  - Vision-Threatening DR (>= Grade 3) AUROC
  - Calibration: ECE (15-bin) & Brier Score (raw vs. temperature-calibrated)
  - 5-Grade Severity Monotonicity (mean predicted Referable DR prob per ICDR grade 0..4)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, cohen_kappa_score, f1_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from experiments.exp006.train_exp006_dr_convnext import DRFundusDataset, DualHeadDRModel, compute_ece


def bootstrap_ci(y_true: np.ndarray, y_score: np.ndarray, fn, n_boot: int = 1000, seed: int = 42) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        vals.append(float(fn(y_true[idx], y_score[idx])))
    if not vals:
        return (float("nan"), float("nan"))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def sens_at_spec(y_true: np.ndarray, y_score: np.ndarray, target_spec: float) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    spec = 1.0 - fpr
    valid = np.where(spec >= target_spec)[0]
    return float(tpr[valid].max()) if len(valid) > 0 else 0.0


@torch.no_grad()
def evaluate_cohort(
    model: DualHeadDRModel,
    csv_path: Path,
    cohort_name: str,
    image_size: int,
    t_icdr: float,
    t_ref: float,
    device: torch.device,
    batch_size: int = 16,
    num_workers: int = 2,
) -> Dict[str, Any]:
    df = pd.read_csv(csv_path)
    ds = DRFundusDataset(df, image_size=image_size, train=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))

    all_icdr, all_ref, all_grades = [], [], []
    model.eval()
    for batch in loader:
        imgs = batch["image"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            icdr_logits, ref_logit = model(imgs)
        all_icdr.append(icdr_logits.float().cpu().numpy())
        all_ref.append(ref_logit.float().cpu().numpy())
        all_grades.append(batch["grade"].numpy())

    icdr_logits = np.concatenate(all_icdr, axis=0)
    ref_logits = np.concatenate(all_ref, axis=0)
    grades = np.concatenate(all_grades, axis=0)
    ref_y = (grades >= 2).astype(np.int32)
    vt_y = (grades >= 3).astype(np.int32)

    # Uncalibrated vs calibrated
    probs_5_raw = torch.softmax(torch.from_numpy(icdr_logits), dim=-1).numpy()
    probs_5_cal = torch.softmax(torch.from_numpy(icdr_logits / t_icdr), dim=-1).numpy()

    ref_raw = 0.5 * (1.0 / (1.0 + np.exp(-np.clip(ref_logits, -30, 30)))) + 0.5 * probs_5_raw[:, 2:].sum(axis=1)
    ref_cal = 0.5 * (1.0 / (1.0 + np.exp(-np.clip(ref_logits / t_ref, -30, 30)))) + 0.5 * probs_5_cal[:, 2:].sum(axis=1)
    vt_cal = probs_5_cal[:, 3:].sum(axis=1)

    exp_grade = (probs_5_cal * np.arange(5, dtype=np.float32)[None, :]).sum(axis=1)
    pred_grade = np.clip(np.rint(exp_grade), 0, 4).astype(np.int32)

    qwk = float(cohen_kappa_score(grades, pred_grade, weights="quadratic"))
    qwk_ci = bootstrap_ci(grades, pred_grade, lambda a, b: cohen_kappa_score(a, b, weights="quadratic"))

    ref_auroc = float(roc_auc_score(ref_y, ref_cal))
    ref_auroc_ci = bootstrap_ci(ref_y, ref_cal, roc_auc_score)
    ref_auprc = float(average_precision_score(ref_y, ref_cal))
    ref_f1 = float(f1_score(ref_y, (ref_cal >= 0.5).astype(np.int32)))

    vt_auroc = float(roc_auc_score(vt_y, vt_cal)) if len(np.unique(vt_y)) == 2 else float("nan")

    mono = {}
    for g in range(5):
        m = grades == g
        if m.any():
            mono[f"grade_{g}"] = {"n": int(m.sum()), "mean_ref_prob": round(float(ref_cal[m].mean()), 4)}

    return {
        "cohort": cohort_name,
        "n_images": int(len(df)),
        "referable_prevalence": round(float(ref_y.mean()), 4),
        "qwk": round(qwk, 4),
        "qwk_95ci": [round(qwk_ci[0], 4), round(qwk_ci[1], 4)],
        "referable_auroc": round(ref_auroc, 4),
        "referable_auroc_95ci": [round(ref_auroc_ci[0], 4), round(ref_auroc_ci[1], 4)],
        "referable_auprc": round(ref_auprc, 4),
        "referable_f1_at_050": round(ref_f1, 4),
        "sens_at_90_spec": round(sens_at_spec(ref_y, ref_cal, 0.90), 4),
        "sens_at_95_spec": round(sens_at_spec(ref_y, ref_cal, 0.95), 4),
        "vt_dr_auroc": round(vt_auroc, 4) if not np.isnan(vt_auroc) else None,
        "ece_raw": round(compute_ece(ref_raw, ref_y), 4),
        "ece_calibrated": round(compute_ece(ref_cal, ref_y), 4),
        "brier_raw": round(float(brier_score_loss(ref_y, ref_raw)), 4),
        "brier_calibrated": round(float(brier_score_loss(ref_y, ref_cal)), 4),
        "grade_monotonicity": mono,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot evaluation of EXP006 DR model on Messidor-2 and IDRiD.")
    parser.add_argument("--checkpoint", type=Path, default=Path("experiments/exp006/artifacts/exp006_dr_convnext_tiny_384_best.pt"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("experiments/exp006/artifacts"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    backbone = ckpt.get("backbone", "convnext_tiny.fb_in22k_ft_in1k_384")
    image_size = int(ckpt.get("image_size", 384))
    t_icdr = float(ckpt.get("temperature_icdr", 1.0))
    t_ref = float(ckpt.get("temperature_referable", 1.0))

    model = DualHeadDRModel(backbone_name=backbone, pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    results = []
    for name, fname in [("Messidor-2 (Zero-Shot)", "messidor2_lockbox.csv"), ("IDRiD (Zero-Shot)", "idrid_lockbox.csv")]:
        p = args.artifacts_dir / fname
        if p.exists():
            res = evaluate_cohort(model, p, name, image_size, t_icdr, t_ref, device, args.batch_size, args.num_workers)
            results.append(res)
            print(
                f"\n[{name}] n={res['n_images']} | QWK={res['qwk']:.4f} {res['qwk_95ci']} | "
                f"Ref-DR AUROC={res['referable_auroc']:.4f} {res['referable_auroc_95ci']} | "
                f"AUPRC={res['referable_auprc']:.4f} | ECE={res['ece_calibrated']:.4f} (raw {res['ece_raw']:.4f}) | "
                f"Brier={res['brier_calibrated']:.4f}"
            )
            print("  Monotonicity:", {k: v["mean_ref_prob"] for k, v in res["grade_monotonicity"].items()})

    out_json = args.artifacts_dir / "exp006_zeroshot_report.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "checkpoint": str(args.checkpoint),
                "model_version": ckpt.get("model_version"),
                "temperature_icdr": t_icdr,
                "temperature_referable": t_ref,
                "cohorts": results,
            },
            f,
            indent=2,
        )
    print(f"\nSaved zero-shot evaluation report -> {out_json}")


if __name__ == "__main__":
    main()
