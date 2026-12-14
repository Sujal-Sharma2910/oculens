#!/usr/bin/env python3
"""
OcuLens AI — EXP006b External Zero-Shot Lockbox Evaluator (Messidor-2 + IDRiD) with 2-View TTA.

Compares EXP006b (APTOS + DDR, 512px, TTA + Ordinal Thresholds) directly against
your previous EXP006 (APTOS-only, 384px) baseline on the exact same locked cohorts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, cohen_kappa_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from experiments.exp006.eval_exp006_dr_zeroshot import bootstrap_ci, sens_at_spec
from experiments.exp006.train_exp006_dr_convnext import DualHeadDRModel, compute_ece
from experiments.exp006.train_exp006b_multicenter_512 import CachedDRDataset, apply_ordinal_thresholds


@torch.no_grad()
def evaluate_cohort_tta(
    model: DualHeadDRModel,
    csv_path: Path,
    cohort_name: str,
    t_icdr: float,
    t_ref: float,
    ordinal_thresholds: List[float],
    device: torch.device,
    batch_size: int = 16,
    num_workers: int = 4,
) -> Dict[str, Any]:
    df = pd.read_csv(csv_path)
    ds = CachedDRDataset(df, train=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))

    all_icdr, all_ref, all_grades = [], [], []
    model.eval()
    for batch in loader:
        imgs = batch["image"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            icdr_1, ref_1 = model(imgs)
            icdr_2, ref_2 = model(torch.flip(imgs, dims=[3]))
            icdr_logits = 0.5 * (icdr_1 + icdr_2)
            ref_logit = 0.5 * (ref_1 + ref_2)
        all_icdr.append(icdr_logits.float().cpu().numpy())
        all_ref.append(ref_logit.float().cpu().numpy())
        all_grades.append(batch["grade"].numpy())

    icdr_logits = np.concatenate(all_icdr, axis=0)
    ref_logits = np.concatenate(all_ref, axis=0)
    grades = np.concatenate(all_grades, axis=0)
    ref_y = (grades >= 2).astype(np.int32)
    vt_y = (grades >= 3).astype(np.int32)

    probs_5_raw = torch.softmax(torch.from_numpy(icdr_logits), dim=-1).numpy()
    probs_5_cal = torch.softmax(torch.from_numpy(icdr_logits / t_icdr), dim=-1).numpy()

    ref_raw = 0.5 * (1.0 / (1.0 + np.exp(-np.clip(ref_logits, -30, 30)))) + 0.5 * probs_5_raw[:, 2:].sum(axis=1)
    ref_cal = 0.5 * (1.0 / (1.0 + np.exp(-np.clip(ref_logits / t_ref, -30, 30)))) + 0.5 * probs_5_cal[:, 2:].sum(axis=1)
    vt_cal = probs_5_cal[:, 3:].sum(axis=1)

    exp_grade = (probs_5_cal * np.arange(5, dtype=np.float32)[None, :]).sum(axis=1)
    pred_std = np.clip(np.rint(exp_grade), 0, 4).astype(np.int32)
    pred_opt = apply_ordinal_thresholds(exp_grade, ordinal_thresholds)

    qwk_std = float(cohen_kappa_score(grades, pred_std, weights="quadratic"))
    qwk_opt = float(cohen_kappa_score(grades, pred_opt, weights="quadratic"))
    qwk_ci = bootstrap_ci(grades, pred_opt, lambda a, b: cohen_kappa_score(a, b, weights="quadratic"))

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
        "qwk_std": round(qwk_std, 4),
        "qwk_tuned": round(qwk_opt, 4),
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
        "brier_calibrated": round(float(brier_score_loss(ref_y, ref_cal)), 4),
        "grade_monotonicity": mono,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot evaluation of EXP006b Multi-Center 512px DR model.")
    parser.add_argument("--checkpoint", type=Path, default=Path("experiments/exp006/artifacts/exp006b_dr_multicenter_convnext_tiny_512_best.pt"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("experiments/exp006/artifacts"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = DualHeadDRModel(backbone_name=ckpt["backbone"], pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    t_icdr = float(ckpt.get("temperature_icdr", 1.0))
    t_ref = float(ckpt.get("temperature_referable", 1.0))
    opt_th = ckpt.get("ordinal_thresholds", [0.5, 1.5, 2.5, 3.5])

    results = []
    for name, fname in [("Messidor-2 (Zero-Shot)", "messidor2_lockbox_512.csv"), ("IDRiD (Zero-Shot)", "idrid_lockbox_512.csv")]:
        p = args.artifacts_dir / fname
        if p.exists():
            res = evaluate_cohort_tta(model, p, name, t_icdr, t_ref, opt_th, device, args.batch_size, args.num_workers)
            results.append(res)
            print(
                f"\n[{name}] n={res['n_images']} | QWK={res['qwk_tuned']:.4f} (std {res['qwk_std']:.4f}) {res['qwk_95ci']} | "
                f"Ref-DR AUROC={res['referable_auroc']:.4f} {res['referable_auroc_95ci']} | "
                f"AUPRC={res['referable_auprc']:.4f} | ECE={res['ece_calibrated']:.4f} | Brier={res['brier_calibrated']:.4f}"
            )
            print("  Monotonicity:", {k: v["mean_ref_prob"] for k, v in res["grade_monotonicity"].items()})

    out_json = args.artifacts_dir / "exp006b_zeroshot_report.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "checkpoint": str(args.checkpoint),
                "model_version": ckpt.get("model_version"),
                "temperature_icdr": t_icdr,
                "temperature_referable": t_ref,
                "ordinal_thresholds": opt_th,
                "cohorts": results,
            },
            f,
            indent=2,
        )
    print(f"\nSaved EXP006b zero-shot report -> {out_json}")


if __name__ == "__main__":
    main()
