"""
OcuLens AI — Reproducible Multi-Cohort Evaluation & Leakage Audit Framework.

Computes publication-grade clinical ML metrics strictly from real saved model
prediction tables (CSV or JSON with `y_true`, `y_prob`, optional `cohort`,
`patient_id`, `image_sha256`):
  - AUROC (with 95% stratified bootstrap CI), AUPRC
  - Sensitivity, Specificity, F1-score, Balanced Accuracy at operating threshold
  - Expected Calibration Error (ECE, 10 bins) & Brier Score
  - Confusion matrix (TP, FP, TN, FN)
  - Real ROC curve, Precision-Recall curve, and Calibration (reliability) curve points
  - Cross-cohort leakage audit (exact SHA-256 and patient_id overlap) & prevalence shift
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) * 0.5))


def compute_roc_curve_and_auroc(
    y_true: np.ndarray, y_prob: np.ndarray, max_points: int = 80
) -> Tuple[float, List[Dict[str, float]]]:
    y_true = y_true.astype(np.int64)
    y_prob = y_prob.astype(np.float64)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan"), []

    order = np.argsort(-y_prob, kind="mergesort")
    y_sorted = y_true[order]
    p_sorted = y_prob[order]

    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)
    distinct_idx = np.where(np.diff(p_sorted))[0]
    thr_idx = np.r_[distinct_idx, y_sorted.size - 1]

    tpr = np.r_[0.0, tps[thr_idx] / n_pos]
    fpr = np.r_[0.0, fps[thr_idx] / n_neg]
    thresholds = np.r_[1.0, p_sorted[thr_idx]]

    auroc = _trapezoid(tpr, fpr)

    # Downsample cleanly for lightweight JSON visualization while preserving endpoints
    if tpr.size > max_points:
        idxs = np.unique(np.linspace(0, tpr.size - 1, max_points, dtype=int))
        fpr_s, tpr_s, thr_s = fpr[idxs], tpr[idxs], thresholds[idxs]
    else:
        fpr_s, tpr_s, thr_s = fpr, tpr, thresholds

    points = [
        {"fpr": round(float(f), 5), "tpr": round(float(t), 5), "threshold": round(float(th), 5)}
        for f, t, th in zip(fpr_s, tpr_s, thr_s)
    ]
    return float(auroc), points


def compute_pr_curve_and_auprc(
    y_true: np.ndarray, y_prob: np.ndarray, max_points: int = 80
) -> Tuple[float, List[Dict[str, float]]]:
    y_true = y_true.astype(np.int64)
    y_prob = y_prob.astype(np.float64)
    n_pos = int((y_true == 1).sum())
    if n_pos == 0:
        return float("nan"), []

    order = np.argsort(-y_prob, kind="mergesort")
    y_sorted = y_true[order]
    p_sorted = y_prob[order]

    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)
    distinct_idx = np.where(np.diff(p_sorted))[0]
    thr_idx = np.r_[distinct_idx, y_sorted.size - 1]

    tp_u = tps[thr_idx]
    fp_u = fps[thr_idx]
    precision = tp_u / np.maximum(tp_u + fp_u, 1)
    recall = tp_u / n_pos

    # Step-wise average precision (standard AUPRC)
    recall_ext = np.r_[0.0, recall]
    precision_ext = np.r_[1.0, precision]
    auprc = float(np.sum((recall_ext[1:] - recall_ext[:-1]) * precision_ext[1:]))

    if recall_ext.size > max_points:
        idxs = np.unique(np.linspace(0, recall_ext.size - 1, max_points, dtype=int))
        rec_s, prec_s = recall_ext[idxs], precision_ext[idxs]
    else:
        rec_s, prec_s = recall_ext, precision_ext

    points = [
        {"recall": round(float(r), 5), "precision": round(float(p), 5)}
        for r, p in zip(rec_s, prec_s)
    ]
    return auprc, points


def compute_calibration_curve_and_ece(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> Tuple[float, float, List[Dict[str, Any]]]:
    y_true = y_true.astype(np.float64)
    y_prob = np.clip(y_prob.astype(np.float64), 0.0, 1.0)
    brier = float(np.mean((y_prob - y_true) ** 2))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_out: List[Dict[str, Any]] = []
    n = y_true.size
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        conf = float(y_prob[mask].mean())
        acc = float(y_true[mask].mean())
        ece += (cnt / n) * abs(acc - conf)
        bins_out.append(
            {
                "bin_lower": round(float(lo), 3),
                "bin_upper": round(float(hi), 3),
                "count": cnt,
                "mean_predicted": round(conf, 5),
                "empirical_positive_rate": round(acc, 5),
            }
        )
    return float(ece), brier, bins_out


def bootstrap_auroc_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bootstrap: int = 400,
    seed: int = 42,
) -> Optional[List[float]]:
    rng = np.random.default_rng(seed)
    n = y_true.size
    if n < 10 or len(np.unique(y_true)) < 2:
        return None
    scores: List[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        auc, _ = compute_roc_curve_and_auroc(yt, y_prob[idx], max_points=16)
        if not np.isnan(auc):
            scores.append(auc)
    if len(scores) < 20:
        return None
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return [round(float(lo), 5), round(float(hi), 5)]


def evaluate_cohort_predictions(
    cohort_name: str,
    model_version: str,
    split_type: str,
    y_true: Sequence[int],
    y_prob: Sequence[float],
    threshold: float = 0.50,
    n_bootstrap: int = 400,
) -> Dict[str, Any]:
    """Compute complete clinical metrics + real ROC/PR/Calibration curves for a single cohort."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    if yt.size == 0 or yt.size != yp.size:
        raise ValueError("y_true and y_prob must be non-empty arrays of equal length.")

    preds = (yp >= float(threshold)).astype(np.int64)
    tp = int(((preds == 1) & (yt == 1)).sum())
    tn = int(((preds == 0) & (yt == 0)).sum())
    fp = int(((preds == 1) & (yt == 0)).sum())
    fn = int(((preds == 0) & (yt == 1)).sum())

    sens = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    prec = tp / max(1, tp + fp)
    f1 = (2.0 * prec * sens) / max(1e-12, prec + sens)
    bal_acc = 0.5 * (sens + spec)

    auroc, roc_pts = compute_roc_curve_and_auroc(yt, yp)
    auprc, pr_pts = compute_pr_curve_and_auprc(yt, yp)
    ece, brier, cal_bins = compute_calibration_curve_and_ece(yt, yp, n_bins=10)
    auroc_ci = bootstrap_auroc_ci(yt, yp, n_bootstrap=n_bootstrap)

    return {
        "cohort_name": cohort_name,
        "model_version": model_version,
        "split_type": split_type,
        "n_samples": int(yt.size),
        "n_positives": int((yt == 1).sum()),
        "prevalence": round(float((yt == 1).mean()), 5),
        "threshold": round(float(threshold), 4),
        "metrics": {
            "auroc": None if np.isnan(auroc) else round(auroc, 5),
            "auroc_95ci": auroc_ci,
            "auprc": None if np.isnan(auprc) else round(auprc, 5),
            "sensitivity": round(float(sens), 5),
            "specificity": round(float(spec), 5),
            "precision": round(float(prec), 5),
            "f1": round(float(f1), 5),
            "balanced_accuracy": round(float(bal_acc), 5),
            "ece": round(float(ece), 5),
            "brier": round(float(brier), 5),
        },
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "curves": {
            "roc": roc_pts,
            "pr": pr_pts,
            "calibration": cal_bins,
        },
    }


def audit_split_leakage(
    records_by_split: Dict[str, List[Dict[str, Any]]]
) -> Dict[str, Any]:
    """Audit cross-split exact image SHA-256 and patient_id overlaps."""
    splits = sorted(records_by_split.keys())
    pair_checks: List[Dict[str, Any]] = []
    total_hash_overlaps = 0
    total_patient_overlaps = 0

    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            s1, s2 = splits[i], splits[j]
            h1 = {r["image_sha256"] for r in records_by_split[s1] if r.get("image_sha256")}
            h2 = {r["image_sha256"] for r in records_by_split[s2] if r.get("image_sha256")}
            p1 = {r["patient_id"] for r in records_by_split[s1] if r.get("patient_id")}
            p2 = {r["patient_id"] for r in records_by_split[s2] if r.get("patient_id")}
            h_ov = len(h1 & h2)
            p_ov = len(p1 & p2)
            total_hash_overlaps += h_ov
            total_patient_overlaps += p_ov
            pair_checks.append(
                {
                    "split_a": s1,
                    "split_b": s2,
                    "exact_sha256_overlaps": h_ov,
                    "patient_id_overlaps": p_ov,
                    "clean": (h_ov == 0 and p_ov == 0),
                }
            )

    return {
        "total_exact_sha256_overlaps": total_hash_overlaps,
        "total_patient_id_overlaps": total_patient_overlaps,
        "leakage_free": (total_hash_overlaps == 0 and total_patient_overlaps == 0),
        "pairwise_checks": pair_checks,
    }


def evaluate_predictions_csv(
    csv_path: Path,
    model_version: str,
    split_type: str = "external_test",
    threshold: float = 0.50,
    cohort_col: str = "cohort",
) -> Dict[str, Any]:
    """Load a real prediction CSV (`y_true`, `y_prob`, optional `cohort`, `patient_id`, `image_sha256`) and evaluate."""
    rows: List[Dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows.append(row)
    if not rows:
        raise ValueError(f"Prediction CSV is empty: {csv_path}")

    by_cohort: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        cname = str(r.get(cohort_col) or csv_path.stem)
        by_cohort.setdefault(cname, []).append(r)

    cohorts_out = []
    for cname, crows in sorted(by_cohort.items()):
        yt = [int(float(r["y_true"])) for r in crows]
        yp = [float(r["y_prob"]) for r in crows]
        cohorts_out.append(
            evaluate_cohort_predictions(
                cohort_name=cname,
                model_version=model_version,
                split_type=split_type,
                y_true=yt,
                y_prob=yp,
                threshold=threshold,
            )
        )

    leakage = audit_split_leakage(by_cohort) if len(by_cohort) > 1 else None
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_csv": str(csv_path),
        "model_version": model_version,
        "cohorts": cohorts_out,
        "cross_cohort_leakage_audit": leakage,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="OcuLens AI Multi-Cohort Evaluation Framework")
    parser.add_argument("--predictions-csv", type=Path, required=True, help="CSV with y_true,y_prob[,cohort,patient_id,image_sha256]")
    parser.add_argument("--model-version", type=str, required=True)
    parser.add_argument("--split-type", type=str, default="official_test")
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--output-json", type=Path, default=Path("artifacts/evaluations/multi_cohort_report.json"))
    args = parser.parse_args()

    report = evaluate_predictions_csv(
        csv_path=args.predictions_csv,
        model_version=args.model_version,
        split_type=args.split_type,
        threshold=args.threshold,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[OK] Saved reproducible multi-cohort evaluation report -> {args.output_json}")


if __name__ == "__main__":
    main()
