"""
OcuLens AI — Phase 6: Comprehensive Screening Evaluation Metrics & Patient-Level Bootstrap CIs.

Pure NumPy/SciPy implementation (zero sklearn dependency) computing:
  - AUROC, PR-AUC (average precision)
  - Sensitivity at prespecified specificity (e.g., Sens @ 95% Spec)
  - Specificity at prespecified sensitivity (e.g., Spec @ 90% Sens)
  - Precision, Recall/Sensitivity, Specificity, F1, Balanced Accuracy, Confusion Matrix
  - Patient-level stratified bootstrap 95% confidence intervals
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np


def compute_roc_curve(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = y_score[order]

    pos_total = int(y_sorted.sum())
    neg_total = len(y_sorted) - pos_total
    if pos_total == 0 or neg_total == 0:
        raise ValueError("Both positive and negative classes are required to compute ROC.")

    distinct = np.where(np.diff(s_sorted) != 0)[0]
    threshold_idxs = np.r_[distinct, len(y_sorted) - 1]
    tps = np.cumsum(y_sorted)[threshold_idxs]
    fps = (1 + threshold_idxs) - tps

    tpr = np.r_[0.0, tps / pos_total]
    fpr = np.r_[0.0, fps / neg_total]
    thresholds = np.r_[np.inf, s_sorted[threshold_idxs]]
    return fpr, tpr, thresholds


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    fpr, tpr, _ = compute_roc_curve(y_true, y_score)
    return float(np.trapezoid(tpr, fpr))


def compute_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos_total = int(y_true.sum())
    if pos_total == 0:
        raise ValueError("At least one positive sample is required to compute PR-AUC.")
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    tps = np.cumsum(y_sorted)
    ranks = np.arange(1, len(y_sorted) + 1)
    precision = tps / ranks
    recall = tps / pos_total
    # Step-wise average precision
    recall_prev = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - recall_prev) * precision))


def sensitivity_at_specificity(y_true: np.ndarray, y_score: np.ndarray, target_spec: float = 0.95) -> Tuple[float, float]:
    """Return (sensitivity, threshold) at the highest sensitivity achieving specificity >= target_spec."""
    fpr, tpr, thresholds = compute_roc_curve(y_true, y_score)
    spec = 1.0 - fpr
    valid = np.where(spec >= target_spec)[0]
    if len(valid) == 0:
        return 0.0, float("inf")
    best_idx = valid[np.argmax(tpr[valid])]
    return float(tpr[best_idx]), float(thresholds[best_idx])


def specificity_at_sensitivity(y_true: np.ndarray, y_score: np.ndarray, target_sens: float = 0.90) -> Tuple[float, float]:
    """Return (specificity, threshold) at the highest specificity achieving sensitivity >= target_sens."""
    fpr, tpr, thresholds = compute_roc_curve(y_true, y_score)
    spec = 1.0 - fpr
    valid = np.where(tpr >= target_sens)[0]
    if len(valid) == 0:
        return 0.0, float("-inf")
    best_idx = valid[np.argmax(spec[valid])]
    return float(spec[best_idx]), float(thresholds[best_idx])


def compute_binary_metrics(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    threshold: float = 0.5,
) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    pred = (yp >= threshold).astype(np.int64)

    tp = int(np.sum((yt == 1) & (pred == 1)))
    tn = int(np.sum((yt == 0) & (pred == 0)))
    fp = int(np.sum((yt == 0) & (pred == 1)))
    fn = int(np.sum((yt == 1) & (pred == 0)))

    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    f1 = 2 * prec * sens / max(prec + sens, 1e-12)
    bal_acc = 0.5 * (sens + spec)
    brier = float(np.mean((yp - yt) ** 2))
    sens_at_95, thr_95 = sensitivity_at_specificity(yt, yp, target_spec=0.95)
    spec_at_90, thr_90 = specificity_at_sensitivity(yt, yp, target_sens=0.90)

    return {
        "n_samples": int(len(yt)),
        "n_positive": int(yt.sum()),
        "prevalence": round(float(yt.mean()), 5),
        "auroc": round(compute_auroc(yt, yp), 5),
        "pr_auc": round(compute_pr_auc(yt, yp), 5),
        "threshold": round(float(threshold), 5),
        "sensitivity": round(sens, 5),
        "specificity": round(spec, 5),
        "precision": round(prec, 5),
        "f1": round(f1, 5),
        "balanced_accuracy": round(bal_acc, 5),
        "brier_score": round(brier, 5),
        "sens_at_95_spec": round(sens_at_95, 5),
        "threshold_at_95_spec": round(thr_95, 5) if np.isfinite(thr_95) else None,
        "spec_at_90_sens": round(spec_at_90, 5),
        "threshold_at_90_sens": round(thr_90, 5) if np.isfinite(thr_90) else None,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def patient_level_bootstrap_ci(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    patient_ids: Optional[Sequence[str]] = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """
    Compute 95% percentile bootstrap confidence intervals for AUROC and PR-AUC.
    Resamples whole patients with replacement when `patient_ids` are provided
    to account for bilateral-eye correlation.
    """
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    rng = np.random.default_rng(seed)

    if patient_ids is None:
        groups = np.arange(len(yt))
    else:
        groups = np.asarray(patient_ids)

    unique_groups = np.unique(groups)
    group_to_idx = {g: np.where(groups == g)[0] for g in unique_groups}

    aurocs = []
    pr_aucs = []
    for _ in range(n_bootstrap):
        sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        idx = np.concatenate([group_to_idx[g] for g in sampled_groups])
        yb = yt[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue
        pb = yp[idx]
        aurocs.append(compute_auroc(yb, pb))
        pr_aucs.append(compute_pr_auc(yb, pb))

    return {
        "auroc_95ci": {
            "mean": round(float(np.mean(aurocs)), 5),
            "low": round(float(np.percentile(aurocs, 2.5)), 5),
            "high": round(float(np.percentile(aurocs, 97.5)), 5),
            "unit": "patient" if patient_ids is not None else "image",
        },
        "pr_auc_95ci": {
            "mean": round(float(np.mean(pr_aucs)), 5),
            "low": round(float(np.percentile(pr_aucs, 2.5)), 5),
            "high": round(float(np.percentile(pr_aucs, 97.5)), 5),
            "unit": "patient" if patient_ids is not None else "image",
        },
    }
