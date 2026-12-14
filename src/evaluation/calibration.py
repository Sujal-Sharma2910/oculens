"""
OcuLens AI — Phase 7: Probability Calibration, Temperature Scaling & Selective Abstention.

Fits temperature scaling strictly on validation logits (never on test sets),
computes Expected Calibration Error (ECE) and Brier score, and evaluates
coverage-risk curves for uncertainty-based abstention.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
from scipy.optimize import minimize_scalar


def sigmoid_np(logits: np.ndarray) -> np.ndarray:
    logits = np.clip(np.asarray(logits, dtype=np.float64), -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-logits))


def binary_nll(logits: np.ndarray, y_true: np.ndarray) -> float:
    probs = np.clip(sigmoid_np(logits), 1e-7, 1.0 - 1e-7)
    y = np.asarray(y_true, dtype=np.float64)
    return float(-np.mean(y * np.log(probs) + (1.0 - y) * np.log(1.0 - probs)))


def fit_temperature_scaling(val_logits: Sequence[float], val_labels: Sequence[int]) -> float:
    """Optimize scalar temperature T > 0 minimizing validation NLL."""
    logits = np.asarray(val_logits, dtype=np.float64)
    labels = np.asarray(val_labels, dtype=np.float64)

    def obj(temp: float) -> float:
        return binary_nll(logits / temp, labels)

    res = minimize_scalar(obj, bounds=(0.05, 10.0), method="bounded")
    return round(float(res.x), 5)


def expected_calibration_error(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    n_bins: int = 15,
) -> Dict[str, object]:
    """Compute ECE, MCE, and per-bin reliability data."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_prob, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    mce = 0.0
    bins: List[Dict[str, float]] = []
    n = len(yt)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (yp >= lo) & (yp <= hi if i == n_bins - 1 else yp < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        conf = float(yp[mask].mean())
        acc = float(yt[mask].mean())
        gap = abs(acc - conf)
        ece += (cnt / n) * gap
        mce = max(mce, gap)
        bins.append(
            {
                "bin_low": round(float(lo), 4),
                "bin_high": round(float(hi), 4),
                "count": cnt,
                "mean_confidence": round(conf, 5),
                "empirical_positive_rate": round(acc, 5),
                "gap": round(gap, 5),
            }
        )
    return {"ece": round(float(ece), 5), "mce": round(float(mce), 5), "bins": bins}


def binary_predictive_entropy(probs: Sequence[float]) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))


def coverage_risk_curve(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    uncertainty: Sequence[float],
    threshold: float = 0.5,
    coverages: Sequence[float] = (1.0, 0.95, 0.90, 0.85, 0.80, 0.70, 0.60),
) -> List[Dict[str, float]]:
    """
    Evaluate selective prediction: sort samples from lowest to highest uncertainty
    and compute error rate (risk) and sensitivity/specificity at each target coverage.
    """
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    unc = np.asarray(uncertainty, dtype=np.float64)

    order = np.argsort(unc)  # Most certain first
    rows: List[Dict[str, float]] = []
    for cov in coverages:
        k = max(1, int(round(cov * len(yt))))
        idx = order[:k]
        pred = (yp[idx] >= threshold).astype(np.int64)
        err = float(np.mean(pred != yt[idx]))
        brier = float(np.mean((yp[idx] - yt[idx]) ** 2))
        rows.append(
            {
                "target_coverage": round(float(cov), 3),
                "actual_coverage": round(k / len(yt), 4),
                "n_retained": k,
                "max_uncertainty_retained": round(float(unc[idx[-1]]), 5),
                "selective_error_rate": round(err, 5),
                "selective_brier": round(brier, 5),
            }
        )
    return rows
