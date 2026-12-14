"""
OcuLens AI — Phase 6: Harmonized Independent External Cohort Evaluator.

Evaluates each external dataset separately (NEVER silently pooled):
  - REFUGE (overall + Zeiss Visucam 500 vs Canon CR-2 camera subgroups)
  - RIM-ONE DL (full set + official hospital-partitioned HUMS+HCSC test set)
  - G1020 (patient-level bootstrap CIs across 432 patients)
  - PAPILA (Protocol A strict: exclude 68 suspects; Protocol B screening: suspect -> referable)
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd

from src.evaluation.calibration import expected_calibration_error
from src.evaluation.metrics import compute_binary_metrics, patient_level_bootstrap_ci


def evaluate_external_cohort(
    cohort_name: str,
    df: pd.DataFrame,
    prob_col: str = "prob_calibrated",
    label_col: str = "label",
    patient_col: Optional[str] = None,
    subgroup_col: Optional[str] = None,
    threshold: float = 0.5,
    n_bootstrap: int = 1000,
) -> Dict[str, Any]:
    """Evaluate predictions on a single independent external dataset."""
    metrics = compute_binary_metrics(df[label_col].values, df[prob_col].values, threshold=threshold)
    cal = expected_calibration_error(df[label_col].values, df[prob_col].values)
    pat_ids = df[patient_col].astype(str).values if (patient_col and patient_col in df.columns) else None
    cis = patient_level_bootstrap_ci(
        df[label_col].values,
        df[prob_col].values,
        patient_ids=pat_ids,
        n_bootstrap=n_bootstrap,
    )

    result: Dict[str, Any] = {
        "cohort": cohort_name,
        "overall": metrics,
        "calibration": {"ece": cal["ece"], "mce": cal["mce"]},
        "confidence_intervals": cis,
    }

    if subgroup_col and subgroup_col in df.columns:
        subgroups: Dict[str, Any] = {}
        for grp_name, sub_df in df.groupby(subgroup_col):
            if sub_df[label_col].nunique() < 2 or len(sub_df) < 20:
                subgroups[str(grp_name)] = {
                    "skipped": True,
                    "reason": "Insufficient sample size (<20) or single class present.",
                    "n_samples": int(len(sub_df)),
                }
            else:
                subgroups[str(grp_name)] = compute_binary_metrics(
                    sub_df[label_col].values, sub_df[prob_col].values, threshold=threshold
                )
        result["subgroups"] = subgroups
    return result


def evaluate_papila_dual_protocol(
    df: pd.DataFrame,
    raw_class_col: str = "raw_diagnosis",
    prob_col: str = "prob_calibrated",
    patient_col: str = "patient_id",
    threshold: float = 0.5,
    n_bootstrap: int = 1000,
) -> Dict[str, Any]:
    """
    Evaluate PAPILA without silently merging glaucoma suspects:
      - Protocol A (strict): exclude 'suspect', evaluate confirmed glaucoma (1) vs healthy (0).
      - Protocol B (screening): map glaucoma + suspect -> referable (1) vs healthy (0).
    """
    norm_cls = df[raw_class_col].astype(str).str.lower().str.strip()

    df_a = df[norm_cls.isin(["healthy", "glaucoma"])].copy()
    df_a["label"] = (norm_cls.loc[df_a.index] == "glaucoma").astype(int)

    df_b = df[norm_cls.isin(["healthy", "glaucoma", "suspect"])].copy()
    df_b["label"] = (norm_cls.loc[df_b.index].isin(["glaucoma", "suspect"])).astype(int)

    return {
        "protocol_a_strict_exclude_suspect": evaluate_external_cohort(
            "PAPILA (Protocol A: Exclude Suspect)",
            df_a,
            prob_col=prob_col,
            label_col="label",
            patient_col=patient_col,
            threshold=threshold,
            n_bootstrap=n_bootstrap,
        ),
        "protocol_b_screening_include_suspect": evaluate_external_cohort(
            "PAPILA (Protocol B: Suspect as Referable)",
            df_b,
            prob_col=prob_col,
            label_col="label",
            patient_col=patient_col,
            threshold=threshold,
            n_bootstrap=n_bootstrap,
        ),
    }
