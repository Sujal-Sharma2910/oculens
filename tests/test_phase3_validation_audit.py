"""Automated tests for Phase 3 Multi-Cohort Evaluation, Leakage Audit, and Seeded Benchmarks."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from backend.app.database.repository import DatabaseRepository
from src.evaluation.multi_cohort_evaluator import (
    audit_split_leakage,
    evaluate_cohort_predictions,
    evaluate_predictions_csv,
)


def test_multi_cohort_evaluator_computes_exact_metrics_and_curves() -> None:
    rng = np.random.default_rng(7)
    y_true = np.array([0] * 80 + [1] * 20)
    y_prob = np.concatenate([rng.uniform(0.02, 0.45, 80), rng.uniform(0.55, 0.98, 20)])

    res = evaluate_cohort_predictions(
        cohort_name="SyntheticValidation",
        model_version="ens_004_005d_005e",
        split_type="validation",
        y_true=y_true,
        y_prob=y_prob,
        threshold=0.50,
        n_bootstrap=60,
    )
    m = res["metrics"]
    assert m["auroc"] == 1.0
    assert m["auprc"] == 1.0
    assert m["sensitivity"] == 1.0
    assert m["specificity"] == 1.0
    assert m["balanced_accuracy"] == 1.0
    assert m["f1"] == 1.0
    assert 0.0 <= m["ece"] <= 1.0
    assert 0.0 <= m["brier"] <= 1.0
    assert res["confusion_matrix"] == {"tp": 20, "fp": 0, "tn": 80, "fn": 0}
    assert len(res["curves"]["roc"]) >= 2
    assert len(res["curves"]["pr"]) >= 2
    assert len(res["curves"]["calibration"]) >= 2


def test_leakage_audit_detects_exact_hash_and_patient_overlap() -> None:
    clean = audit_split_leakage(
        {
            "train": [{"image_sha256": "aaa", "patient_id": "P1"}],
            "external_test": [{"image_sha256": "bbb", "patient_id": "P2"}],
        }
    )
    assert clean["leakage_free"] is True
    assert clean["total_exact_sha256_overlaps"] == 0
    assert clean["total_patient_id_overlaps"] == 0

    leaked = audit_split_leakage(
        {
            "train": [{"image_sha256": "aaa", "patient_id": "P1"}],
            "external_test": [{"image_sha256": "aaa", "patient_id": "P1"}],
        }
    )
    assert leaked["leakage_free"] is False
    assert leaked["total_exact_sha256_overlaps"] == 1
    assert leaked["total_patient_id_overlaps"] == 1


def test_evaluate_predictions_csv_end_to_end(tmp_path: Path) -> None:
    csv_file = tmp_path / "preds.csv"
    with csv_file.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["cohort", "y_true", "y_prob", "patient_id", "image_sha256"])
        w.writeheader()
        for i in range(20):
            w.writerow({"cohort": "Chaksu", "y_true": 1 if i < 5 else 0, "y_prob": 0.85 if i < 5 else 0.12, "patient_id": f"C{i}", "image_sha256": f"hc{i}"})
        for i in range(20):
            w.writerow({"cohort": "PAPILA", "y_true": 1 if i < 6 else 0, "y_prob": 0.78 if i < 6 else 0.22, "patient_id": f"P{i}", "image_sha256": f"hp{i}"})

    report = evaluate_predictions_csv(csv_file, model_version="ens_004_005d_005e")
    assert len(report["cohorts"]) == 2
    assert report["cross_cohort_leakage_audit"]["leakage_free"] is True


def test_repository_seeds_production_ensemble_and_external_benchmarks(tmp_path: Path) -> None:
    db_path = tmp_path / "test_oculens_p3.db"
    repo = DatabaseRepository(f"sqlite:///{db_path}", retention_days=30)
    models = {m["version_tag"] for m in repo.list_model_versions()}
    assert "ens_004_005d_005e" in models
    assert "stage0-fundus-gatekeeper-v1" in models
    assert "exp006b_dr_multicenter_convnext_tiny_512_v1" in models

    runs = {r["run_name"]: r for r in repo.list_evaluation_runs()}
    assert "ens_004_005d_005e_chaksu_official_test" in runs
    assert abs(runs["ens_004_005d_005e_chaksu_official_test"]["auroc"] - 0.9246) < 1e-6
    assert "ens_004_005d_005e_papila_zero_shot_external" in runs
    assert abs(runs["ens_004_005d_005e_papila_zero_shot_external"]["auroc"] - 0.8783) < 1e-6
