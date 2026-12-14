"""
OcuLens AI Backend — Relational Database Repository (PostgreSQL primary, SQLite dev/test fallback).

Tables:
  - model_versions: Registered research checkpoints, architectures, resolutions, and limitations.
  - inference_records: Privacy-safe inference metadata (SHA-256 digest only; NEVER raw retinal images or PII).
  - evaluation_runs: Verified benchmark metrics explicitly separated by split_type (validation | calibration | official_test).
  - system_events: Structured lifecycle, error, and privacy-purge audit events.
"""

from __future__ import annotations

import json
import sqlite3
import re
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.app.database.migrations import run_migrations


SEED_MODEL_VERSIONS: List[Dict[str, Any]] = [
    {
        "version_tag": "ens_004_005d_005e",
        "task": "glaucoma_screening",
        "architecture": "ensemble(convnext_tiny_384+convnext_tiny_384+dinov2_vit_392)",
        "checkpoint_name": "exp004_joint_multicenter_dg_convnext_tiny_384_best.pt + exp005d_convnext_multicenter_smdg_dg_best.pt + exp005e_dinov2_multicenter_smdg_dg_best.pt",
        "input_resolution": 384,
        "dataset_version": "justraigs_chaksu_smdg_multicenter_v1",
        "split_version": "sha256_lockbox_823_zero_overlap",
        "temperature": 1.0,
        "recommended_threshold": 0.50,
        "status": "research_candidate_reproducibility_pending",
        "limitations": [
            "Research screening prototype only; not clinically validated or regulator-cleared.",
            "Grad-CAM reflects the primary ConvNeXt-Tiny member (exp004) rather than DINOv2 ViT self-attention.",
            "The ensemble summary metrics are reported in repository seed metadata; per-sample predictions and a matching evaluation artifact are not included in this source archive, so reproduce before treating them as independently verified.",
            "External zero-shot PAPILA performance (0.8783 AUROC) shows domain shift vs Chákṣu (0.9246 AUROC); these ensemble summary values require reproduction from the cited checkpoint set.",
        ],
        "metrics": {
            "chaksu_official_test_auroc": 0.9246,
            "chaksu_official_test_auprc": 0.7870,
            "chaksu_official_test_ece": 0.0406,
            "chaksu_official_test_brier": 0.0603,
            "papila_zero_shot_auroc": 0.8783,
            "papila_zero_shot_auprc": 0.7762,
            "papila_zero_shot_ece": 0.0456,
            "papila_zero_shot_brier": 0.0899,
        },
    },
    {
        "version_tag": "stage0-fundus-gatekeeper-v1",
        "task": "image_quality_gatekeeper",
        "architecture": "mobilenetv3_large_100",
        "checkpoint_name": "stage0_fundus_gatekeeper_best.pt",
        "input_resolution": 224,
        "dataset_version": "multicenter_fundus_vs_ood_v1",
        "split_version": "stratified_seed42",
        "temperature": 1.0,
        "recommended_threshold": 0.50,
        "status": "production_stage0_gatekeeper",
        "limitations": [
            "Rejects non-fundus or severely ungradable uploads before screening; does not grade subtle clinical image artifacts alone.",
        ],
        "metrics": {},
    },
    {
        "version_tag": "exp003-convnext-tiny-384-v1",
        "task": "glaucoma_screening",
        "architecture": "convnext_tiny",
        "checkpoint_name": "exp003_justraigs_to_chaksu_convnext_tiny_384_best.pt",
        "input_resolution": 384,
        "dataset_version": "justraigs_v1_to_chaksu_train",
        "split_version": "chaksu_train_70_15_15_seed42",
        "temperature": 0.75625,
        "recommended_threshold": 0.56,
        "status": "research_champion_chaksu_transfer",
        "limitations": [
            "Research screening prototype only; not clinically validated or regulator-cleared.",
            "Pretrained on JustRAIGS (0% explicit patient_id coverage; fellow-eye proxy 91.71%).",
            "Fine-tuned on Chákṣu Train.zip (Bosch, Forus, Remidio cameras); generalization to unseen camera vendors requires recalibration.",
        ],
        "metrics": {
            "official_test_single_pass_auroc": 0.94441,
            "official_test_single_pass_auprc": 0.80428,
            "official_test_tta_4view_auroc": 0.94097,
            "official_test_tta_4view_auprc": 0.80104,
            "official_test_tta_sens_at_95_spec": 0.76471,
            "official_test_tta_ece": 0.05324,
            "official_test_tta_brier": 0.0652,
        },
    },
    {
        "version_tag": "exp002-convnext-tiny-384-v34",
        "task": "glaucoma_screening",
        "architecture": "convnext_tiny",
        "checkpoint_name": "exp002_convnext_tiny_384_v34_clean_best.pt",
        "input_resolution": 384,
        "dataset_version": "justraigs_zenodo_10035093_v1",
        "split_version": "splits_v3.4_seed42",
        "temperature": 1.59479,
        "recommended_threshold": 0.50,
        "status": "research_backbone_justraigs_clean",
        "limitations": [
            "Trained on 76,066 JustRAIGS images (3.22% positive prevalence); exhibits prior shift on higher-prevalence external cohorts at fixed t=0.50.",
            "patient_disjoint_verified is False (0.0% explicit patient_id coverage; 9,101 unlinked singletons).",
            "Zero exact SHA-256 overlap with Chákṣu Test.zip does not prove zero visual duplication.",
        ],
        "metrics": {
            "val_auroc": 0.98467,
            "val_auprc": 0.82806,
            "cal_ece": 0.02082,
            "cal_brier": 0.0187,
            "zero_shot_chaksu_test_auroc": 0.86206,
            "zero_shot_chaksu_test_auprc": 0.63558,
        },
    },
    {
        "version_tag": "od-oc-unet-256-chaksu-v1",
        "task": "od_oc_segmentation",
        "architecture": "od_oc_unet",
        "checkpoint_name": "od_oc_unet_chaksu_best.pt",
        "input_resolution": 256,
        "dataset_version": "chaksu_figshare_20123135",
        "split_version": "chaksu_official_train_split",
        "temperature": 1.0,
        "recommended_threshold": 0.50,
        "status": "research_champion_segmentation",
        "limitations": [
            "Evaluated on 336 official Chákṣu Test.zip images (STAPLE consensus masks); not validated for clinical cup-to-disc measurement.",
            "Input resized to 256x256 without FOV cropping during segmentation.",
        ],
        "metrics": {
            "official_test_mean_dice": 0.8068,
            "official_test_od_dice": 0.8610,
            "official_test_oc_dice": 0.7527,
        },
    },
    {
        "version_tag": "exp006b_dr_multicenter_convnext_tiny_512_v1",
        "task": "diabetic_retinopathy_icdr_grading",
        "architecture": "convnext_tiny_dual_head_512",
        "checkpoint_name": "exp006b_dr_multicenter_convnext_tiny_512_best.pt",
        "input_resolution": 512,
        "dataset_version": "aptos2019_plus_ddr_multicenter_clean_14184",
        "split_version": "sha256_zero_leakage_lockbox_2190_hashes",
        "temperature": 1.0466,
        "recommended_threshold": 0.50,
        "status": "research_candidate_reproducibility_pending",
        "limitations": [
            "Reported zero-shot results on Messidor-2 (n=1,744) and IDRiD (n=455); matching per-sample prediction files and evaluation reports are not included in this source archive and must be reproduced before independent verification.",
            "Trained on APTOS 2019 + DDR (14,184 images) with Ben Graham illumination blend and 2-view horizontal TTA, according to the experiment record.",
            "Research prototype only; not clinically validated or regulator-cleared.",
        ],
        "metrics": {
            "messidor2_zero_shot_ref_auroc": 0.9454,
            "messidor2_zero_shot_qwk": 0.7653,
            "messidor2_zero_shot_ece": 0.0476,
            "idrid_zero_shot_ref_auroc": 0.9719,
            "idrid_zero_shot_qwk": 0.8235,
            "idrid_zero_shot_ece": 0.0418,
        },
    },
]

SEED_EVALUATION_RUNS: List[Dict[str, Any]] = [
    {
        "run_name": "ens_004_005d_005e_chaksu_official_test",
        "model_version": "ens_004_005d_005e",
        "dataset_name": "Chákṣu Official Test.zip (3-Model Ensemble)",
        "split_type": "official_test",
        "n_samples": 336,
        "n_positives": 51,
        "auroc": 0.9246,
        "auprc": 0.7870,
        "sensitivity": None,
        "specificity": None,
        "f1": None,
        "ece": 0.0406,
        "brier": 0.0603,
        "mean_dice": None,
        "od_dice": None,
        "oc_dice": None,
        "operating_point_note": "Repository seed record reports a calibrated logit-averaged 3-model ensemble (exp004 + exp005d ConvNeXt-Tiny 384px + exp005e DINOv2 ViT 392px) on Chákṣu Official Test.zip; a matching prediction-level artifact is not bundled and must be reproduced before independent verification.",
        "leakage_audit_note": "Seed metadata reports an 823-image SHA-256 lockbox and 0 exact overlaps; underlying per-sample audit artifacts are not included in this source archive.",
    },
    {
        "run_name": "ens_004_005d_005e_papila_zero_shot_external",
        "model_version": "ens_004_005d_005e",
        "dataset_name": "PAPILA External Zero-Shot (Definite Labels)",
        "split_type": "official_test",
        "n_samples": 420,
        "n_positives": None,
        "auroc": 0.8783,
        "auprc": 0.7762,
        "sensitivity": None,
        "specificity": None,
        "f1": None,
        "ece": 0.0456,
        "brier": 0.0899,
        "mean_dice": None,
        "od_dice": None,
        "oc_dice": None,
        "operating_point_note": "Repository seed record reports this as a zero-shot external cohort result (95% bootstrap CI 0.819-0.928); the matching ensemble prediction file/report is not bundled and needs reproduction before independent verification.",
        "leakage_audit_note": "Seed metadata reports 0 PAPILA samples in training/validation; source manifests and per-sample evaluation artifacts are not included in this archive.",
    },
    {
        "run_name": "exp002_justraigs_v34_val",
        "model_version": "exp002-convnext-tiny-384-v34",
        "dataset_name": "JustRAIGS (splits_v3.4_seed42)",
        "split_type": "validation",
        "n_samples": 15214,
        "n_positives": 491,
        "auroc": 0.98467,
        "auprc": 0.82806,
        "sensitivity": 0.83910,
        "specificity": 0.98227,
        "f1": 0.70790,
        "ece": None,
        "brier": None,
        "mean_dice": None,
        "od_dice": None,
        "oc_dice": None,
        "operating_point_note": "Fixed threshold t=0.50 on internal JustRAIGS validation split (3.227% prevalence).",
        "leakage_audit_note": "0 cross-split fellow-eye pairs (46,161 paired + 9,101 singletons); patient_disjoint_verified=False (0% patient_id).",
    },
    {
        "run_name": "exp002_justraigs_v34_cal",
        "model_version": "exp002-convnext-tiny-384-v34",
        "dataset_name": "JustRAIGS (splits_v3.4_seed42)",
        "split_type": "calibration",
        "n_samples": 10143,
        "n_positives": 327,
        "auroc": None,
        "auprc": None,
        "sensitivity": None,
        "specificity": None,
        "f1": None,
        "ece": 0.02082,
        "brier": 0.01870,
        "mean_dice": None,
        "od_dice": None,
        "oc_dice": None,
        "operating_point_note": "Independent temperature scaling (T=1.5948) on 10,143-image calibration partition (3.224% prevalence).",
        "leakage_audit_note": "Disjoint from train and val partitions with 0 cross-split fellow-eye leaks.",
    },
    {
        "run_name": "exp002_chaksu_official_test_zero_shot",
        "model_version": "exp002-convnext-tiny-384-v34",
        "dataset_name": "Chákṣu Official Test.zip (Zero-Shot)",
        "split_type": "official_test",
        "n_samples": 336,
        "n_positives": 51,
        "auroc": 0.86206,
        "auprc": 0.63558,
        "sensitivity": 0.56863,
        "specificity": 0.95000,
        "f1": 0.20690,
        "ece": 0.12208,
        "brier": 0.12000,
        "mean_dice": None,
        "od_dice": None,
        "oc_dice": None,
        "operating_point_note": "Sensitivity shown is Sens@95%Spec (56.86% at t=0.0275); F1 shown is at fixed t=0.50 (11.76% sens due to 3.22%->15.18% prior shift).",
        "leakage_audit_note": "0 exact byte-identical SHA-256 matches vs JustRAIGS (does not prove zero visual duplication).",
    },
    {
        "run_name": "exp003_chaksu_internal_val",
        "model_version": "exp003-convnext-tiny-384-v1",
        "dataset_name": "Chákṣu Train.zip Internal Val (15%)",
        "split_type": "validation",
        "n_samples": 151,
        "n_positives": 20,
        "auroc": 0.94046,
        "auprc": 0.70420,
        "sensitivity": None,
        "specificity": None,
        "f1": None,
        "ece": None,
        "brier": None,
        "mean_dice": None,
        "od_dice": None,
        "oc_dice": None,
        "operating_point_note": "Best checkpoint selected at Epoch 2 strictly on internal Chákṣu validation AUROC.",
        "leakage_audit_note": "Stratified by (camera, label) inside Train.zip; official Test.zip excluded.",
    },
    {
        "run_name": "exp003_chaksu_official_test_single_pass",
        "model_version": "exp003-convnext-tiny-384-v1",
        "dataset_name": "Chákṣu Official Test.zip (Single-Pass)",
        "split_type": "official_test",
        "n_samples": 336,
        "n_positives": 51,
        "auroc": 0.94441,
        "auprc": 0.80428,
        "sensitivity": 0.74510,
        "specificity": 0.94737,
        "f1": 0.73077,
        "ece": 0.05644,
        "brier": 0.06730,
        "mean_dice": None,
        "od_dice": None,
        "oc_dice": None,
        "operating_point_note": "Calibrated Youden-J threshold t=0.56 (selected on Train.zip cal split): 74.51% sens, 94.74% spec, 0.7308 F1; Sens@95%Spec=74.51%; at t=0.50: 76.47% sens, 93.68% spec, 0.7222 F1.",
        "leakage_audit_note": "Single lockbox evaluation on untouched official Test.zip; temperature T=0.7563 and threshold t=0.56 fit strictly on Train.zip cal split.",
    },
    {
        "run_name": "exp003_chaksu_official_test_tta_4view",
        "model_version": "exp003-convnext-tiny-384-v1",
        "dataset_name": "Chákṣu Official Test.zip (4-View Flip TTA)",
        "split_type": "official_test",
        "n_samples": 336,
        "n_positives": 51,
        "auroc": 0.94097,
        "auprc": 0.80104,
        "sensitivity": 0.72549,
        "specificity": 0.95439,
        "f1": 0.73267,
        "ece": 0.05324,
        "brier": 0.06520,
        "mean_dice": None,
        "od_dice": None,
        "oc_dice": None,
        "operating_point_note": "Calibrated Youden-J threshold t=0.56: 72.55% sens, 95.44% spec, 0.7327 F1; Sens@95%Spec=76.47%; at t=0.50: 78.43% sens, 93.68% spec, 0.7339 F1.",
        "leakage_audit_note": "4-view flip TTA (orig, hflip, vflip, hvflip) evaluated once on untouched official Test.zip.",
    },
    {
        "run_name": "od_oc_unet_chaksu_official_test",
        "model_version": "od-oc-unet-256-chaksu-v1",
        "dataset_name": "Chákṣu Official Test.zip (OD/OC Segmentation)",
        "split_type": "official_test",
        "n_samples": 336,
        "n_positives": None,
        "auroc": None,
        "auprc": None,
        "sensitivity": None,
        "specificity": None,
        "f1": None,
        "ece": None,
        "brier": None,
        "mean_dice": 0.8068,
        "od_dice": 0.8610,
        "oc_dice": 0.7527,
        "operating_point_note": "256x256 U-Net trained 24 epochs on Chákṣu Train.zip STAPLE consensus masks; evaluated on 336 official Test.zip images.",
        "leakage_audit_note": "Official Test.zip strictly held out from segmentation training.",
    },
    {
        "run_name": "exp006b_dr_messidor2_zero_shot",
        "model_version": "exp006b_dr_multicenter_convnext_tiny_512_v1",
        "dataset_name": "Messidor-2 (Zero-Shot DR, French Hospitals)",
        "split_type": "official_test",
        "n_samples": 1744,
        "n_positives": 467,
        "auroc": 0.9454,
        "auprc": 0.8631,
        "sensitivity": None,
        "specificity": None,
        "f1": None,
        "ece": 0.0476,
        "brier": 0.0819,
        "mean_dice": None,
        "od_dice": None,
        "oc_dice": None,
        "operating_point_note": "Repository seed metadata reports a 512x512 Dual-Head ConvNeXt-Tiny (APTOS+DDR, 2-view TTA) result; the matching per-sample prediction file and evaluation report are not included in this archive and must be reproduced before independent verification.",
        "leakage_audit_note": "Repository seed metadata reports zero-shot evaluation and 0 overlaps against 2,190 SHA-256 lockbox hashes; source manifests and per-sample overlap evidence are not included in this archive.",
    },
    {
        "run_name": "exp006b_dr_idrid_zero_shot",
        "model_version": "exp006b_dr_multicenter_convnext_tiny_512_v1",
        "dataset_name": "IDRiD (Zero-Shot DR, Indian Clinic)",
        "split_type": "official_test",
        "n_samples": 455,
        "n_positives": 273,
        "auroc": 0.9719,
        "auprc": 0.9866,
        "sensitivity": None,
        "specificity": None,
        "f1": None,
        "ece": 0.0418,
        "brier": 0.0651,
        "mean_dice": None,
        "od_dice": None,
        "oc_dice": None,
        "operating_point_note": "Repository seed metadata reports a 512x512 Dual-Head ConvNeXt-Tiny (APTOS+DDR, 2-view TTA) result; the matching per-sample prediction file and evaluation report are not included in this archive and must be reproduced before independent verification.",
        "leakage_audit_note": "Repository seed metadata reports zero-shot evaluation and 0 overlaps against 2,190 SHA-256 lockbox hashes; source manifests and per-sample overlap evidence are not included in this archive.",
    },
]


class DatabaseRepository:
    """Thread-safe relational repository supporting PostgreSQL (production/Docker) and SQLite (dev/CI)."""

    def __init__(self, database_url: str, retention_days: int = 30) -> None:
        self.database_url = database_url
        self.retention_days = max(1, int(retention_days))
        self.is_postgres = database_url.startswith(("postgresql://", "postgres://"))
        self._lock = threading.Lock()
        self._case_update_lock = threading.Lock()
        self._sqlite_path: Optional[Path] = None
        if not self.is_postgres:
            raw = database_url.replace("sqlite:///", "", 1)
            self._sqlite_path = Path(raw)
            if str(self._sqlite_path) != ":memory:":
                self._sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self._seed_verified_benchmarks()

    @property
    def backend_name(self) -> str:
        return "postgresql" if self.is_postgres else "sqlite"

    def _connect(self):
        if self.is_postgres:
            import psycopg2
            import psycopg2.extras

            return psycopg2.connect(self.database_url, cursor_factory=psycopg2.extras.RealDictCursor)
        assert self._sqlite_path is not None
        conn = sqlite3.connect(str(self._sqlite_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _ph(self, count: int) -> str:
        token = "%s" if self.is_postgres else "?"
        return ", ".join([token] * count)

    def _q(self, sql: str) -> str:
        return sql.replace("?", "%s") if self.is_postgres else sql

    def _init_schema(self) -> None:
        pk = "SERIAL PRIMARY KEY" if self.is_postgres else "INTEGER PRIMARY KEY AUTOINCREMENT"
        stmts = [
            f"""
            CREATE TABLE IF NOT EXISTS model_versions (
                id {pk},
                version_tag TEXT UNIQUE NOT NULL,
                task TEXT NOT NULL,
                architecture TEXT NOT NULL,
                checkpoint_name TEXT NOT NULL,
                input_resolution INTEGER NOT NULL,
                dataset_version TEXT NOT NULL,
                split_version TEXT NOT NULL,
                temperature REAL NOT NULL,
                recommended_threshold REAL NOT NULL,
                status TEXT NOT NULL,
                limitations_json TEXT NOT NULL,
                metrics_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS inference_records (
                id {pk},
                request_id TEXT UNIQUE NOT NULL,
                image_sha256 TEXT NOT NULL,
                image_width INTEGER NOT NULL,
                image_height INTEGER NOT NULL,
                task TEXT NOT NULL,
                model_version TEXT NOT NULL,
                device TEXT NOT NULL,
                used_tta INTEGER NOT NULL,
                include_gradcam INTEGER NOT NULL,
                include_segmentation INTEGER NOT NULL,
                calibrated_probability REAL,
                threshold_used REAL,
                screening_category TEXT,
                abstained INTEGER NOT NULL,
                abstention_reasons_json TEXT NOT NULL,
                od_cup_to_disc_ratio REAL,
                latency_ms REAL NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS evaluation_runs (
                id {pk},
                run_name TEXT UNIQUE NOT NULL,
                model_version TEXT NOT NULL,
                dataset_name TEXT NOT NULL,
                split_type TEXT NOT NULL,
                n_samples INTEGER NOT NULL,
                n_positives INTEGER,
                auroc REAL,
                auprc REAL,
                sensitivity REAL,
                specificity REAL,
                f1 REAL,
                ece REAL,
                brier REAL,
                mean_dice REAL,
                od_dice REAL,
                oc_dice REAL,
                operating_point_note TEXT NOT NULL,
                leakage_audit_note TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS system_events (
                id {pk},
                level TEXT NOT NULL,
                event_type TEXT NOT NULL,
                message TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """,
        ]
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                for s in stmts:
                    cur.execute(s)
                conn.commit()
                run_migrations(conn, self.is_postgres)
            finally:
                conn.close()

    def _seed_verified_benchmarks(self) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                for m in SEED_MODEL_VERSIONS:
                    cur.execute(
                        self._q("SELECT 1 FROM model_versions WHERE version_tag = ?"),
                        (m["version_tag"],),
                    )
                    if cur.fetchone() is None:
                        cur.execute(
                            self._q(
                                f"""INSERT INTO model_versions
                                (version_tag, task, architecture, checkpoint_name, input_resolution,
                                 dataset_version, split_version, temperature, recommended_threshold,
                                 status, limitations_json, metrics_json, created_at)
                                VALUES ({self._ph(13)})"""
                            ),
                            (
                                m["version_tag"],
                                m["task"],
                                m["architecture"],
                                m["checkpoint_name"],
                                m["input_resolution"],
                                m["dataset_version"],
                                m["split_version"],
                                m["temperature"],
                                m["recommended_threshold"],
                                m["status"],
                                json.dumps(m["limitations"]),
                                json.dumps(m["metrics"]),
                                now,
                            ),
                        )
                    else:
                        # Refresh seeded evidence status and limitations on existing DBs too.
                        # Do not silently replace numeric metrics stored by an operator.
                        cur.execute(
                            self._q(
                                "UPDATE model_versions SET status = ?, limitations_json = ? WHERE version_tag = ?"
                            ),
                            (m["status"], json.dumps(m["limitations"]), m["version_tag"]),
                        )
                for e in SEED_EVALUATION_RUNS:
                    cur.execute(
                        self._q("SELECT 1 FROM evaluation_runs WHERE run_name = ?"),
                        (e["run_name"],),
                    )
                    if cur.fetchone() is None:
                        cur.execute(
                            self._q(
                                f"""INSERT INTO evaluation_runs
                                (run_name, model_version, dataset_name, split_type, n_samples, n_positives,
                                 auroc, auprc, sensitivity, specificity, f1, ece, brier,
                                 mean_dice, od_dice, oc_dice, operating_point_note, leakage_audit_note, created_at)
                                VALUES ({self._ph(19)})"""
                            ),
                            (
                                e["run_name"],
                                e["model_version"],
                                e["dataset_name"],
                                e["split_type"],
                                e["n_samples"],
                                e["n_positives"],
                                e["auroc"],
                                e["auprc"],
                                e["sensitivity"],
                                e["specificity"],
                                e["f1"],
                                e["ece"],
                                e["brier"],
                                e["mean_dice"],
                                e["od_dice"],
                                e["oc_dice"],
                                e["operating_point_note"],
                                e["leakage_audit_note"],
                                now,
                            ),
                        )
                    else:
                        # Existing rows need the same provenance warning as fresh databases.
                        cur.execute(
                            self._q(
                                "UPDATE evaluation_runs SET operating_point_note = ?, leakage_audit_note = ? WHERE run_name = ?"
                            ),
                            (e["operating_point_note"], e["leakage_audit_note"], e["run_name"]),
                        )
                conn.commit()
            finally:
                conn.close()

    def ping(self) -> bool:
        try:
            with self._lock:
                conn = self._connect()
                try:
                    cur = conn.cursor()
                    cur.execute("SELECT 1")
                    cur.fetchone()
                    return True
                finally:
                    conn.close()
        except Exception:
            return False

    def list_model_versions(self) -> List[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute("SELECT * FROM model_versions ORDER BY id ASC")
                rows = cur.fetchall()
            finally:
                conn.close()
        out = []
        for r in rows:
            d = dict(r)
            d["limitations"] = json.loads(d.pop("limitations_json"))
            d["metrics"] = json.loads(d.pop("metrics_json"))
            out.append(d)
        return out

    def list_evaluation_runs(self, split_type: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                if split_type:
                    cur.execute(
                        self._q("SELECT * FROM evaluation_runs WHERE split_type = ? ORDER BY id ASC"),
                        (split_type,),
                    )
                else:
                    cur.execute("SELECT * FROM evaluation_runs ORDER BY id ASC")
                rows = cur.fetchall()
            finally:
                conn.close()
        return [dict(r) for r in rows]

    def record_inference(self, rec: Dict[str, Any]) -> Dict[str, Any]:
        now = datetime.now(timezone.utc)
        expires = now + timedelta(days=self.retention_days)
        created_iso = now.isoformat()
        expires_iso = expires.isoformat()
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(
                    self._q(
                        f"""INSERT INTO inference_records
                        (request_id, image_sha256, image_width, image_height, task, model_version,
                         device, used_tta, include_gradcam, include_segmentation,
                         calibrated_probability, threshold_used, screening_category,
                         abstained, abstention_reasons_json, od_cup_to_disc_ratio,
                         latency_ms, created_at, expires_at)
                        VALUES ({self._ph(19)})"""
                    ),
                    (
                        rec["request_id"],
                        rec["image_sha256"],
                        int(rec["image_width"]),
                        int(rec["image_height"]),
                        rec["task"],
                        rec["model_version"],
                        rec["device"],
                        1 if rec.get("used_tta") else 0,
                        1 if rec.get("include_gradcam") else 0,
                        1 if rec.get("include_segmentation") else 0,
                        rec.get("calibrated_probability"),
                        rec.get("threshold_used"),
                        rec.get("screening_category"),
                        1 if rec.get("abstained") else 0,
                        json.dumps(rec.get("abstention_reasons", [])),
                        rec.get("od_cup_to_disc_ratio"),
                        float(rec["latency_ms"]),
                        created_iso,
                        expires_iso,
                    ),
                )
                conn.commit()
            finally:
                conn.close()
        return {**rec, "created_at": created_iso, "expires_at": expires_iso}

    def list_inference_records(self, limit: int = 50, offset: int = 0) -> List[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(
                    self._q(
                        "SELECT * FROM inference_records ORDER BY id DESC LIMIT ? OFFSET ?"
                    ),
                    (int(limit), int(offset)),
                )
                rows = cur.fetchall()
            finally:
                conn.close()
        out = []
        for r in rows:
            d = dict(r)
            d["used_tta"] = bool(d["used_tta"])
            d["include_gradcam"] = bool(d["include_gradcam"])
            d["include_segmentation"] = bool(d["include_segmentation"])
            d["abstained"] = bool(d["abstained"])
            d["abstention_reasons"] = json.loads(d.pop("abstention_reasons_json"))
            out.append(d)
        return out

    def count_inference_records(self) -> int:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute("SELECT COUNT(*) AS cnt FROM inference_records")
                row = cur.fetchone()
                return int(row["cnt"] if isinstance(row, dict) or hasattr(row, "keys") else row[0])
            finally:
                conn.close()

    def delete_inference_record(self, request_id: str) -> bool:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(
                    self._q("DELETE FROM inference_records WHERE request_id = ?"),
                    (request_id,),
                )
                deleted = cur.rowcount > 0
                conn.commit()
                return deleted
            finally:
                conn.close()

    def clear_inference_records(self) -> int:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute("DELETE FROM inference_records")
                count = int(cur.rowcount or 0)
                conn.commit()
                return count
            finally:
                conn.close()

    def purge_expired_records(self) -> int:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(
                    self._q("DELETE FROM inference_records WHERE expires_at < ?"),
                    (now_iso,),
                )
                inference_count = int(cur.rowcount or 0)
                cur.execute(
                    self._q("DELETE FROM screening_cases WHERE expires_at < ?"),
                    (now_iso,),
                )
                case_count = int(cur.rowcount or 0)
                conn.commit()
                return inference_count + case_count
            finally:
                conn.close()

    def log_event(self, level: str, event_type: str, message: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(
                    self._q(
                        f"INSERT INTO system_events (level, event_type, message, metadata_json, created_at) VALUES ({self._ph(5)})"
                    ),
                    (level.upper(), event_type, message, json.dumps(metadata or {}, default=str), now_iso),
                )
                conn.commit()
            finally:
                conn.close()

    def list_events(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(self._q("SELECT * FROM system_events ORDER BY id DESC LIMIT ?"), (int(limit),))
                rows = cur.fetchall()
            finally:
                conn.close()
        out = []
        for r in rows:
            d = dict(r)
            d["metadata"] = json.loads(d.pop("metadata_json"))
            out.append(d)
        return out

    @staticmethod
    def _validate_case_id(case_id: Optional[str]) -> str:
        if not case_id or not case_id.strip():
            return f"OCL-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
        cleaned = case_id.strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]{3,40}", cleaned):
            raise ValueError("Pseudonymous case_id must be 3-40 alphanumeric, '_' or '-' characters.")
        return cleaned

    def create_case(
        self,
        case_id: Optional[str] = None,
        eye_laterality: str = "Unspecified",
        clinical_notes: str = "",
    ) -> Dict[str, Any]:
        cid = self._validate_case_id(case_id)
        lat = eye_laterality if eye_laterality in {"OD", "OS", "OU", "Unspecified"} else "Unspecified"
        notes = (clinical_notes or "").strip()[:500]
        now = datetime.now(timezone.utc)
        expires = now + timedelta(days=self.retention_days)
        now_s, exp_s = now.isoformat(), expires.isoformat()

        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(self._q("SELECT * FROM screening_cases WHERE case_id = ?"), (cid,))
                existing = cur.fetchone()
                if existing is not None:
                    return self._case_row_to_dict(dict(existing))
                cur.execute(
                    self._q(
                        f"""INSERT INTO screening_cases
                        (case_id, eye_laterality, status, clinical_notes, requires_human_review,
                         created_at, updated_at, expires_at)
                        VALUES ({self._ph(8)})"""
                    ),
                    (cid, lat, "open", notes, 0, now_s, now_s, exp_s),
                )
                conn.commit()
                cur.execute(self._q("SELECT * FROM screening_cases WHERE case_id = ?"), (cid,))
                row = cur.fetchone()
                return self._case_row_to_dict(dict(row))
            finally:
                conn.close()

    def _case_row_to_dict(self, r: Dict[str, Any]) -> Dict[str, Any]:
        snap = None
        if r.get("report_snapshot_json"):
            try:
                snap = json.loads(r["report_snapshot_json"])
            except Exception:
                snap = None
        return {
            "case_id": r["case_id"],
            "eye_laterality": r["eye_laterality"],
            "status": r["status"],
            "clinical_notes": r.get("clinical_notes") or "",
            "latest_request_id": r.get("latest_request_id"),
            "quality_grade": r.get("quality_grade"),
            "glaucoma_probability": r.get("glaucoma_probability"),
            "dr_grade_label": r.get("dr_grade_label"),
            "requires_human_review": bool(r.get("requires_human_review")),
            "report_snapshot": snap,
            "created_at": r["created_at"],
            "updated_at": r["updated_at"],
            "expires_at": r["expires_at"],
        }

    def update_case_from_analysis(
        self,
        case_id: str,
        analysis_out: Dict[str, Any],
        eye_laterality: Optional[str] = None,
    ) -> Dict[str, Any]:
        # Serialize read-modify-write case snapshots within this API process.
        # The bilateral client also submits OD then OS sequentially.
        with self._case_update_lock:
            return self._update_case_from_analysis_locked(case_id, analysis_out, eye_laterality)

    def _update_case_from_analysis_locked(
        self,
        case_id: str,
        analysis_out: Dict[str, Any],
        eye_laterality: Optional[str] = None,
    ) -> Dict[str, Any]:
        cid = self._validate_case_id(case_id)
        self.create_case(case_id=cid)
        current_case = self.get_case(cid) or {}
        laterality = eye_laterality if eye_laterality in {"OD", "OS", "OU", "Unspecified"} else current_case.get("eye_laterality", "Unspecified")
        screening = analysis_out.get("screening") or {}
        dr = analysis_out.get("diabetic_retinopathy") or {}
        seg = analysis_out.get("segmentation") or {}
        qa = screening.get("quality_diagnostics") or {}
        unc = screening.get("uncertainty") or {}

        requires_review = bool(
            screening.get("abstained")
            or unc.get("requires_human_review")
            or (dr.get("icdr_grade") is not None and int(dr["icdr_grade"]) >= 2)
        )
        status = "review_required" if requires_review else "screened"
        quality_grade = qa.get("grade") or ("good" if qa.get("suitable", True) else "unusable")
        glaucoma_prob = screening.get("calibrated_probability")
        dr_label = dr.get("icdr_grade_label")

        snapshot = {
            "case_id": cid,
            "eye_laterality": laterality,
            "request_id": analysis_out.get("request_id"),
            "analysis_date": datetime.now(timezone.utc).isoformat(),
            "image_sha256": analysis_out.get("image_sha256"),
            "image_dimensions": f"{analysis_out.get('image_width')}x{analysis_out.get('image_height')}",
            "quality_assessment": {
                "suitable": qa.get("suitable", True),
                "grade": quality_grade,
                "laplacian_var": qa.get("laplacian_var"),
                "fg_mean_luma": qa.get("fg_mean_luma"),
                "rms_contrast": qa.get("rms_contrast"),
                "issues": qa.get("issues", []),
            },
            "glaucoma_screening": {
                "model_version": screening.get("model_version"),
                "calibrated_probability": glaucoma_prob,
                "screening_category": screening.get("screening_category"),
                "abstained": screening.get("abstained"),
                "confidence_tier": unc.get("confidence_tier"),
                "requires_human_review": unc.get("requires_human_review"),
                "review_reasons": unc.get("review_reasons", []),
            } if screening else None,
            "diabetic_retinopathy": {
                "model_version": dr.get("model_version"),
                "icdr_grade": dr.get("icdr_grade"),
                "icdr_grade_label": dr_label,
                "referable_dr_probability": dr.get("referable_dr_probability"),
                "vt_dr_probability": dr.get("vt_dr_probability"),
            } if dr else None,
            "optic_disc_morphology": seg.get("morphology") if seg else None,
            "recommendation": (
                "A model flag or image-quality concern was recorded. Qualified professional review is recommended; this output is not a diagnosis."
                if requires_review
                else "No elevated AI screening flag was observed. This does not rule out disease and does not replace assessment by a qualified eye-care professional."
            ),
            "disclaimer": analysis_out.get("disclaimer"),
        }

        # Keep a per-eye map so separate OD/OS analyses cannot overwrite each other.
        previous_snapshot = current_case.get("report_snapshot") or {}
        eye_reports = {}
        if isinstance(previous_snapshot, dict):
            existing_eye_reports = previous_snapshot.get("eye_reports")
            if isinstance(existing_eye_reports, dict):
                eye_reports.update(existing_eye_reports)
            elif previous_snapshot.get("request_id"):
                previous_eye = previous_snapshot.get("eye_laterality") or current_case.get("eye_laterality")
                if previous_eye in {"OD", "OS"}:
                    eye_reports[previous_eye] = {
                        key: value for key, value in previous_snapshot.items() if key != "eye_reports"
                    }
        if laterality in {"OD", "OS"}:
            eye_reports[laterality] = snapshot
        snapshot_bundle = dict(snapshot)
        snapshot_bundle["eye_reports"] = eye_reports
        snapshot_bundle["latest_eye_laterality"] = laterality

        def _eye_report_requires_review(report: Dict[str, Any]) -> bool:
            glaucoma = report.get("glaucoma_screening") or {}
            diabetic_retinopathy = report.get("diabetic_retinopathy") or {}
            return bool(
                glaucoma.get("abstained")
                or glaucoma.get("requires_human_review")
                or (
                    diabetic_retinopathy.get("icdr_grade") is not None
                    and int(diabetic_retinopathy.get("icdr_grade", 0)) >= 2
                )
            )

        any_eye_requires_review = requires_review or any(
            _eye_report_requires_review(report or {}) for report in eye_reports.values()
        )
        aggregate_status = "review_required" if any_eye_requires_review else status
        stored_laterality = "OU" if {"OD", "OS"}.issubset(eye_reports.keys()) else laterality

        now_s = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(
                    self._q(
                        """UPDATE screening_cases
                        SET eye_laterality = ?, status = ?, latest_request_id = ?, quality_grade = ?,
                            glaucoma_probability = ?, dr_grade_label = ?,
                            requires_human_review = ?, report_snapshot_json = ?, updated_at = ?
                        WHERE case_id = ?"""
                    ),
                    (
                        stored_laterality,
                        aggregate_status,
                        analysis_out.get("request_id"),
                        quality_grade,
                        glaucoma_prob,
                        dr_label,
                        1 if any_eye_requires_review else 0,
                        json.dumps(snapshot_bundle),
                        now_s,
                        cid,
                    ),
                )
                conn.commit()
                cur.execute(self._q("SELECT * FROM screening_cases WHERE case_id = ?"), (cid,))
                return self._case_row_to_dict(dict(cur.fetchone()))
            finally:
                conn.close()

    def list_cases(
        self,
        search: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[int, List[Dict[str, Any]]]:
        where = []
        params: List[Any] = []
        if status and status.strip():
            where.append("status = ?")
            params.append(status.strip())
        if search and search.strip():
            like = f"%{search.strip()}%"
            where.append("(case_id LIKE ? OR clinical_notes LIKE ? OR dr_grade_label LIKE ?)")
            params.extend([like, like, like])
        clause = f"WHERE {' AND '.join(where)}" if where else ""

        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(self._q(f"SELECT COUNT(*) AS cnt FROM screening_cases {clause}"), tuple(params))
                row = cur.fetchone()
                total = int(row["cnt"] if isinstance(row, dict) else row[0])
                cur.execute(
                    self._q(
                        f"SELECT * FROM screening_cases {clause} ORDER BY updated_at DESC LIMIT ? OFFSET ?"
                    ),
                    tuple(params + [int(limit), int(offset)]),
                )
                items = [self._case_row_to_dict(dict(r)) for r in cur.fetchall()]
                return total, items
            finally:
                conn.close()

    def get_case(self, case_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(self._q("SELECT * FROM screening_cases WHERE case_id = ?"), (case_id,))
                row = cur.fetchone()
                return self._case_row_to_dict(dict(row)) if row is not None else None
            finally:
                conn.close()

    def delete_case(self, case_id: str) -> bool:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(self._q("DELETE FROM screening_cases WHERE case_id = ?"), (case_id,))
                conn.commit()
                return cur.rowcount > 0
            finally:
                conn.close()

    def get_overview_stats(self) -> Dict[str, Any]:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute("SELECT COUNT(*) AS cnt FROM inference_records")
                total_inf = int((cur.fetchone()["cnt"] if self.is_postgres else cur.fetchone()[0]) if False else 0)
                cur.execute("SELECT COUNT(*) AS cnt, SUM(CASE WHEN abstained = 1 THEN 1 ELSE 0 END) AS abs_cnt, AVG(latency_ms) AS avg_lat FROM inference_records")
                inf_row = dict(cur.fetchone())
                cur.execute("SELECT COUNT(*) AS cnt, SUM(CASE WHEN requires_human_review = 1 THEN 1 ELSE 0 END) AS rev_cnt FROM screening_cases")
                case_row = dict(cur.fetchone())
                cur.execute("SELECT COUNT(*) AS cnt FROM model_versions")
                mv_row = dict(cur.fetchone())
                cur.execute("SELECT COUNT(*) AS cnt FROM evaluation_runs")
                ev_row = dict(cur.fetchone())
                return {
                    "total_screenings": int(inf_row.get("cnt") or 0),
                    "abstained_count": int(inf_row.get("abs_cnt") or 0),
                    "avg_db_latency_ms": round(float(inf_row.get("avg_lat") or 0.0), 2),
                    "total_cases": int(case_row.get("cnt") or 0),
                    "review_required_cases": int(case_row.get("rev_cnt") or 0),
                    "registered_models_count": int(mv_row.get("cnt") or 0),
                    "evaluation_runs_count": int(ev_row.get("cnt") or 0),
                }
            finally:
                conn.close()
