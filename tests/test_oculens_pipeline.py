"""
OcuLens AI v3 — Comprehensive Unit, End-to-End Integration & Failure Test Suite.

Preserves all 9 original v2 tests and adds:
  - End-to-end synthetic pipeline test: images + CSV -> ZIP -> 13-stage full-corpus
    pipeline -> TAR shards + streaming JSONL manifest -> direct TAR-shard Dataset
    loading -> epoch-varying reproducible augmentation -> patient-disjoint
    train/val/calibration splits -> segmentation dataset & Dice/IoU -> RIQA mapping
    -> FastAPI /predict & /report schema verification.
  - Optional live PyTorch 1-epoch training/checkpoint/Grad-CAM/U-Net test when torch
    is installed (automatically runs in Google Colab).
  - All 8 mandatory failure tests: corrupt ZIP, missing labels, duplicate images,
    missing shards, incorrect checksums, incomplete downloads, insufficient storage,
    and invalid configurations.

NOTE: Synthetic fixtures verify software correctness only and NEVER represent
real JustRAIGS clinical training results.
"""

from __future__ import annotations

import csv
import io
import importlib.util
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from fastapi.testclient import TestClient
from PIL import Image

from api.main import app, set_predictor
from scripts.phase1_acquire_and_shard import (
    AcquisitionError,
    check_free_disk_gb,
    compute_file_digest,
    download_file_resumable,
    verify_file_checksum,
)
from scripts.phase1_full_justraigs_pipeline import (
    CorpusAccountingLedger,
    measure_compression_fidelity,
    run_full_corpus_pipeline,
)
from src.data.augmentations import AugmentationPolicy, apply_fundus_augmentation
from src.data.dataset import FundusScreeningDataset, TarShardIndex, load_manifest_df
from src.data.preprocessing import PreprocessConfig, preprocess_fundus_rgb, to_model_tensor_np
from src.data.registry import RegistryValidationError, load_dataset_registry, validate_experiment_config
from src.data.splits import (
    build_leakage_groups,
    stratified_group_train_val_cal_split,
    stratified_group_train_val_test_split,
)
from src.data.validation import compute_basic_image_quality, compute_dhash64_rgb, find_near_duplicate_clusters
from src.evaluation.calibration import (
    binary_predictive_entropy,
    coverage_risk_curve,
    expected_calibration_error,
    fit_temperature_scaling,
    sigmoid_np,
)
from src.evaluation.external_validation import evaluate_external_cohort, evaluate_papila_dual_protocol
from src.evaluation.metrics import compute_binary_metrics, patient_level_bootstrap_ci
from src.evaluation.robustness import get_robustness_suite
from src.inference.predictor import RESEARCH_DISCLAIMER
from src.reporting.report_generator import build_research_report
from src.segmentation.dataset import ODOCSegmentationDataset, compute_dice_iou
from src.segmentation.morphology import compute_optic_disc_morphology

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import timm  # noqa: F401
    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False

MISSING_ML_DEPS = [d for d, ok in (("torch", HAS_TORCH), ("timm", HAS_TIMM)) if not ok]
HAS_ML_STACK = len(MISSING_ML_DEPS) == 0


def make_synthetic_fundus(size: int = 256, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), dtype=np.uint8)
    yy, xx = np.ogrid[:size, :size]
    cy, cx = size // 2, size // 2
    r = int(size * 0.36)
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2
    img[mask, 0] = rng.integers(140, 200, size=mask.sum(), dtype=np.uint8)
    img[mask, 1] = rng.integers(55, 95, size=mask.sum(), dtype=np.uint8)
    img[mask, 2] = rng.integers(30, 55, size=mask.sum(), dtype=np.uint8)
    od = (xx - (cx + r // 3)) ** 2 + (yy - cy) ** 2 <= (r // 5) ** 2
    img[od] = np.array([235, 195, 130], dtype=np.uint8)
    return img


class TestOcuLensPipeline(unittest.TestCase):
    """Original 9 baseline unit tests preserved and updated for v3."""

    def test_preprocessing_and_augmentation(self) -> None:
        raw = make_synthetic_fundus(256, seed=1)
        cfg = PreprocessConfig(image_size=128, crop_fov=True, apply_clahe=True)
        proc = preprocess_fundus_rgb(raw, cfg)
        self.assertEqual(proc.shape, (128, 128, 3))
        chw = to_model_tensor_np(proc, normalize_imagenet=True)
        self.assertEqual(chw.shape, (3, 128, 128))
        self.assertEqual(chw.dtype, np.float32)

        aug = apply_fundus_augmentation(proc, AugmentationPolicy(), np.random.default_rng(7))
        self.assertEqual(aug.shape, proc.shape)
        qual = compute_basic_image_quality(proc)
        self.assertGreater(qual["fg_fraction"], 0.4)

    def test_near_duplicate_and_leakage_proof_splitting(self) -> None:
        img_a = make_synthetic_fundus(128, seed=10)
        img_b = img_a.copy()
        img_c = make_synthetic_fundus(128, seed=99)
        hashes = {
            "IMG_1": compute_dhash64_rgb(img_a),
            "IMG_2": compute_dhash64_rgb(img_b),
            "IMG_3": compute_dhash64_rgb(img_c),
        }
        clusters = find_near_duplicate_clusters(hashes, max_hamming=2)
        self.assertTrue(any({"IMG_1", "IMG_2"}.issubset(set(c)) for c in clusters))

        rows = []
        for pat in range(40):
            lbl = 1 if pat < 10 else 0
            rows.append({"image_id": f"E{pat}_OD", "patient_id": f"P{pat}", "label": lbl})
            rows.append({"image_id": f"E{pat}_OS", "patient_id": f"P{pat}", "label": lbl})
        df = pd.DataFrame(rows)
        groups, stmt = build_leakage_groups(df, image_id_col="image_id", patient_id_col="patient_id")
        self.assertIn("Patient-disjoint", stmt)
        df["leakage_group"] = groups
        split_df = stratified_group_train_val_test_split(df, label_col="label", seed=42)
        self.assertEqual(set(split_df["split"].unique()), {"train", "val", "test"})
        self.assertEqual(int(split_df.groupby("patient_id")["split"].nunique().max()), 1)

    def test_metrics_calibration_and_bootstrap_ci(self) -> None:
        rng = np.random.default_rng(123)
        y = np.array([1] * 30 + [0] * 170)
        logits = np.where(y == 1, rng.normal(2.2, 0.9, size=len(y)), rng.normal(-2.0, 0.9, size=len(y)))
        probs = sigmoid_np(logits)
        m = compute_binary_metrics(y, probs, threshold=0.5)
        self.assertGreater(m["auroc"], 0.90)
        self.assertGreater(m["pr_auc"], 0.70)

        temp = fit_temperature_scaling(logits, y)
        self.assertGreater(temp, 0.05)
        cal_probs = sigmoid_np(logits / temp)
        ece = expected_calibration_error(y, cal_probs)
        self.assertLessEqual(ece["ece"], 0.25)

        ent = binary_predictive_entropy(cal_probs)
        curve = coverage_risk_curve(y, cal_probs, ent, threshold=0.5)
        self.assertEqual(len(curve), 7)

        pat_ids = [f"P{i // 2}" for i in range(len(y))]
        cis = patient_level_bootstrap_ci(y, cal_probs, patient_ids=pat_ids, n_bootstrap=100, seed=42)
        self.assertEqual(cis["auroc_95ci"]["unit"], "patient")
        self.assertLessEqual(cis["auroc_95ci"]["low"], cis["auroc_95ci"]["high"])

    def test_robustness_suite_and_external_validation(self) -> None:
        img = make_synthetic_fundus(128, seed=3)
        suite = get_robustness_suite()
        self.assertGreaterEqual(len(suite), 8)
        for name, fn in suite.items():
            out = fn(img)
            self.assertEqual(out.shape, img.shape, msg=f"Failed condition {name}")

        papila_df = pd.DataFrame(
            {
                "patient_id": [f"P{i // 2}" for i in range(60)],
                "raw_diagnosis": ["healthy"] * 36 + ["glaucoma"] * 12 + ["suspect"] * 12,
                "prob_calibrated": [0.1] * 36 + [0.85] * 12 + [0.55] * 12,
            }
        )
        dual = evaluate_papila_dual_protocol(papila_df, n_bootstrap=50)
        self.assertEqual(dual["protocol_a_strict_exclude_suspect"]["overall"]["n_samples"], 48)
        self.assertEqual(dual["protocol_b_screening_include_suspect"]["overall"]["n_samples"], 60)

        refuge_df = pd.DataFrame(
            {
                "label": [1] * 5 + [0] * 25 + [1] * 5 + [0] * 25,
                "prob_calibrated": [0.8] * 5 + [0.1] * 25 + [0.75] * 5 + [0.15] * 25,
                "camera": ["Zeiss Visucam 500"] * 30 + ["Canon CR-2"] * 30,
            }
        )
        ref_res = evaluate_external_cohort("REFUGE", refuge_df, subgroup_col="camera", n_bootstrap=50)
        self.assertIn("Zeiss Visucam 500", ref_res["subgroups"])
        self.assertIn("Canon CR-2", ref_res["subgroups"])

    def test_fastapi_endpoints_predict_and_report(self) -> None:
        class MockPredictor:
            metadata = {
                "experiment_id": "unit_test_mock",
                "architecture": "resnet50",
                "temperature": 1.15,
                "iqa_model_loaded": False,
                "segmentation_model_loaded": False,
            }

            def predict_rgb(self, rgb, threshold=0.5, include_gradcam=True):
                return {
                    "category": "non_referable_glaucoma",
                    "calibrated_probability": 0.12,
                    "uncertainty": {"predictive_entropy": 0.36, "mc_dropout_std": 0.02, "mc_passes": 10},
                    "abstain": False,
                    "abstention_reasons": [],
                    "quality_diagnostics": {
                        **compute_basic_image_quality(rgb),
                        "riqa_source": "heuristic_diagnostics_only",
                        "riqa_class": None,
                        "riqa_probabilities": None,
                    },
                    "anatomical_analysis": None,
                    "gradcam_overlay_png_base64": None,
                    "gradcam_border_audit": {"border_attention_fraction": 0.04, "border_shortcut_warning": False},
                    "model_metadata": self.metadata,
                    "disclaimer": RESEARCH_DISCLAIMER,
                }

        set_predictor(MockPredictor())
        client = TestClient(app)
        h = client.get("/health")
        self.assertEqual(h.status_code, 200)
        self.assertTrue(h.json()["model_loaded"])

        buf = io.BytesIO()
        Image.fromarray(make_synthetic_fundus(128, seed=2)).save(buf, format="JPEG")
        r = client.post("/predict", files={"file": ("eye.jpg", buf.getvalue(), "image/jpeg")})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["category"], "non_referable_glaucoma")

        rep = client.post("/report", files={"file": ("eye.jpg", buf.getvalue(), "image/jpeg")})
        self.assertEqual(rep.status_code, 200)
        self.assertEqual(rep.json()["anatomical_analysis"]["status"], "not_available_unvalidated")
        self.assertIn("NOT a clinical diagnostic", rep.json()["disclaimer"])

    def test_full_corpus_mutually_exclusive_accounting_and_fidelity(self) -> None:
        ledger = CorpusAccountingLedger(
            expected_records=10,
            downloaded_records=10,
            extracted_records=10,
            readable_records=9,
            labelled_records=8,
        )
        for _ in range(5):
            ledger.record_terminal("assigned_train")
        ledger.record_terminal("assigned_val")
        ledger.record_terminal("assigned_calibration")
        ledger.record_terminal("excluded_corrupted", "decode_error")
        ledger.record_terminal("excluded_duplicate", "exact_sha256_duplicate")
        ledger.record_terminal("excluded_missing_label", "missing_label")
        summary = ledger.validate_accounting(strict_expected=True)
        self.assertTrue(summary["accounting_clean"])
        self.assertEqual(summary["unaccounted_extracted_records"], 0)

        fid = measure_compression_fidelity(make_synthetic_fundus(128, seed=4), qualities=(95, 80))
        self.assertGreater(fid[1]["psnr_db"], fid[2]["psnr_db"])

    def test_optic_disc_morphology_and_research_report(self) -> None:
        od = np.zeros((100, 100), dtype=np.uint8)
        oc = np.zeros((100, 100), dtype=np.uint8)
        od[20:80, 20:80] = 1
        oc[35:65, 35:65] = 1
        morph = compute_optic_disc_morphology(od, oc, eye_laterality="OD")
        self.assertTrue(morph["valid"])
        self.assertAlmostEqual(morph["vcdr"], 0.5, places=3)

        mock_screen = {
            "category": "referable_glaucoma_screening_flag",
            "calibrated_probability": 0.84,
            "abstain": False,
            "abstention_reasons": [],
            "quality_diagnostics": {"laplacian_var": 45.0, "fg_mean_luma": 90.0, "fg_fraction": 0.72},
            "uncertainty": {"predictive_entropy": 0.44, "mc_dropout_std": 0.03, "mc_passes": 20},
            "gradcam_overlay_png_base64": None,
            "gradcam_border_audit": {"border_attention_fraction": 0.05, "border_shortcut_warning": False},
            "model_metadata": {"experiment_id": "exp_a", "architecture": "convnext_tiny"},
        }
        rep_unval = build_research_report("IMG_001", mock_screen, morph, segmentation_validated=False)
        self.assertEqual(rep_unval["anatomical_analysis"]["status"], "not_available_unvalidated")
        rep_val = build_research_report("IMG_001", mock_screen, morph, segmentation_validated=True)
        self.assertAlmostEqual(rep_val["anatomical_analysis"]["vcdr"], 0.5, places=3)

    def test_registry_and_experiment_configs_valid(self) -> None:
        reg = load_dataset_registry(Path("configs/datasets.yaml"))
        for cfg_name in ("exp_a_justraigs.yaml", "exp_b_justraigs_brset.yaml", "exp_c_iqa.yaml"):
            exp_cfg = yaml.safe_load((Path("configs") / cfg_name).read_text(encoding="utf-8"))
            validate_experiment_config(exp_cfg, reg, enforce_license_gates=False)


class TestOcuLensEndToEndIntegration(unittest.TestCase):
    """Full synthetic ZIP -> 13-stage pipeline -> TAR shards -> Dataset -> Splits -> Seg integration."""

    def test_end_to_end_zip_to_tar_shards_splits_and_epoch_augmentations(self) -> None:
        with tempfile.TemporaryDirectory(prefix="oculens_e2e_") as tmp:
            tmp_path = Path(tmp)
            zpath = tmp_path / "synthetic_part1.zip"
            label_csv = tmp_path / "labels.csv"

            # 1. Create 18 unique valid images (9 patients x 2 eyes), 1 exact duplicate, 1 corrupt, 1 unlabelled
            img_bytes_list = []
            with zipfile.ZipFile(zpath, "w") as zf, label_csv.open("w", newline="", encoding="utf-8") as lf:
                writer = csv.writer(lf)
                writer.writerow(["Eye ID", "Patient ID", "Final Label"])
                for pat in range(9):
                    lbl = "RG" if pat < 3 else "NRG"
                    for eye in ("OD", "OS"):
                        stem = f"P{pat:02d}_{eye}"
                        buf = io.BytesIO()
                        Image.fromarray(make_synthetic_fundus(160, seed=pat * 10 + (0 if eye == "OD" else 1))).save(
                            buf, format="JPEG", quality=92
                        )
                        raw = buf.getvalue()
                        img_bytes_list.append(raw)
                        zf.writestr(f"{stem}.jpg", raw)
                        writer.writerow([stem, f"PAT_{pat:02d}", lbl])

                # Add 1 exact duplicate, 1 corrupt file, 1 unlabelled image
                zf.writestr("Z_DUP_001.jpg", img_bytes_list[0])
                writer.writerow(["Z_DUP_001", "PAT_00", "RG"])
                zf.writestr("CORRUPT_001.jpg", b"not-a-valid-jpeg")
                buf_un = io.BytesIO()
                Image.fromarray(make_synthetic_fundus(160, seed=999)).save(buf_un, format="JPEG")
                zf.writestr("UNLABELLED_001.jpg", buf_un.getvalue())

            checksum = f"md5:{compute_file_digest(zpath, 'md5')}"

            # 2. Run 13-stage full corpus pipeline
            res = run_full_corpus_pipeline(
                zip_archives=[zpath],
                output_dir=tmp_path / "processed",
                dataset_name="synth_justraigs",
                label_csv=label_csv,
                id_col="Eye ID",
                label_col="Final Label",
                patient_col="Patient ID",
                expected_records=21,
                archive_checksums={zpath.name: checksum},
                target_size=128,
                images_per_shard=10,
            )
            self.assertTrue(res["accounting"]["accounting_clean"])
            self.assertTrue(res["verification"]["verified"])
            led = res["accounting"]["ledger"]
            self.assertEqual(led["extracted_records"], 21)
            self.assertEqual(led["assigned_unsplit"], 18)
            self.assertEqual(led["excluded_duplicate"], 1)
            self.assertEqual(led["excluded_corrupted"], 1)
            self.assertEqual(led["excluded_missing_label"], 1)

            # 3. Load streaming JSONL manifest & build patient-disjoint train/val/calibration splits
            df = load_manifest_df(Path(res["manifest_jsonl"]))
            ok_df = df[df["processing_status"] == "ok"].reset_index(drop=True)
            self.assertEqual(len(ok_df), 18)
            groups, stmt = build_leakage_groups(ok_df, image_id_col="image_id", patient_id_col="patient_id")
            self.assertIn("Patient-disjoint", stmt)
            ok_df["leakage_group"] = groups
            split_df = stratified_group_train_val_cal_split(ok_df, label_col="label", val_frac=0.22, cal_frac=0.22, seed=42)
            self.assertEqual(set(split_df["split"].unique()), {"train", "val", "calibration"})
            self.assertEqual(int(split_df.groupby("patient_id")["split"].nunique().max()), 1)

            # 4. Load directly from TAR shards via FundusScreeningDataset & test epoch-varying augmentation
            ds = FundusScreeningDataset(
                split_df,
                preprocess_cfg=PreprocessConfig(image_size=128),
                aug_policy=AugmentationPolicy(),
                seed=42,
            )
            self.assertTrue(ds.use_tar_shards)
            ds.set_epoch(1)
            sample_e1 = ds[0]
            ds.set_epoch(2)
            sample_e2 = ds[0]
            arr1 = sample_e1["image"].numpy() if HAS_TORCH else sample_e1["image"]
            arr2 = sample_e2["image"].numpy() if HAS_TORCH else sample_e2["image"]
            self.assertEqual(arr1.shape, (3, 128, 128))
            self.assertFalse(np.allclose(arr1, arr2), "Augmentation must vary reproducibly across epochs")

    def test_segmentation_dataset_and_dice_iou(self) -> None:
        with tempfile.TemporaryDirectory(prefix="oculens_seg_") as tmp:
            tmp_path = Path(tmp)
            img_p = tmp_path / "f1.png"
            od_p = tmp_path / "od1.png"
            oc_p = tmp_path / "oc1.png"
            Image.fromarray(make_synthetic_fundus(128, seed=8)).save(img_p)
            od = np.zeros((128, 128), dtype=np.uint8)
            oc = np.zeros((128, 128), dtype=np.uint8)
            od[30:90, 30:90] = 255
            oc[45:75, 45:75] = 255
            Image.fromarray(od).save(od_p)
            Image.fromarray(oc).save(oc_p)

            seg_df = pd.DataFrame([{"image_path": str(img_p), "od_mask_path": str(od_p), "oc_mask_path": str(oc_p)}])
            ds = ODOCSegmentationDataset(seg_df, image_size=64)
            item = ds[0]
            m_arr = item["mask"].numpy() if HAS_TORCH else item["mask"]
            self.assertEqual(m_arr.shape, (2, 64, 64))
            scores = compute_dice_iou(m_arr[0], m_arr[0])
            self.assertAlmostEqual(scores["dice"], 1.0, places=4)
            self.assertAlmostEqual(scores["iou"], 1.0, places=4)


class TestOcuLensFailureModes(unittest.TestCase):
    """All 8 required failure-mode tests (Section 6)."""

    def test_1_corrupt_zip_raises_bad_zip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_zip = Path(tmp) / "corrupt.zip"
            bad_zip.write_bytes(b"this-is-not-a-zip")
            with self.assertRaises(zipfile.BadZipFile):
                run_full_corpus_pipeline([bad_zip], Path(tmp) / "out")

    def test_2_missing_shard_raises_file_not_found(self) -> None:
        with self.assertRaises(FileNotFoundError):
            TarShardIndex(["/nonexistent/path/missing_shard.tar"])

    def test_3_incorrect_checksum_raises_acquisition_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "archive.bin"
            f.write_bytes(b"real-bytes")
            with self.assertRaises(AcquisitionError):
                verify_file_checksum(f, "md5:00000000000000000000000000000000")

    def test_4_incomplete_download_raises_acquisition_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "partial.zip"
            f.write_bytes(b"12345")
            with self.assertRaises(AcquisitionError):
                download_file_resumable("http://invalid.local/file.zip", f, expected_size_bytes=99999)

    def test_5_insufficient_storage_raises_acquisition_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(AcquisitionError):
                check_free_disk_gb(Path(tmp), required_gb=999_999.0)

    def test_6_invalid_configs_rejected_by_registry(self) -> None:
        reg = load_dataset_registry(Path("configs/datasets.yaml"))
        # Missing dataset ID
        with self.assertRaises(RegistryValidationError):
            validate_experiment_config({"experiment_id": "bad1", "training_datasets": ["nonexistent_ds"]}, reg)
        # Locked license gate
        with self.assertRaises(RegistryValidationError):
            validate_experiment_config({"experiment_id": "bad2", "training_datasets": ["justraigs"]}, reg, enforce_license_gates=True)
        # Train/external overlap
        with self.assertRaises(RegistryValidationError):
            validate_experiment_config(
                {"experiment_id": "bad3", "training_datasets": ["brset"], "external_evaluation_datasets": ["brset"]},
                reg,
                enforce_license_gates=False,
            )
        # Excluded aggregator SMDG-19
        with self.assertRaises(RegistryValidationError):
            validate_experiment_config({"experiment_id": "bad4", "training_datasets": ["smdg_19"]}, reg, enforce_license_gates=False)



PROJECT_ROOT_V335 = Path(__file__).resolve().parents[1]


class TestOcuLensV335FinalReliability(unittest.TestCase):
    """v3.3.5 tests: ZIP-only Kaggle bootstrap, safe ZIP extraction, CLI arg mapping, automatic non-bypassable cloud detection, task-aware manifest preflight, and launcher config enforcement."""

    def test_safe_extract_zip_blocks_traversal_and_skips_dataset_dirs(self) -> None:
        from src.utils.kaggle_env import KaggleStorageError, safe_extract_zip

        # Path traversal rejection
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            bad_zip = tp / "evil.zip"
            with zipfile.ZipFile(bad_zip, "w") as zf:
                zf.writestr("../escape.txt", "boom")
            with self.assertRaises(KaggleStorageError):
                safe_extract_zip(bad_zip, tp / "out")

            abs_zip = tp / "abs.zip"
            with zipfile.ZipFile(abs_zip, "w") as zf:
                zf.writestr("/etc/evil.txt", "boom")
            with self.assertRaises(KaggleStorageError):
                safe_extract_zip(abs_zip, tp / "out2")

            # Valid zip with data/ and shards/ skipped
            ok_zip = tp / "OcuLens-AI-v3.3.5.zip"
            with zipfile.ZipFile(ok_zip, "w") as zf:
                zf.writestr("OcuLens-AI/README.md", "# OcuLens")
                zf.writestr("OcuLens-AI/src/__init__.py", "")
                zf.writestr("OcuLens-AI/configs/datasets.yaml", "datasets: {}")
                zf.writestr("OcuLens-AI/notebooks/nb.ipynb", "{}")
                zf.writestr("OcuLens-AI/data/raw.bin", "skipme")
                zf.writestr("OcuLens-AI/shards/s0.tar", "skipme")
            out_dir = tp / "out_ok"
            safe_extract_zip(ok_zip, out_dir)
            self.assertTrue((out_dir / "OcuLens-AI" / "README.md").exists())
            self.assertFalse((out_dir / "OcuLens-AI" / "data").exists())
            self.assertFalse((out_dir / "OcuLens-AI" / "shards").exists())

    def test_zip_only_kaggle_notebook_cell1_bootstrap(self) -> None:
        nb_path = PROJECT_ROOT_V335 / "notebooks" / "OcuLens_AI_Kaggle_Pipeline.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        cell1 = "".join(nb["cells"][1]["source"])
        # Cell 1 must define bootstrap_kaggle_project using stdlib BEFORE importing src.utils.kaggle_env
        idx_def = cell1.index("def bootstrap_kaggle_project")
        idx_imp = cell1.index("from src.utils.kaggle_env import")
        self.assertLess(idx_def, idx_imp)

        # Extract only the stdlib definitions before execution and run bootstrap_kaggle_project on a ZIP-only input
        preamble = cell1.split("bootstrapped_root = bootstrap_kaggle_project()")[0]
        ns: dict = {}
        exec(compile(preamble, str(nb_path), "exec"), ns)

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            inp, wrk = tp / "input", tp / "working"
            inp.mkdir()
            zp = inp / "OcuLens-AI-v3.3.5.zip"
            with zipfile.ZipFile(zp, "w") as zf:
                zf.writestr("OcuLens-AI/README.md", "# OcuLens")
                zf.writestr("OcuLens-AI/src/__init__.py", "")
                zf.writestr("OcuLens-AI/configs/datasets.yaml", "datasets: {}")
                zf.writestr("OcuLens-AI/notebooks/OcuLens_AI_Kaggle_Pipeline.ipynb", "{}")
                zf.writestr("OcuLens-AI/data/huge.bin", "ignored")
            boot_dir = ns["bootstrap_kaggle_project"](working_root=wrk, input_root=inp, explicit_path=None)
            self.assertTrue((Path(boot_dir) / "README.md").exists())
            self.assertTrue((Path(boot_dir) / "src" / "__init__.py").exists())
            self.assertFalse((Path(boot_dir) / "data").exists())

    def test_segmentation_cli_argument_parsing_and_keyword_mapping(self) -> None:
        from unittest import mock
        from src.segmentation import train_segmentation as seg_mod

        parser = seg_mod.build_arg_parser()
        args = parser.parse_args([
            "--manifest-csv", "seg.csv",
            "--out-ckpt", "out.pt",
            "--dataset-id", "chaksu",
            "--registry-path", "configs/datasets.yaml",
            "--image-size", "256",
            "--epochs", "3",
            "--batch-size", "4",
            "--lr", "0.0005",
            "--seed", "99",
        ])
        self.assertEqual(args.dataset_id, "chaksu")
        self.assertEqual(args.image_size, 256)

        with mock.patch.object(seg_mod, "train_segmentation", return_value={"status": "ok"}) as mocked:
            seg_mod.main([
                "--manifest-csv", "seg.csv",
                "--out-ckpt", "out.pt",
                "--dataset-id", "chaksu",
                "--registry-path", "configs/datasets.yaml",
                "--image-size", "256",
                "--epochs", "3",
                "--batch-size", "4",
                "--lr", "0.0005",
                "--seed", "99",
            ])
            mocked.assert_called_once()
            _, kwargs = mocked.call_args
            self.assertEqual(kwargs["dataset_id"], "chaksu")
            self.assertEqual(kwargs["image_size"], 256)
            self.assertEqual(kwargs["epochs"], 3)
            self.assertEqual(kwargs["batch_size"], 4)
            self.assertAlmostEqual(kwargs["lr"], 0.0005)
            self.assertEqual(kwargs["seed"], 99)

    def test_iqa_cli_argument_parsing_and_automatic_cloud_gate(self) -> None:
        from unittest import mock
        from src.training import train_iqa as iqa_mod
        from src.data.registry import RegistryValidationError, load_dataset_registry, validate_experiment_config

        with mock.patch.object(iqa_mod, "train_iqa_model", return_value={"status": "ok"}) as mocked:
            iqa_mod.main([
                "--manifest-csv", "iqa.csv",
                "--out-ckpt", "iqa.pt",
                "--dataset-id", "eyeq",
                "--registry-path", "configs/datasets.yaml",
                "--epochs", "2",
                "--batch-size", "8",
                "--lr", "0.001",
                "--image-size", "224",
                "--seed", "7",
            ])
            mocked.assert_called_once()
            _, kwargs = mocked.call_args
            self.assertEqual(kwargs["dataset_id"], "eyeq")
            self.assertEqual(kwargs["registry_path"], Path("configs/datasets.yaml"))
            self.assertEqual(kwargs["epochs"], 2)

        # EyeQ has third_party_cloud_processing_permitted: null -> MUST be blocked in Kaggle cloud even if cloud_environment=False
        reg = load_dataset_registry(PROJECT_ROOT_V335 / "configs" / "datasets.yaml")
        with mock.patch.dict("os.environ", {"KAGGLE_KERNEL_RUN_TYPE": "Interactive"}, clear=False):
            with self.assertRaises(RegistryValidationError):
                validate_experiment_config(
                    {"experiment_id": "iqa_cloud", "task": "iqa", "training_datasets": ["eyeq"]},
                    reg,
                    enforce_license_gates=True,
                    cloud_environment=False,
                )

    def test_automatic_non_bypassable_cloud_detection_train_and_external_eval(self) -> None:
        from unittest import mock
        from src.data.registry import (
            RegistryValidationError,
            detect_cloud_execution_environment,
            load_dataset_registry,
            resolve_effective_cloud_status,
            validate_experiment_config,
        )

        # Detect Kaggle, Colab, RunPod
        with mock.patch.dict("os.environ", {"KAGGLE_KERNEL_RUN_TYPE": "Batch"}, clear=True):
            det = detect_cloud_execution_environment()
            self.assertTrue(det["is_cloud"])
            self.assertEqual(det["provider"], "kaggle")
            eff = resolve_effective_cloud_status(explicit_cloud_environment=False)
            self.assertTrue(eff["effective_cloud"])

        with mock.patch.dict("os.environ", {"COLAB_GPU": "0"}, clear=True):
            self.assertEqual(detect_cloud_execution_environment()["provider"], "google_colab")

        with mock.patch.dict("os.environ", {"RUNPOD_POD_ID": "pod123"}, clear=True):
            self.assertEqual(detect_cloud_execution_environment()["provider"], "runpod")

        # External evaluation dataset with third_party_cloud_processing_permitted: null MUST also be blocked in cloud
        reg = load_dataset_registry(PROJECT_ROOT_V335 / "configs" / "datasets.yaml")
        with mock.patch.dict("os.environ", {"KAGGLE_KERNEL_RUN_TYPE": "Interactive"}, clear=False):
            with self.assertRaises(RegistryValidationError):
                validate_experiment_config(
                    {
                        "experiment_id": "ext_eval_cloud",
                        "task": "glaucoma_screening",
                        "training_datasets": ["chaksu"],
                        "external_evaluation_datasets": ["brset"],
                    },
                    reg,
                    enforce_license_gates=True,
                    cloud_environment=False,
                )

    def test_task_aware_kaggle_manifest_preflight_segmentation_and_iqa(self) -> None:
        from src.utils.kaggle_env import KaggleStorageError, generate_kaggle_training_config, resolve_kaggle_manifest

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            # 1. Segmentation manifest with relative paths
            seg_dir = tp / "seg_attached"
            (seg_dir / "imgs").mkdir(parents=True)
            (seg_dir / "masks").mkdir(parents=True)
            Image.fromarray(make_synthetic_fundus(64, seed=1)).save(seg_dir / "imgs" / "f1.png")
            Image.fromarray(np.full((64, 64), 255, dtype=np.uint8)).save(seg_dir / "masks" / "od1.png")
            Image.fromarray(np.full((64, 64), 128, dtype=np.uint8)).save(seg_dir / "masks" / "oc1.png")
            seg_csv = seg_dir / "seg_manifest.csv"
            with seg_csv.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=["image_path", "od_mask_path", "oc_mask_path", "split"])
                w.writeheader()
                w.writerow({
                    "image_path": "imgs/f1.png",
                    "od_mask_path": "masks/od1.png",
                    "oc_mask_path": "masks/oc1.png",
                    "split": "train",
                })
                w.writerow({
                    "image_path": "imgs/f1.png",
                    "od_mask_path": "masks/od1.png",
                    "oc_mask_path": "masks/oc1.png",
                    "split": "val",
                })
            res_seg = resolve_kaggle_manifest(seg_dir, task="segmentation")
            self.assertEqual(res_seg["task"], "segmentation")
            self.assertFalse(res_seg["tar_streaming_supported"])
            self.assertIsNotNone(res_seg["sample_decoded_shape"])
            self.assertIsNotNone(res_seg["sample_mask_shape"])

            # Classification config generator MUST block task='segmentation'
            with self.assertRaises(KaggleStorageError):
                generate_kaggle_training_config(
                    base_config_path=PROJECT_ROOT_V335 / "configs" / "train_baseline.yaml",
                    working_oculens_dir=tp / "working",
                    manifest_path=seg_csv,
                    attached_input_dir=seg_dir,
                    dataset_id="chaksu",
                    task="segmentation",
                )

            # 2. IQA manifest
            iqa_dir = tp / "iqa_attached"
            (iqa_dir / "imgs").mkdir(parents=True)
            Image.fromarray(make_synthetic_fundus(64, seed=2)).save(iqa_dir / "imgs" / "q1.png")
            iqa_csv = iqa_dir / "iqa_manifest.csv"
            with iqa_csv.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=["image_path", "iqa_label", "split"])
                w.writeheader()
                w.writerow({"image_path": "imgs/q1.png", "iqa_label": "0", "split": "train"})
            res_iqa = resolve_kaggle_manifest(iqa_dir, task="iqa")
            self.assertEqual(res_iqa["task"], "iqa")
            self.assertIsNotNone(res_iqa["sample_decoded_shape"])

    def test_kaggle_run_training_launcher_requires_resolved_config(self) -> None:
        import subprocess

        launcher = PROJECT_ROOT_V335 / "platforms" / "kaggle" / "run_training.sh"
        txt = launcher.read_text(encoding="utf-8")
        self.assertIn("kaggle_resolved_train_config.yaml", txt)
        self.assertNotIn("configs/train_baseline.yaml", txt.split("[BLOCKED]")[0])

        with tempfile.TemporaryDirectory() as tmp:
            missing_cfg = Path(tmp) / "does_not_exist.yaml"
            import os as _os
            env = dict(_os.environ, OCULENS_KAGGLE_WORKING_DIR=str(Path(tmp) / "wrk"))
            proc = subprocess.run(
                ["bash", str(launcher), "--task", "classification", "--config", str(missing_cfg)],
                cwd=str(PROJECT_ROOT_V335),
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("[BLOCKED]", proc.stderr + proc.stdout)


class TestOcuLensV336EntryPointFixes(unittest.TestCase):
    """v3.3.6 tests: function-level train_segmentation() and train_iqa_model() execution past registry + seeding (catching UnboundLocalError), licensing-before-torch ordering, classification config/gates, and GPU smoke checks."""

    @staticmethod
    def _build_fake_torch_modules(seed_log: list, saved_ckpts: list):
        """Lightweight fake torch/nn/DataLoader stack so function-level execution through seeding, data, model, optimizer, eval, and checkpoint save runs deterministically even without torch/timm."""
        import types

        class FakeArray:
            def __init__(self, arr):
                self._arr = np.asarray(arr, dtype=np.float32)

            def to(self, _dev):
                return self

            def long(self):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return self._arr

            def clone(self):
                return FakeArray(self._arr.copy())

            def argmax(self, dim=1):
                return FakeArray(np.argmax(self._arr, axis=dim))

            def __eq__(self, other):
                o = other._arr if isinstance(other, FakeArray) else np.asarray(other)
                return FakeArray((self._arr == o).astype(np.float32))

            def sum(self):
                return self

            def item(self):
                return float(np.sum(self._arr))

            def numel(self):
                return int(self._arr.size)

            def backward(self):
                pass

        class FakeNoGrad:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        class FakeOptimizer:
            def __init__(self, params, lr=1e-3, weight_decay=0.0):
                self.steps = 0

            def zero_grad(self, set_to_none=True):
                pass

            def step(self):
                self.steps += 1

            def state_dict(self):
                return {'steps': self.steps}

        fake_torch = types.ModuleType("torch")
        fake_torch.manual_seed = lambda s: seed_log.append(int(s))
        fake_torch.get_rng_state = lambda: FakeArray([1.0])
        fake_torch.set_rng_state = lambda _s: None
        fake_torch.cuda = types.SimpleNamespace(
            is_available=lambda: False,
            manual_seed_all=lambda s: seed_log.append(("cuda", int(s))),
        )
        fake_torch.no_grad = lambda: FakeNoGrad()
        fake_torch.sigmoid = lambda x: FakeArray(1.0 / (1.0 + np.exp(-x.numpy())))
        fake_torch.optim = types.SimpleNamespace(AdamW=FakeOptimizer)
        fake_torch.save = lambda obj, path: (
            Path(path).write_bytes(b"FAKE_CKPT"),
            saved_ckpts.append((str(path), obj)),
        )

        fake_nn = types.ModuleType("torch.nn")
        fake_nn.CrossEntropyLoss = lambda: (lambda logits, targets: FakeArray([0.25]))
        fake_torch.nn = fake_nn

        class FakeDataLoader:
            def __init__(self, ds, batch_size=2, shuffle=False, drop_last=False):
                self.ds = ds
                self.batch_size = batch_size

            def __iter__(self):
                batch_imgs, batch_masks, batch_labels = [], [], []
                for i in range(len(self.ds)):
                    item = self.ds[i]
                    batch_imgs.append(np.asarray(item["image"], dtype=np.float32))
                    if "mask" in item:
                        batch_masks.append(np.asarray(item["mask"], dtype=np.float32))
                    if "label" in item:
                        batch_labels.append(item["label"])
                out = {"image": FakeArray(np.stack(batch_imgs, axis=0))}
                if batch_masks:
                    out["mask"] = FakeArray(np.stack(batch_masks, axis=0))
                if batch_labels:
                    out["label"] = FakeArray(np.asarray(batch_labels, dtype=np.float32))
                yield out

        fake_utils = types.ModuleType("torch.utils")
        fake_utils_data = types.ModuleType("torch.utils.data")
        fake_utils_data.DataLoader = FakeDataLoader
        fake_utils.data = fake_utils_data
        fake_torch.utils = fake_utils

        class FakeUNet:
            def to(self, _dev):
                return self

            def train(self):
                pass

            def eval(self):
                pass

            def parameters(self):
                return [FakeArray([1.0])]

            def state_dict(self):
                return {"w": [1.0]}

            def __call__(self, imgs):
                b, _, h, w = imgs.numpy().shape
                return FakeArray(np.ones((b, 2, h, w), dtype=np.float32) * 2.0)

        fake_unet_mod = types.ModuleType("src.segmentation.od_oc_unet")
        fake_unet_mod.ODOCSegmentationUNet = FakeUNet
        fake_unet_mod.soft_dice_bce_loss = lambda logits, masks: FakeArray([0.1])

        class FakeIQANet:
            def __init__(self, architecture="resnet34", pretrained=True):
                self.architecture = architecture

            def to(self, _dev):
                return self

            def train(self):
                pass

            def eval(self):
                pass

            def parameters(self):
                return [FakeArray([1.0])]

            def state_dict(self):
                return {"w": [1.0]}

            def __call__(self, imgs):
                b = imgs.numpy().shape[0]
                return FakeArray(np.tile(np.array([2.0, 0.1, 0.1], dtype=np.float32), (b, 1)))

        fake_iqa_mod = types.ModuleType("src.models.iqa_model")
        fake_iqa_mod.IQA_CLASSES = ("Good", "Usable", "Reject")
        fake_iqa_mod.OcuLensIQANet = FakeIQANet

        return {
            "torch": fake_torch,
            "torch.nn": fake_nn,
            "torch.utils": fake_utils,
            "torch.utils.data": fake_utils_data,
            "src.segmentation.od_oc_unet": fake_unet_mod,
            "src.models.iqa_model": fake_iqa_mod,
        }

    def test_train_segmentation_executes_past_registry_and_seeding_without_unbound_local(self) -> None:
        from unittest import mock
        from src.segmentation.train_segmentation import train_segmentation

        seed_log: list = []
        saved_ckpts: list = []
        fake_mods = self._build_fake_torch_modules(seed_log, saved_ckpts)

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            img_p = tp / "f.png"
            od_p = tp / "od.png"
            oc_p = tp / "oc.png"
            Image.fromarray(make_synthetic_fundus(64, seed=11)).save(img_p)
            Image.fromarray(np.full((64, 64), 255, dtype=np.uint8)).save(od_p)
            Image.fromarray(np.full((64, 64), 255, dtype=np.uint8)).save(oc_p)

            manifest = tp / "seg_manifest.csv"
            with manifest.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=["image_path", "od_mask_path", "oc_mask_path", "split"])
                w.writeheader()
                w.writerow({"image_path": str(img_p), "od_mask_path": str(od_p), "oc_mask_path": str(oc_p), "split": "train"})
                w.writerow({"image_path": str(img_p), "od_mask_path": str(od_p), "oc_mask_path": str(oc_p), "split": "val"})

            out_ckpt = tp / "ckpts" / "seg_best.pt"
            with mock.patch.dict("sys.modules", fake_mods):
                res = train_segmentation(
                    manifest_csv=manifest,
                    out_ckpt=out_ckpt,
                    dataset_id="chaksu",
                    registry_path=PROJECT_ROOT_V335 / "configs" / "datasets.yaml",
                    cloud_environment=True,
                    image_size=64,
                    epochs=1,
                    batch_size=1,
                    lr=1e-3,
                    seed=123,
                )
            self.assertIn(123, seed_log)
            self.assertTrue(out_ckpt.exists())
            self.assertGreaterEqual(len(saved_ckpts), 2)
            self.assertEqual(res["checkpoint"], str(out_ckpt))
            self.assertIn("mean_dice", res["best_val_metrics"])

    def test_train_iqa_model_executes_past_registry_and_seeding_without_unbound_local(self) -> None:
        from unittest import mock
        from src.training.train_iqa import train_iqa_model

        seed_log: list = []
        saved_ckpts: list = []
        fake_mods = self._build_fake_torch_modules(seed_log, saved_ckpts)

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            img_p = tp / "q.png"
            Image.fromarray(make_synthetic_fundus(64, seed=12)).save(img_p)

            manifest = tp / "iqa_manifest.csv"
            with manifest.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=["image_path", "iqa_label", "split"])
                w.writeheader()
                w.writerow({"image_path": str(img_p), "iqa_label": 0, "split": "train"})
                w.writerow({"image_path": str(img_p), "iqa_label": 0, "split": "val"})

            out_ckpt = tp / "ckpts" / "iqa_best.pt"
            with mock.patch.dict("os.environ", {}, clear=True):
                with mock.patch.dict("sys.modules", fake_mods):
                    res = train_iqa_model(
                        manifest_path=manifest,
                        out_ckpt=out_ckpt,
                        dataset_id="eyeq",
                        registry_path=PROJECT_ROOT_V335 / "configs" / "datasets.yaml",
                        cloud_environment=False,
                        architecture="resnet34",
                        image_size=64,
                        epochs=1,
                        batch_size=1,
                        lr=1e-3,
                        seed=321,
                    )
            self.assertIn(321, seed_log)
            self.assertTrue(out_ckpt.exists())
            self.assertEqual(len(saved_ckpts), 1)
            self.assertEqual(res["checkpoint"], str(out_ckpt))
            self.assertGreaterEqual(res["best_val_accuracy"], 0.0)

    def test_licensing_gate_runs_before_torch_import_in_seg_and_iqa(self) -> None:
        from unittest import mock
        from src.data.registry import RegistryValidationError
        from src.segmentation.train_segmentation import train_segmentation
        from src.training.train_iqa import train_iqa_model

        # Locked datasets MUST raise RegistryValidationError before touching torch or manifest files
        with self.assertRaises(RegistryValidationError):
            train_segmentation(
                manifest_csv=Path("nonexistent.csv"),
                out_ckpt=Path("unused.pt"),
                dataset_id="justraigs",
                registry_path=PROJECT_ROOT_V335 / "configs" / "datasets.yaml",
            )
        with mock.patch.dict("os.environ", {"KAGGLE_KERNEL_RUN_TYPE": "Interactive"}, clear=False):
            with self.assertRaises(RegistryValidationError):
                train_iqa_model(
                    manifest_path=Path("nonexistent.csv"),
                    out_ckpt=Path("unused.pt"),
                    dataset_id="eyeq",
                    registry_path=PROJECT_ROOT_V335 / "configs" / "datasets.yaml",
                    cloud_environment=False,
                )

    def test_classification_config_registry_cloud_and_papila_chaksu_gates_intact(self) -> None:
        from unittest import mock
        from src.data.registry import RegistryValidationError, load_dataset_registry, validate_experiment_config
        from src.training.recovery import build_experiment_signature

        cfg = yaml.safe_load((PROJECT_ROOT_V335 / "configs" / "train_baseline.yaml").read_text(encoding="utf-8"))
        reg = load_dataset_registry(PROJECT_ROOT_V335 / "configs" / "datasets.yaml")

        # Baseline classification config uses locked JustRAIGS -> must be blocked
        with self.assertRaises(RegistryValidationError):
            validate_experiment_config(cfg, reg, enforce_license_gates=True, cloud_environment=False)

        # Chaksu remains segmentation-enabled and cloud-permitted (PAPILA cloud gate blocked pending clarification)
        for seg_ds in ("chaksu",):
            with mock.patch.dict("os.environ", {"KAGGLE_KERNEL_RUN_TYPE": "Interactive"}, clear=False):
                validate_experiment_config(
                    {"experiment_id": f"seg_{seg_ds}", "task": "segmentation", "training_datasets": [seg_ds]},
                    reg,
                    enforce_license_gates=True,
                    cloud_environment=True,
                )

        # Checkpoint signature builds cleanly from classification config
        sig = build_experiment_signature(cfg)
        self.assertIn("architecture", sig)
        self.assertIn("seed", sig)

    def test_gpu_smoke_reports_dynamic_package_inventory_and_never_falls_back_to_cpu(self) -> None:
        import importlib.util

        smoke_path = PROJECT_ROOT_V335 / "platforms" / "kaggle" / "run_gpu_smoke.py"
        spec = importlib.util.spec_from_file_location("run_gpu_smoke_v336", smoke_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        with tempfile.TemporaryDirectory() as tmp:
            out_j = Path(tmp) / "smoke.json"
            res = mod.run_cuda_gpu_smoke(output_json=out_j)
            self.assertIn("installed_packages", res)
            self.assertIn("missing_packages", res)
            if not res.get("cuda_available", False):
                self.assertEqual(res["status"], "NOT_EXECUTED")
                self.assertFalse(res["cuda_tested"])
        src_txt = smoke_path.read_text(encoding="utf-8")
        for marker in ("gpu_model", "cuda_version", "gpu_vram_gb", "forward_pass_ok", "backward_pass_ok", "optimizer_params_changed", "checkpoint_saved", "checkpoint_reloaded_ok"):
            self.assertIn(marker, src_txt)


class TestOcuLensV337SegmentationReadiness(unittest.TestCase):
    """v3.3.7 tests: task-aware GPU smoke (mocked CUDA & CPU-only), strict segmentation manifest checks, resumable checkpoints & session limit, config mismatch rejection, Kaggle launcher forwarding, PAPILA cloud gate, and Chákṣu official-split manifest preparation."""

    def _make_seg_fixture(self, tp: Path, include_train: bool = True, include_val: bool = True, mask_size=(64, 64), drop_mask: bool = False):
        (tp / "imgs").mkdir(parents=True, exist_ok=True)
        (tp / "masks").mkdir(parents=True, exist_ok=True)
        Image.fromarray(make_synthetic_fundus(64, seed=21)).save(tp / "imgs" / "s1.png")
        Image.fromarray(make_synthetic_fundus(64, seed=22)).save(tp / "imgs" / "s2.png")
        Image.fromarray(np.full(mask_size, 255, dtype=np.uint8)).save(tp / "masks" / "s1_od.png")
        Image.fromarray(np.full(mask_size, 128, dtype=np.uint8)).save(tp / "masks" / "s1_oc.png")
        if not drop_mask:
            Image.fromarray(np.full(mask_size, 255, dtype=np.uint8)).save(tp / "masks" / "s2_od.png")
            Image.fromarray(np.full(mask_size, 128, dtype=np.uint8)).save(tp / "masks" / "s2_oc.png")
        manifest = tp / "seg.csv"
        rows = []
        if include_train:
            rows.append({"image_path": "imgs/s1.png", "od_mask_path": "masks/s1_od.png", "oc_mask_path": "masks/s1_oc.png", "split": "train"})
        if include_val:
            rows.append({"image_path": "imgs/s2.png", "od_mask_path": "masks/s2_od.png", "oc_mask_path": "masks/s2_oc.png", "split": "val"})
        pd.DataFrame(rows).to_csv(manifest, index=False)
        return manifest

    def _build_stateful_fake_torch(self):
        """Stateful fake torch supporting parameter updates, save/load, optimizer state, and CUDA mock."""
        import pickle, types

        class FakeTensor:
            def __init__(self, arr, grad=None):
                self._arr = np.asarray(arr, dtype=np.float32)
                self.grad = grad

            @property
            def shape(self):
                return self._arr.shape

            def to(self, _dev):
                return self

            def float(self):
                return FakeTensor(self._arr.astype(np.float32))

            def detach(self):
                return self

            def clone(self):
                return FakeTensor(self._arr.copy())

            def cpu(self):
                return self

            def numpy(self):
                return self._arr

            def abs(self):
                return FakeTensor(np.abs(self._arr))

            def max(self):
                return FakeTensor(np.array([float(np.max(self._arr))], dtype=np.float32))

            def item(self):
                return float(np.sum(self._arr))

            def __gt__(self, val):
                return FakeTensor((self._arr > val).astype(np.float32))

            def __sub__(self, other):
                o = other._arr if isinstance(other, FakeTensor) else np.asarray(other)
                return FakeTensor(self._arr - o)

            def __truediv__(self, denom):
                return FakeTensor(self._arr / float(denom))

            def backward(self):
                self.grad = FakeTensor(np.ones_like(self._arr))

        class FakeNoGrad:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        class FakeAdamW:
            def __init__(self, params, lr=1e-3, weight_decay=0.0):
                self._params = list(params)
                self.lr = lr
                self.step_count = 0

            def zero_grad(self, set_to_none=True):
                for p in self._params:
                    p.grad = None

            def step(self):
                self.step_count += 1
                for p in self._params:
                    p._arr = p._arr + np.float32(self.lr)
                    p.grad = FakeTensor(np.ones_like(p._arr))

            def state_dict(self):
                return {"step_count": self.step_count, "lr": self.lr}

            def load_state_dict(self, sd):
                self.step_count = int(sd["step_count"])
                self.lr = float(sd["lr"])

        class FakeUNet:
            def __init__(self):
                self.weight = FakeTensor(np.array([1.0, 2.0], dtype=np.float32))

            def to(self, _dev):
                return self

            def train(self):
                pass

            def eval(self):
                pass

            def parameters(self):
                return iter([self.weight])

            def state_dict(self):
                return {"weight": self.weight._arr.copy()}

            def load_state_dict(self, sd):
                self.weight = FakeTensor(np.array(sd["weight"], dtype=np.float32))

            def __call__(self, imgs):
                b, _, h, w = imgs.numpy().shape
                scale = float(self.weight._arr[0])
                out = np.full((b, 2, h, w), scale, dtype=np.float32)
                return FakeTensor(out)

        def fake_loss(logits, masks):
            loss_t = FakeTensor(np.array([0.25], dtype=np.float32))
            def _bwd():
                pass
            loss_t.backward = _bwd
            return loss_t

        fake_torch = types.ModuleType("torch")
        fake_torch.__version__ = "2.4.0+cu121-mock"
        fake_torch.version = types.SimpleNamespace(cuda="12.1")
        fake_torch.device = lambda s: str(s)
        fake_torch.manual_seed = lambda s: None
        fake_torch.get_rng_state = lambda: FakeTensor(np.array([1.0], dtype=np.float32))
        fake_torch.set_rng_state = lambda _s: None
        fake_torch.randn = lambda *shape, device=None: FakeTensor(np.ones(shape, dtype=np.float32) * 0.5)
        fake_torch.rand = lambda *shape, device=None: FakeTensor(np.full(shape, 0.7, dtype=np.float32))
        fake_torch.allclose = lambda a, b: bool(np.allclose(a.numpy(), b.numpy()))
        fake_torch.sigmoid = lambda x: FakeTensor(1.0 / (1.0 + np.exp(-x.numpy())))
        fake_torch.no_grad = lambda: FakeNoGrad()
        fake_torch.optim = types.SimpleNamespace(AdamW=FakeAdamW)
        fake_torch.cuda = types.SimpleNamespace(
            is_available=lambda: True,
            manual_seed_all=lambda s: None,
            get_device_properties=lambda idx: types.SimpleNamespace(name="Mock-Tesla-T4", total_memory=16 * (1024 ** 3)),
            get_rng_state_all=lambda: [FakeTensor(np.array([1.0], dtype=np.float32))],
            set_rng_state_all=lambda _s: None,
        )
        _ckpt_store = {}
        def _fake_save(obj, path):
            import copy as _cp
            if hasattr(path, "write"):
                path.write(b"FAKE_TORCH_CKPT")
                p = Path(path.name)
                # Track both temp file and eventual atomic target name
                target_name = p.name.lstrip(".").split(".tmp.")[0]
                _ckpt_store[str((p.parent / target_name).resolve())] = _cp.deepcopy(obj)
            else:
                p = Path(path)
                p.write_bytes(b"FAKE_TORCH_CKPT")
            _ckpt_store[str(p.resolve())] = _cp.deepcopy(obj)
        def _fake_load(path, map_location=None):
            import copy as _cp
            return _cp.deepcopy(_ckpt_store[str(Path(path).resolve())])
        fake_torch.save = _fake_save
        fake_torch.load = _fake_load

        fake_nn = types.ModuleType("torch.nn")
        fake_torch.nn = fake_nn

        class FakeDataLoader:
            def __init__(self, ds, batch_size=2, shuffle=False, drop_last=False):
                self.ds = ds

            def __iter__(self):
                imgs, masks = [], []
                for i in range(len(self.ds)):
                    item = self.ds[i]
                    imgs.append(np.asarray(item["image"], dtype=np.float32))
                    masks.append(np.asarray(item["mask"], dtype=np.float32))
                yield {"image": FakeTensor(np.stack(imgs)), "mask": FakeTensor(np.stack(masks))}

        fake_utils = types.ModuleType("torch.utils")
        fake_utils_data = types.ModuleType("torch.utils.data")
        fake_utils_data.DataLoader = FakeDataLoader
        fake_utils.data = fake_utils_data
        fake_torch.utils = fake_utils

        fake_unet_mod = types.ModuleType("src.segmentation.od_oc_unet")
        fake_unet_mod.ODOCSegmentationUNet = FakeUNet
        fake_unet_mod.soft_dice_bce_loss = lambda logits, masks: (
            setattr(FakeUNet, "_last_loss", True),
            FakeTensor(np.array([0.2], dtype=np.float32)),
        )[1]

        # Ensure loss.backward() populates model param grad on FakeUNet
        orig_unet_call = FakeUNet.__call__
        def _tracked_call(self, imgs):
            self.weight.grad = FakeTensor(np.ones_like(self.weight._arr))
            return orig_unet_call(self, imgs)
        FakeUNet.__call__ = _tracked_call

        return {
            "torch": fake_torch,
            "torch.nn": fake_nn,
            "torch.utils": fake_utils,
            "torch.utils.data": fake_utils_data,
            "src.segmentation.od_oc_unet": fake_unet_mod,
        }

    def test_segmentation_cuda_smoke_with_mocked_cuda_no_timm_and_cpu_only_behavior(self) -> None:
        import importlib.util
        from unittest import mock

        smoke_path = PROJECT_ROOT_V335 / "platforms" / "kaggle" / "run_gpu_smoke.py"
        spec = importlib.util.spec_from_file_location("run_gpu_smoke_v337", smoke_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # 1. Mocked CUDA segmentation smoke WITHOUT timm installed -> MUST pass
        fake_mods = self._build_stateful_fake_torch()
        with tempfile.TemporaryDirectory() as tmp:
            out_j = Path(tmp) / "seg_smoke.json"
            with mock.patch.dict("sys.modules", fake_mods):
                with mock.patch.object(mod, "_probe_ml_packages", return_value={"installed": {"torch": "2.4.0+cu121-mock"}, "missing": ["torchvision", "timm"]}):
                    res = mod.run_cuda_gpu_smoke(output_json=out_j, task="segmentation")
            self.assertEqual(res["status"], "PASSED_CUDA")
            self.assertEqual(res["task"], "segmentation")
            self.assertFalse(res["timm_required"])
            self.assertTrue(res["cuda_tested"])
            self.assertTrue(res["forward_pass_ok"])
            self.assertTrue(res["backward_pass_ok"])
            self.assertTrue(res["optimizer_params_changed"])
            self.assertTrue(res["checkpoint_saved"])
            self.assertTrue(res["checkpoint_reloaded_ok"])
            self.assertEqual(res["gpu_model"], "Mock-Tesla-T4")

            # 2. CPU-only (cuda.is_available() == False) -> MUST report NOT_EXECUTED, never fall back to CPU
            fake_mods["torch"].cuda.is_available = lambda: False
            with mock.patch.dict("sys.modules", fake_mods):
                with mock.patch.object(mod, "_probe_ml_packages", return_value={"installed": {"torch": "2.4.0"}, "missing": ["timm"]}):
                    res_cpu = mod.run_cuda_gpu_smoke(output_json=Path(tmp) / "cpu_smoke.json", task="segmentation")
            self.assertEqual(res_cpu["status"], "NOT_EXECUTED")
            self.assertFalse(res_cpu["cuda_tested"])

    def test_strict_segmentation_manifest_validation_failure_cases(self) -> None:
        from src.segmentation.dataset import validate_segmentation_manifest

        # Missing required column
        with self.assertRaises(ValueError):
            validate_segmentation_manifest(pd.DataFrame([{"image_path": "a.png", "od_mask_path": "b.png", "oc_mask_path": "c.png"}]))

        # Empty train partition
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            m = self._make_seg_fixture(tp, include_train=False, include_val=True)
            with self.assertRaises(ValueError):
                validate_segmentation_manifest(pd.read_csv(m), base_dir=tp)

        # Empty val partition
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            m = self._make_seg_fixture(tp, include_train=True, include_val=False)
            with self.assertRaises(ValueError):
                validate_segmentation_manifest(pd.read_csv(m), base_dir=tp)

        # Missing mask file
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            m = self._make_seg_fixture(tp, drop_mask=True)
            with self.assertRaises(FileNotFoundError):
                validate_segmentation_manifest(pd.read_csv(m), base_dir=tp)

        # Image/mask dimension mismatch (64x64 image vs 32x32 mask)
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            m = self._make_seg_fixture(tp, mask_size=(32, 32))
            with self.assertRaises(ValueError):
                validate_segmentation_manifest(pd.read_csv(m), base_dir=tp)

    def test_segmentation_checkpoint_resume_session_limit_and_config_mismatch_rejection(self) -> None:
        from unittest import mock
        from src.segmentation.train_segmentation import train_segmentation

        fake_mods = self._build_stateful_fake_torch()
        fake_mods["torch"].cuda.is_available = lambda: False

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            manifest = self._make_seg_fixture(tp)
            best_ckpt = tp / "ckpts" / "best.pt"
            latest_ckpt = tp / "ckpts" / "latest.pt"

            # 1. Run with tiny max_session_minutes so epoch 1 completes and pauses safely (INTERRUPTED_SAVED, completed=False)
            with mock.patch.dict("sys.modules", fake_mods):
                with mock.patch("src.segmentation.train_segmentation.should_stop_for_session_limit", return_value=True):
                    res1 = train_segmentation(
                        manifest_csv=manifest,
                        out_ckpt=best_ckpt,
                        latest_ckpt=latest_ckpt,
                        base_dir=tp,
                        dataset_id="chaksu",
                        registry_path=PROJECT_ROOT_V335 / "configs" / "datasets.yaml",
                        cloud_environment=True,
                        max_session_minutes=0.001,
                        image_size=64,
                        epochs=2,
                        batch_size=1,
                        lr=1e-3,
                        seed=42,
                    )
            self.assertEqual(res1["status"], "INTERRUPTED_SAVED")
            self.assertFalse(res1["completed"])
            self.assertEqual(res1["last_completed_epoch"], 1)
            self.assertTrue(latest_ckpt.exists())
            self.assertTrue(best_ckpt.exists())

            # 2. Resume with mismatched image_size -> MUST reject incompatible configuration
            with mock.patch.dict("sys.modules", fake_mods):
                with self.assertRaises(ValueError):
                    train_segmentation(
                        manifest_csv=manifest,
                        out_ckpt=best_ckpt,
                        latest_ckpt=latest_ckpt,
                        base_dir=tp,
                        dataset_id="chaksu",
                        registry_path=PROJECT_ROOT_V335 / "configs" / "datasets.yaml",
                        cloud_environment=True,
                        resume_from=latest_ckpt,
                        image_size=128,
                        epochs=2,
                        batch_size=1,
                    )

            # 3. Resume with matching configuration -> finishes epoch 2 and marks COMPLETED
            with mock.patch.dict("sys.modules", fake_mods):
                res2 = train_segmentation(
                    manifest_csv=manifest,
                    out_ckpt=best_ckpt,
                    latest_ckpt=latest_ckpt,
                    base_dir=tp,
                    dataset_id="chaksu",
                    registry_path=PROJECT_ROOT_V335 / "configs" / "datasets.yaml",
                    cloud_environment=True,
                    resume_from=latest_ckpt,
                    image_size=64,
                    epochs=2,
                    batch_size=1,
                    lr=1e-3,
                    seed=42,
                )
            self.assertEqual(res2["status"], "COMPLETED")
            self.assertTrue(res2["completed"])
            self.assertEqual(res2["resumed_from_epoch"], 1)
            self.assertEqual(res2["last_completed_epoch"], 2)
            self.assertEqual(len(res2["history"]), 2)

    def test_papila_cloud_gate_blocked_and_chaksu_metadata_preserved(self) -> None:
        from unittest import mock
        from src.data.registry import RegistryValidationError, load_dataset_registry, validate_experiment_config

        reg = load_dataset_registry(PROJECT_ROOT_V335 / "configs" / "datasets.yaml")
        papila = reg["datasets"]["papila"]
        self.assertEqual(papila["license_status"], "CLARIFICATION_REQUIRED_LICENSE_CONFLICT")
        self.assertIsNone(papila["third_party_cloud_processing_permitted"])

        with mock.patch.dict("os.environ", {"KAGGLE_KERNEL_RUN_TYPE": "Interactive"}, clear=False):
            with self.assertRaises(RegistryValidationError):
                validate_experiment_config(
                    {"experiment_id": "papila_cloud", "task": "segmentation", "training_datasets": ["papila"]},
                    reg,
                    enforce_license_gates=True,
                    cloud_environment=False,
                )

        chaksu = reg["datasets"]["chaksu"]
        self.assertEqual(chaksu["license_status"], "CC_BY_4_0")
        self.assertEqual(chaksu["figshare_api_url"], "https://api.figshare.com/v2/articles/20123135")
        self.assertTrue(chaksu["attribution_required"])
        self.assertTrue(chaksu["citation_required"])
        self.assertFalse(chaksu["redistributable"])
        self.assertTrue(chaksu["third_party_cloud_processing_permitted"])

    def test_kaggle_launcher_segmentation_arg_forwarding_and_no_classification_fallback(self) -> None:
        import subprocess

        launcher = PROJECT_ROOT_V335 / "platforms" / "kaggle" / "run_training.sh"
        txt = launcher.read_text(encoding="utf-8")
        for flag in ("--resume-from", "--max-session-minutes", "--image-size", "--epochs", "--batch-size", "--lr", "--base-dir"):
            self.assertIn(flag, txt)
        self.assertIn("${WORKING_DIR}/checkpoints", txt)

        # Missing required segmentation args -> exits non-zero, never calls src/training/train.py
        with tempfile.TemporaryDirectory() as tmp:
            import os as _os
            env = dict(_os.environ, OCULENS_KAGGLE_WORKING_DIR=str(Path(tmp) / "wrk"))
            proc = subprocess.run(
                ["bash", str(launcher), "--task", "segmentation"],
                cwd=str(PROJECT_ROOT_V335),
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("[BLOCKED]", proc.stderr + proc.stdout)

    def test_chaksu_manifest_preparation_and_official_test_exclusion(self) -> None:
        from scripts.prepare_chaksu_manifest import prepare_chaksu_manifest

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            ds_root = tp / "chaksu"
            for split_dir, names in (("Train", ["img01", "img02", "img03", "img04", "img05"]), ("Test", ["test01", "test02"])):
                orig_dir = ds_root / split_dir / "1.0_Original_Fundus_Images" / "Remidio"
                od_dir = ds_root / split_dir / "5.0_OD_OC_Mean_Median_Majority_STAPLE" / "Remidio" / "Disc" / "STAPLE"
                oc_dir = ds_root / split_dir / "5.0_OD_OC_Mean_Median_Majority_STAPLE" / "Remidio" / "Cup" / "STAPLE"
                for d in (orig_dir, od_dir, oc_dir):
                    d.mkdir(parents=True, exist_ok=True)
                for idx, stem in enumerate(names):
                    Image.fromarray(make_synthetic_fundus(64, seed=idx + 1)).save(orig_dir / f"{stem}.png")
                    Image.fromarray(np.full((64, 64), 255, dtype=np.uint8)).save(od_dir / f"{stem}.png")
                    Image.fromarray(np.full((64, 64), 128, dtype=np.uint8)).save(oc_dir / f"{stem}.png")

            # 1. Without patient IDs -> explicitly reports patient_disjoint_guaranteed=False & excludes official Test from train/val
            out_csv = tp / "out" / "chaksu_manifest.csv"
            summary = prepare_chaksu_manifest(ds_root, out_csv, val_fraction=0.2, seed=42)
            self.assertFalse(summary["patient_disjoint_guaranteed"])
            self.assertTrue(summary["official_test_excluded_from_train_val"])
            self.assertEqual(summary["split_counts"]["test"], 2)
            self.assertEqual(summary["split_counts"]["train"] + summary["split_counts"]["val"], 5)

            df_tv = pd.read_csv(out_csv)
            df_test = pd.read_csv(summary["official_test_manifest_csv"])
            self.assertFalse((df_tv["split"] == "test").any())
            self.assertEqual(set(df_test["sample_id"]), {"remidio::test01", "remidio::test02"})
            self.assertEqual(len(set(df_tv["sample_id"]) & set(df_test["sample_id"])), 0)

            # 2. With patient IDs metadata CSV -> patient_disjoint_guaranteed=True with zero patient overlap
            meta_csv = tp / "meta.csv"
            pd.DataFrame([
                {"sample_id": "remidio::img01", "patient_id": "P1"},
                {"sample_id": "remidio::img02", "patient_id": "P1"},
                {"sample_id": "remidio::img03", "patient_id": "P2"},
                {"sample_id": "remidio::img04", "patient_id": "P3"},
                {"sample_id": "remidio::img05", "patient_id": "P4"},
            ]).to_csv(meta_csv, index=False)
            out_csv2 = tp / "out" / "chaksu_grouped.csv"
            summary2 = prepare_chaksu_manifest(ds_root, out_csv2, metadata_csv=meta_csv, val_fraction=0.25, seed=42)
            self.assertTrue(summary2["patient_disjoint_guaranteed"])
            df2 = pd.read_csv(out_csv2)
            tr_p = set(df2[df2["split"] == "train"]["patient_id"])
            va_p = set(df2[df2["split"] == "val"]["patient_id"])
            self.assertEqual(len(tr_p & va_p), 0)


HAS_TORCH_ONLY = importlib.util.find_spec("torch") is not None


class TestOcuLensV338OfficialChaksuAndSafeResume(unittest.TestCase):
    """v3.3.8 tests: clean-shell CLI imports without PYTHONPATH, weights_only=True safe RNG serialization, official Chákṣu multi-camera ZIP streaming + STAPLE selection, and real CPU PyTorch checkpoint resume."""

    def test_clean_shell_cli_help_all_three_trainers_and_kaggle_launcher_without_pythonpath(self) -> None:
        import os as _os
        import subprocess
        import sys

        clean_env = {k: v for k, v in _os.environ.items() if k != "PYTHONPATH"}
        for script_rel in (
            "src/segmentation/train_segmentation.py",
            "src/training/train.py",
            "src/training/train_iqa.py",
        ):
            proc = subprocess.run(
                [sys.executable, str(PROJECT_ROOT_V335 / script_rel), "--help"],
                cwd="/tmp",
                env=clean_env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, msg=f"{script_rel} --help failed: {proc.stderr}")
            self.assertIn("usage:", proc.stdout.lower())

        # Kaggle launcher uses PYTHONPATH + python3 -m and reaches segmentation trainer cleanly
        launcher_txt = (PROJECT_ROOT_V335 / "platforms" / "kaggle" / "run_training.sh").read_text(encoding="utf-8")
        self.assertIn("export PYTHONPATH=", launcher_txt)
        self.assertIn("python3 -m src.segmentation.train_segmentation", launcher_txt)
        self.assertIn("python3 -m src.training.train", launcher_txt)
        self.assertIn("python3 -m src.training.train_iqa", launcher_txt)

    def test_safe_numpy_and_python_rng_serialization_and_weights_only_guard(self) -> None:
        import random
        import types
        from unittest import mock
        from src.training.recovery import capture_rng_states, restore_rng_states, safe_torch_load

        np.random.seed(2026)
        random.seed(2026)
        states = capture_rng_states()
        # Must NOT contain raw numpy.ndarray objects (weights_only=True safe!)
        self.assertIsInstance(states["numpy_random"], dict)
        self.assertEqual(states["numpy_random"]["format"], "oculens_numpy_mt19937_v1")
        self.assertIsInstance(states["numpy_random"]["key"], list)
        self.assertIsInstance(states["python_random"], dict)
        self.assertEqual(states["python_random"]["format"], "oculens_python_rng_v1")

        # Verify exact deterministic RNG replay after restore
        expected_np = np.random.rand(5).tolist()
        expected_py = [random.random() for _ in range(5)]
        # Advance RNGs, then restore
        _ = np.random.rand(20)
        _ = [random.random() for _ in range(20)]
        restore_rng_states(states)
        self.assertEqual(np.random.rand(5).tolist(), expected_np)
        self.assertEqual([random.random() for _ in range(5)], expected_py)

        # Verify safe_torch_load passes weights_only=True and refuses silent fallback on unpickling error
        calls = []
        def _mock_load(path, map_location=None, weights_only=None):
            calls.append(weights_only)
            if weights_only is True:
                raise RuntimeError("Weights only load failed: Unsupported global numpy.core.multiarray._reconstruct")
            return {"legacy": True}

        fake_t = types.ModuleType("torch")
        fake_t.load = _mock_load
        with mock.patch.dict("sys.modules", {"torch": fake_t}):
            with self.assertRaises(RuntimeError) as ctx:
                safe_torch_load("legacy.pt", map_location="cpu", allow_unsafe_legacy=False)
            self.assertIn("refuses to silently fall back", str(ctx.exception))
            self.assertEqual(calls, [True])

    def test_official_chaksu_zip_streaming_multicamera_staple_and_collision_safety(self) -> None:
        import pickle
        from scripts.prepare_chaksu_manifest import prepare_chaksu_manifest
        from src.segmentation.dataset import ODOCSegmentationDataset

        def _png_bytes(arr: np.ndarray) -> bytes:
            buf = io.BytesIO()
            Image.fromarray(arr).save(buf, format="PNG")
            return buf.getvalue()

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            ds_root = tp / "chaksu_figshare"
            ds_root.mkdir()

            def _write_official_zip(zip_path: Path, top: str, camera_stems: dict):
                with zipfile.ZipFile(zip_path, "w") as zf:
                    for cam, stems in camera_stems.items():
                        for idx, stem in enumerate(stems):
                            img_b = _png_bytes(make_synthetic_fundus(64, seed=idx + len(cam)))
                            od_staple_b = _png_bytes(np.full((64, 64), 255, dtype=np.uint8))
                            oc_staple_b = _png_bytes(np.full((64, 64), 255, dtype=np.uint8))
                            decoy_b = _png_bytes(np.zeros((64, 64), dtype=np.uint8))

                            # 1.0 Original fundus images
                            zf.writestr(f"{top}/1.0_Original_Fundus_Images/{cam}/{stem}.png", img_b)
                            # 2.0 & 3.0 Individual expert annotations (MUST be ignored — note 'oc' inside 'Doctors'!)
                            zf.writestr(f"{top}/2.0_Doctors_Annotations/{cam}/Expert1/{stem}.png", decoy_b)
                            zf.writestr(f"{top}/3.0_Doctors_Annotations_Binary_OD_OC/{cam}/Expert1/Disc/{stem}.png", decoy_b)
                            zf.writestr(f"{top}/3.0_Doctors_Annotations_Binary_OD_OC/{cam}/Expert1/Cup/{stem}.png", decoy_b)
                            # 4.0 Combined fusion image (MUST be ignored)
                            zf.writestr(f"{top}/4.0_OD_OC_Fusion_Images/{cam}/{stem}.png", decoy_b)
                            # 5.0 Non-STAPLE decoys (Mean/Median/Majority/Overlay -> MUST be ignored)
                            for non_staple in ("Mean", "Median", "Majority", "Overlay"):
                                zf.writestr(f"{top}/5.0_OD_OC_Mean_Median_Majority_STAPLE/{cam}/Disc/{non_staple}/{stem}.png", decoy_b)
                                zf.writestr(f"{top}/5.0_OD_OC_Mean_Median_Majority_STAPLE/{cam}/Cup/{non_staple}/{stem}.png", decoy_b)
                            # 5.0 STAPLE ground truth (MUST be selected!)
                            zf.writestr(f"{top}/5.0_OD_OC_Mean_Median_Majority_STAPLE/{cam}/Disc/STAPLE/{stem}.png", od_staple_b)
                            zf.writestr(f"{top}/5.0_OD_OC_Mean_Median_Majority_STAPLE/{cam}/Cup/STAPLE/{stem}.png", oc_staple_b)
                            # 6.0 Glaucoma decision
                            zf.writestr(f"{top}/6.0_Glaucoma_Decision/{cam}/{stem}.csv", "decision\n0\n")

            # Deliberate duplicate stem 'img_001' across Bosch AND Remidio to test camera-scoped collision safety!
            _write_official_zip(
                ds_root / "Train.zip",
                "Train",
                {"Bosch": ["img_001", "img_002"], "Forus": ["forus_01"], "Remidio": ["img_001", "rem_02"]},
            )
            _write_official_zip(
                ds_root / "Test.zip",
                "Test",
                {"Bosch": ["test_001"], "Remidio": ["test_001"]},
            )

            out_csv = tp / "manifests" / "chaksu_train_val.csv"
            summary = prepare_chaksu_manifest(ds_root, out_csv, val_fraction=0.2, seed=42)
            self.assertEqual(summary["storage_mode"], "archive")
            self.assertTrue(summary["full_extraction_avoided"])
            self.assertEqual(summary["ground_truth_fusion"], "STAPLE")
            self.assertTrue(summary["official_test_excluded_from_train_val"])
            self.assertFalse(summary["patient_disjoint_guaranteed"])
            self.assertEqual(summary["split_counts"]["train"] + summary["split_counts"]["val"], 5)
            self.assertEqual(summary["split_counts"]["test"], 2)

            # Verify NO files were extracted into ds_root (only Train.zip and Test.zip exist!)
            self.assertEqual(sorted(p.name for p in ds_root.iterdir()), ["Test.zip", "Train.zip"])

            df_tv = pd.read_csv(out_csv)
            df_te = pd.read_csv(summary["official_test_manifest_csv"])
            # All masks must come from 5.0_... STAPLE and NEVER from Doctors/Mean/Median/Majority/Overlay/4.0
            for col in ("od_mask_member", "oc_mask_member"):
                for val in df_tv[col]:
                    self.assertIn("5.0_OD_OC_Mean_Median_Majority_STAPLE", val)
                    self.assertIn("/STAPLE/", val)
                    self.assertNotIn("Doctors", val)
                    self.assertNotIn("4.0_OD_OC_Fusion", val)
            # Duplicate stem across Bosch & Remidio preserved cleanly with distinct sample_ids
            self.assertIn("bosch::img_001", set(df_tv["sample_id"]))
            self.assertIn("remidio::img_001", set(df_tv["sample_id"]))
            # Official Test strictly excluded from train/val
            self.assertEqual(len(set(df_tv["sample_id"]) & set(df_te["sample_id"])), 0)

            # Stream directly from Train.zip via ODOCSegmentationDataset & verify pickle-safety for DataLoader workers
            ds = ODOCSegmentationDataset(df_tv, image_size=64, base_dir=ds_root)
            sample = ds[0]
            self.assertEqual(tuple(np.asarray(sample["image"]).shape), (3, 64, 64))
            self.assertEqual(tuple(np.asarray(sample["mask"]).shape), (2, 64, 64))
            # STAPLE masks were 255 (all 1.0), whereas decoys were 0 — proves STAPLE was decoded, not decoys!
            self.assertGreater(float(np.asarray(sample["mask"]).mean()), 0.99)
            # Simulate worker process pickling/unpickling (must not carry open ZipFile handles)
            ds_worker = pickle.loads(pickle.dumps(ds))
            sample_w = ds_worker[1]
            self.assertEqual(tuple(np.asarray(sample_w["mask"]).shape), (2, 64, 64))
            ds.close()
            ds_worker.close()

    def test_official_chaksu_rejects_unclassified_combined_staple_and_missing_masks(self) -> None:
        from scripts.prepare_chaksu_manifest import prepare_chaksu_manifest

        def _png_bytes(arr: np.ndarray) -> bytes:
            buf = io.BytesIO()
            Image.fromarray(arr).save(buf, format="PNG")
            return buf.getvalue()

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            ds_root = tp / "bad_chaksu"
            ds_root.mkdir()
            for name in ("Train.zip", "Test.zip"):
                with zipfile.ZipFile(ds_root / name, "w") as zf:
                    zf.writestr(f"{name[:-4]}/1.0_Original_Fundus_Images/Bosch/s1.png", _png_bytes(make_synthetic_fundus(64, seed=1)))
                    # Combined STAPLE image without separate OD/OC folders -> MUST refuse to guess encoding!
                    zf.writestr(f"{name[:-4]}/5.0_OD_OC_Mean_Median_Majority_STAPLE/Bosch/STAPLE/s1.png", _png_bytes(np.full((64, 64), 255, dtype=np.uint8)))
            with self.assertRaises(ValueError) as ctx:
                prepare_chaksu_manifest(ds_root, tp / "out.csv")
            self.assertIn("Refusing to guess", str(ctx.exception))

    @unittest.skipUnless(HAS_TORCH_ONLY, "Skipped: requires actual PyTorch (`torch`) for real CPU checkpoint-resume integration test.")
    def test_real_pytorch_cpu_segmentation_checkpoint_resume_integration(self) -> None:
        """Real CPU PyTorch integration test (no timm, no CUDA): U-Net epoch 1 -> safe weights_only=True load -> restore model/optimizer/RNG -> epoch 2 COMPLETED."""
        import torch
        from src.segmentation.train_segmentation import train_segmentation
        from src.training.recovery import safe_torch_load

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            (tp / "imgs").mkdir()
            (tp / "masks").mkdir()
            for idx in (1, 2):
                Image.fromarray(make_synthetic_fundus(64, seed=idx + 40)).save(tp / "imgs" / f"f{idx}.png")
                Image.fromarray(np.full((64, 64), 255, dtype=np.uint8)).save(tp / "masks" / f"od{idx}.png")
                Image.fromarray(np.full((64, 64), 255, dtype=np.uint8)).save(tp / "masks" / f"oc{idx}.png")
            manifest = tp / "seg.csv"
            pd.DataFrame([
                {"image_path": "imgs/f1.png", "od_mask_path": "masks/od1.png", "oc_mask_path": "masks/oc1.png", "split": "train"},
                {"image_path": "imgs/f2.png", "od_mask_path": "masks/od2.png", "oc_mask_path": "masks/oc2.png", "split": "val"},
            ]).to_csv(manifest, index=False)

            best_ckpt = tp / "ckpts" / "best.pt"
            latest_ckpt = tp / "ckpts" / "latest.pt"

            # Epoch 1 -> pause safely at session limit
            from unittest import mock
            with mock.patch("src.segmentation.train_segmentation.should_stop_for_session_limit", return_value=True):
                r1 = train_segmentation(
                    manifest_csv=manifest,
                    out_ckpt=best_ckpt,
                    latest_ckpt=latest_ckpt,
                    base_dir=tp,
                    dataset_id="chaksu",
                    registry_path=PROJECT_ROOT_V335 / "configs" / "datasets.yaml",
                    image_size=64,
                    epochs=2,
                    batch_size=1,
                    lr=1e-3,
                    seed=42,
                    max_session_minutes=0.001,
                )
            self.assertEqual(r1["status"], "INTERRUPTED_SAVED")
            self.assertEqual(r1["last_completed_epoch"], 1)

            # Verify modern weights_only=True load succeeds on saved checkpoint
            loaded = safe_torch_load(latest_ckpt, map_location="cpu")
            self.assertEqual(loaded["epoch"], 1)
            self.assertIn("state_dict", loaded)
            self.assertIn("optimizer_state_dict", loaded)

            # Resume for epoch 2 and verify COMPLETED
            r2 = train_segmentation(
                manifest_csv=manifest,
                out_ckpt=best_ckpt,
                latest_ckpt=latest_ckpt,
                base_dir=tp,
                dataset_id="chaksu",
                registry_path=PROJECT_ROOT_V335 / "configs" / "datasets.yaml",
                resume_from=latest_ckpt,
                image_size=64,
                epochs=2,
                batch_size=1,
                lr=1e-3,
                seed=42,
            )
            self.assertEqual(r2["status"], "COMPLETED")
            self.assertTrue(r2["completed"])
            self.assertEqual(r2["resumed_from_epoch"], 1)
            self.assertEqual(r2["last_completed_epoch"], 2)


class TestOcuLensV339HPCIntegration(unittest.TestCase):
    """v3.3.9 tests: HPC scheduler detection (Slurm/PBS/LSF/interactive), Slurm templates/wrapper, hardware & CUDA detection, OCULENS_* storage tiers & persistence guard, atomic checkpointing, termination-signal handling, HPC GPU smoke, and Chákṣu HPC config."""

    def test_hpc_scheduler_detection_slurm_pbs_lsf_and_interactive(self) -> None:
        from src.utils.hpc_env import detect_hpc_scheduler

        s_batch = detect_hpc_scheduler(env={"SLURM_JOB_ID": "99123", "SLURM_JOB_PARTITION": "gpu"}, which_fn=lambda c: f"/usr/bin/{c}" if c == "sbatch" else None)
        self.assertEqual(s_batch["scheduler"], "slurm")
        self.assertEqual(s_batch["mode"], "batch_job")

        s_inter = detect_hpc_scheduler(env={"SLURM_JOB_ID": "99124", "SLURM_JOB_NAME": "interactive"}, which_fn=lambda _: None)
        self.assertEqual(s_inter["scheduler"], "slurm")
        self.assertEqual(s_inter["mode"], "interactive_allocation")

        pbs = detect_hpc_scheduler(env={"PBS_JOBID": "456.pbs", "PBS_QUEUE": "gpuq"}, which_fn=lambda _: None)
        self.assertEqual(pbs["scheduler"], "pbs")
        self.assertEqual(pbs["mode"], "batch_job")

        lsf = detect_hpc_scheduler(env={"LSB_JOBID": "789", "LSB_QUEUE": "normal"}, which_fn=lambda _: None)
        self.assertEqual(lsf["scheduler"], "lsf")
        self.assertEqual(lsf["mode"], "batch_job")

        loc = detect_hpc_scheduler(env={"CUDA_VISIBLE_DEVICES": "0"}, which_fn=lambda _: None)
        self.assertEqual(loc["scheduler"], "interactive_or_local")
        self.assertEqual(loc["mode"], "interactive_allocation")

    def test_hpc_storage_tiers_ephemeral_checkpoint_rejection_and_insufficient_scratch(self) -> None:
        from src.utils.hpc_env import HPCStorageError, resolve_hpc_storage_paths, validate_hpc_storage

        with tempfile.TemporaryDirectory(dir=str(PROJECT_ROOT_V335.parent)) as tmp:
            tp = Path(tmp)
            proj = tp / "project"
            scratch = tp / "scratch"
            local_ssd = tp / "node_local"
            data_dir = tp / "chaksu_data"
            for d in (proj, scratch, local_ssd, data_dir):
                d.mkdir()
            (data_dir / "Train.zip").write_bytes(b"zip")

            # 1. Valid persistent checkpoint under scratch -> passes
            env_ok = {
                "HOME": str(tp / "home"),
                "OCULENS_PROJECT_ROOT": str(proj),
                "OCULENS_DATA_ROOT": str(data_dir),
                "OCULENS_SCRATCH_ROOT": str(scratch),
                "OCULENS_CHECKPOINT_DIR": str(scratch / "ckpts"),
                "OCULENS_LOG_DIR": str(scratch / "logs"),
                "OCULENS_REPORT_DIR": str(scratch / "reports"),
                "SLURM_TMPDIR": str(local_ssd),
            }
            resolved = resolve_hpc_storage_paths(env_ok)
            self.assertEqual(resolved["tiers"]["high_speed_scratch"], str(scratch.resolve()))
            res = validate_hpc_storage(
                env=env_ok,
                min_checkpoint_gb=0.01,
                min_scratch_gb=0.01,
                disk_stats_fn=lambda p: {"path": str(p), "exists": True, "free_gb": 50.0, "total_gb": 100.0},
            )
            self.assertEqual(res["status"], "OK")
            self.assertFalse(res["full_extraction_default"])
            self.assertIn("Train.zip", res["archives_found_in_data_root"])

            # 2. Checkpoint placed inside SLURM_TMPDIR -> MUST refuse!
            env_ephemeral = dict(env_ok, OCULENS_CHECKPOINT_DIR=str(local_ssd / "ckpts"))
            with self.assertRaises(HPCStorageError):
                validate_hpc_storage(env=env_ephemeral, disk_stats_fn=lambda p: {"path": str(p), "exists": True, "free_gb": 50.0, "total_gb": 100.0})

            # 3. Insufficient scratch storage -> MUST refuse!
            with self.assertRaises(HPCStorageError):
                validate_hpc_storage(
                    env=env_ok,
                    min_checkpoint_gb=1.0,
                    min_scratch_gb=20.0,
                    disk_stats_fn=lambda p: {"path": str(p), "exists": True, "free_gb": 5.0, "total_gb": 10.0},
                )

    def test_slurm_template_and_submit_wrapper_placeholders_and_dry_run(self) -> None:
        import subprocess

        tpl = (PROJECT_ROOT_V335 / "platforms" / "hpc" / "slurm_train_segmentation.sbatch").read_text(encoding="utf-8")
        for token in ("<YOUR_PARTITION>", "<YOUR_ACCOUNT>", "--gres=gpu:1", "--signal=USR1@300", "OCULENS_CHECKPOINT_DIR"):
            self.assertIn(token, tpl)

        wrapper = PROJECT_ROOT_V335 / "platforms" / "hpc" / "submit_slurm.sh"
        # Missing partition/account -> MUST block
        proc_bad = subprocess.run(["bash", str(wrapper), "--dry-run"], capture_output=True, text=True)
        self.assertNotEqual(proc_bad.returncode, 0)
        self.assertIn("[BLOCKED]", proc_bad.stderr + proc_bad.stdout)

        # Explicit partition & account with --dry-run -> succeeds and prints sbatch command
        proc_ok = subprocess.run(
            ["bash", str(wrapper), "--partition", "gpu_p", "--account", "acct_1", "--gpus", "1", "--cpus", "8", "--mem", "32G", "--time", "04:00:00", "--dry-run"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc_ok.returncode, 0, msg=proc_ok.stderr)
        self.assertIn("[DRY-RUN] sbatch --partition=gpu_p --account=acct_1", proc_ok.stdout)

    def test_hpc_hardware_detection_and_gpu_smoke_mocked_cuda_and_cpu_only(self) -> None:
        import importlib.util
        from unittest import mock
        from src.utils.hpc_env import detect_hpc_hardware

        hw = detect_hpc_hardware()
        self.assertIn("cpu_cores", hw)
        self.assertIn("recommended_single_gpu_starting_config", hw)
        self.assertEqual(hw["recommended_single_gpu_starting_config"]["gpus"], 0 if not hw["cuda_available"] else 1)

        smoke_p = PROJECT_ROOT_V335 / "platforms" / "hpc" / "gpu_smoke.py"
        spec = importlib.util.spec_from_file_location("hpc_gpu_smoke_v339", smoke_p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # 1. Mocked CUDA U-Net smoke -> PASSED_CUDA
        fake_mods = TestOcuLensV337SegmentationReadiness()._build_stateful_fake_torch()
        with tempfile.TemporaryDirectory() as tmp:
            out_j = Path(tmp) / "hpc_smoke.json"
            with mock.patch.dict("sys.modules", fake_mods):
                with mock.patch.object(mod, "_probe_packages", return_value={"installed": {"torch": "2.4.0+cu121-mock"}, "missing": ["torchvision", "timm"]}):
                    res = mod.run_hpc_unet_gpu_smoke(output_json=out_j)
            self.assertEqual(res["status"], "PASSED_CUDA")
            self.assertTrue(res["cuda_tested"])
            self.assertTrue(res["forward_pass_ok"])
            self.assertTrue(res["backward_pass_ok"])
            self.assertTrue(res["optimizer_params_changed"])
            self.assertTrue(res["checkpoint_saved"])
            self.assertTrue(res["checkpoint_reloaded_ok"])

            # 2. CPU-only -> NOT_EXECUTED (no silent CPU fallback)
            fake_mods["torch"].cuda.is_available = lambda: False
            with mock.patch.dict("sys.modules", fake_mods):
                with mock.patch.object(mod, "_probe_packages", return_value={"installed": {"torch": "2.4.0"}, "missing": ["timm"]}):
                    res_cpu = mod.run_hpc_unet_gpu_smoke(output_json=Path(tmp) / "hpc_cpu.json")
            self.assertEqual(res_cpu["status"], "NOT_EXECUTED")
            self.assertFalse(res_cpu["cuda_tested"])

    def test_hpc_termination_signal_handling_ledger_flush_and_precision_recall_metrics(self) -> None:
        from unittest import mock
        from src.segmentation.train_segmentation import TerminationSignalMonitor, train_segmentation

        fake_mods = TestOcuLensV337SegmentationReadiness()._build_stateful_fake_torch()
        fake_mods["torch"].cuda.is_available = lambda: False

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            manifest = TestOcuLensV337SegmentationReadiness()._make_seg_fixture(tp)
            best_ckpt = tp / "ckpts" / "best.pt"
            latest_ckpt = tp / "ckpts" / "latest.pt"
            ledger = tp / "logs" / "ledger.jsonl"

            # 1. Normal epoch 1 completes and logs OD/OC precision & recall + flushes ledger
            with mock.patch.dict("sys.modules", fake_mods):
                res_ok = train_segmentation(
                    manifest_csv=manifest,
                    out_ckpt=best_ckpt,
                    latest_ckpt=latest_ckpt,
                    ledger_path=ledger,
                    base_dir=tp,
                    dataset_id="chaksu",
                    registry_path=PROJECT_ROOT_V335 / "configs" / "datasets.yaml",
                    image_size=64,
                    epochs=1,
                    batch_size=1,
                    seed=42,
                )
            self.assertEqual(res_ok["status"], "COMPLETED")
            for k in ("od_dice", "od_iou", "od_precision", "od_recall", "oc_dice", "oc_iou", "oc_precision", "oc_recall"):
                self.assertIn(k, res_ok["best_val_metrics"])
            self.assertTrue(ledger.is_file())
            self.assertIn("epoch_completed", ledger.read_text(encoding="utf-8"))

            # 2. Pre-termination signal (SIGUSR1) triggered -> stops cleanly, saves checkpoint, flushes ledger, INTERRUPTED_SIGNAL
            mon = TerminationSignalMonitor()
            mon._handler(10, None)  # Simulate SIGUSR1 received
            with mock.patch.dict("sys.modules", fake_mods):
                res_sig = train_segmentation(
                    manifest_csv=manifest,
                    out_ckpt=best_ckpt,
                    latest_ckpt=latest_ckpt,
                    ledger_path=ledger,
                    base_dir=tp,
                    dataset_id="chaksu",
                    registry_path=PROJECT_ROOT_V335 / "configs" / "datasets.yaml",
                    image_size=64,
                    epochs=3,
                    batch_size=1,
                    seed=42,
                    signal_monitor=mon,
                )
            self.assertEqual(res_sig["status"], "INTERRUPTED_SIGNAL")
            self.assertFalse(res_sig["completed"])
            self.assertIn("interrupted_signal", ledger.read_text(encoding="utf-8"))

        # Verify dedicated Chákṣu segmentation config & environment.yml exist and are valid YAML
        seg_cfg = yaml.safe_load((PROJECT_ROOT_V335 / "configs" / "train_chaksu_segmentation.yaml").read_text(encoding="utf-8"))
        self.assertEqual(seg_cfg["dataset_id"], "chaksu")
        self.assertEqual(seg_cfg["ground_truth_fusion"], "STAPLE")
        self.assertTrue((PROJECT_ROOT_V335 / "platforms" / "hpc" / "environment.yml").is_file())

if __name__ == "__main__":
    unittest.main()


class TestOcuLensV31Corrections(unittest.TestCase):
    """v3.1 corrections: build_dataset_splits.py, partial IDs, Hamming audit, 4-task gates, BRSET 4-axis."""

    def test_end_to_end_pipeline_to_build_dataset_splits_and_tar_loader(self) -> None:
        from scripts.build_dataset_splits import build_splits_from_manifest

        with tempfile.TemporaryDirectory(prefix="oculens_v31_e2e_") as tmp:
            tmp_path = Path(tmp)
            zpath = tmp_path / "justraigs_part1.zip"
            label_csv = tmp_path / "JustRAIGS_Train_labels.csv"

            with zipfile.ZipFile(zpath, "w") as zf, label_csv.open("w", newline="", encoding="utf-8") as lf:
                w = csv.writer(lf)
                w.writerow(["Eye ID", "Patient ID", "Final Label"])
                for pat in range(12):
                    lbl = "RG" if pat < 4 else "NRG"
                    for eye in ("OD", "OS"):
                        stem = f"J{pat:02d}_{eye}"
                        buf = io.BytesIO()
                        Image.fromarray(make_synthetic_fundus(160, seed=pat * 13 + (1 if eye == "OD" else 2))).save(
                            buf, format="JPEG", quality=92
                        )
                        zf.writestr(f"{stem}.jpg", buf.getvalue())
                        w.writerow([stem, f"JPAT_{pat:02d}", lbl])

            # Confirm raw zip is NOT deleted without confirm_delete_raw=True
            res = run_full_corpus_pipeline(
                zip_archives=[zpath],
                output_dir=tmp_path / "processed",
                dataset_name="justraigs",
                label_csv=label_csv,
                patient_col="Patient ID",
                expected_records=24,
                target_size=128,
                delete_raw_after=True,
                confirm_delete_raw=False,
            )
            self.assertTrue(zpath.exists(), "Raw archive must NOT be deleted without explicit confirm_delete_raw=True")

            out_csv = tmp_path / "data" / "splits" / "justraigs_splits.csv"
            stats = build_splits_from_manifest(
                manifest_path=Path(res["manifest_jsonl"]),
                out_csv=out_csv,
                val_frac=0.20,
                cal_frac=0.20,
                max_hamming=4,
                seed=42,
            )
            self.assertTrue(out_csv.exists())
            self.assertTrue(stats["patient_disjoint_verified"])
            self.assertEqual(stats["records_lost"], 0)
            self.assertTrue(stats["cross_partition_duplicate_audit"]["clean"])

            # Load generated CSV directly into TAR-shard FundusScreeningDataset (zero manual editing)
            split_df = load_manifest_df(out_csv)
            ds = FundusScreeningDataset(split_df[split_df["split"] == "train"], preprocess_cfg=PreprocessConfig(image_size=128))
            self.assertTrue(ds.use_tar_shards)
            self.assertGreater(len(ds), 0)
            sample = ds[0]
            arr = sample["image"].numpy() if HAS_TORCH else sample["image"]
            self.assertEqual(arr.shape, (3, 128, 128))

    def test_partial_and_missing_patient_metadata_coverage(self) -> None:
        from src.data.splits import inspect_identifier_coverage

        # 50% partial patient_id coverage -> MUST NOT claim patient_disjoint_verified
        df_partial = pd.DataFrame(
            [
                {"image_id": "I1", "patient_id": "P1", "label": 1},
                {"image_id": "I2", "patient_id": "P1", "label": 1},
                {"image_id": "I3", "patient_id": "", "label": 0},
                {"image_id": "I4", "patient_id": None, "label": 0},
            ]
        )
        cov_p = inspect_identifier_coverage(df_partial)
        self.assertEqual(cov_p["patient_id_coverage_pct"], 50.0)
        self.assertFalse(cov_p["patient_disjoint_verified"])
        _, stmt_p = build_leakage_groups(df_partial, image_id_col="image_id", patient_id_col="patient_id")
        self.assertIn("PARTIAL PATIENT IDs", stmt_p)

        # 0% coverage
        df_none = pd.DataFrame([{"image_id": "I1", "label": 0}, {"image_id": "I2", "label": 1}])
        cov_n = inspect_identifier_coverage(df_none)
        self.assertEqual(cov_n["patient_id_coverage_pct"], 0.0)
        self.assertFalse(cov_n["patient_disjoint_verified"])

    def test_hamming_near_duplicate_clustering_and_cross_partition_audit(self) -> None:
        from src.data.validation import audit_cross_partition_duplicates

        df_leak = pd.DataFrame(
            [
                {"image_id": "A1", "dhash64": "0000000000000000", "split": "train", "source_archive": "z1.zip"},
                {"image_id": "A2", "dhash64": "0000000000000003", "split": "val", "source_archive": "z2.zip"},
                {"image_id": "B1", "dhash64": "ffffffffffffffff", "split": "train", "source_archive": "z1.zip"},
            ]
        )
        audit = audit_cross_partition_duplicates(df_leak, max_hamming=4)
        self.assertFalse(audit["clean"])
        self.assertEqual(audit["cross_partition_leak_count"], 1)

    def test_multitask_registry_access_gates(self) -> None:
        reg = load_dataset_registry(Path("configs/datasets.yaml"))
        # IQA gate blocks BRSET until enabled_for_iqa is unlocked after PhysioNet DUA
        with self.assertRaises(RegistryValidationError):
            validate_experiment_config(
                {"experiment_id": "iqa_test", "task": "iqa", "training_datasets": ["brset"]},
                reg,
                enforce_license_gates=True,
            )
        # External evaluation gate blocks REFUGE until registration access_verified is set
        with self.assertRaises(RegistryValidationError):
            validate_experiment_config(
                {
                    "experiment_id": "ext_test",
                    "task": "segmentation",
                    "training_datasets": ["papila"],
                    "external_evaluation_datasets": ["refuge"],
                },
                reg,
                enforce_license_gates=True,
            )

    def test_brset_4axis_and_eyeq_3class_iqa_separation(self) -> None:
        cfg = yaml.safe_load(Path("configs/exp_c_iqa.yaml").read_text(encoding="utf-8"))
        self.assertEqual(
            cfg["sub_experiments"]["brset_4axis"]["outputs"],
            ["focus", "illumination", "image_field", "artifacts"],
        )
        self.assertEqual(
            cfg["sub_experiments"]["eyeq_3class"]["classes"],
            ["Good", "Usable", "Reject"],
        )


@unittest.skipUnless(
    HAS_ML_STACK,
    f"Skipped: missing mandatory ML dependencies {MISSING_ML_DEPS}. Install requirements.txt in Google Colab.",
)
class TestPyTorchColabSmokeTests(unittest.TestCase):
    """Dependency-aware PyTorch + timm smoke test (ResNet-50, Grad-CAM, U-Net, BRSET/EyeQ IQA, checkpoint reload)."""

    def test_pytorch_screening_gradcam_unet_iqa_and_checkpoint_reload(self) -> None:
        from src.explainability.gradcam import GradCAM
        from src.models.backbones import build_model
        from src.models.iqa_model import BRSETMultiAxisIQANet, EyeQThreeClassIQANet
        from src.segmentation.od_oc_unet import ODOCSegmentationUNet, soft_dice_bce_loss

        x = torch.randn(2, 3, 64, 64)

        net = build_model("resnet50", pretrained=False, dropout=0.2)
        logits = net(x)
        self.assertEqual(logits.shape, (2,))

        # Checkpoint save & reload verification
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_p = Path(tmp) / "smoke_resnet50.pt"
            torch.save({"architecture": "resnet50", "state_dict": net.state_dict()}, ckpt_p)
            loaded = torch.load(ckpt_p, map_location="cpu")
            net2 = build_model("resnet50", pretrained=False, dropout=0.2)
            net2.load_state_dict(loaded["state_dict"])
            net.eval()
            net2.eval()
            with torch.no_grad():
                self.assertTrue(torch.allclose(net(x), net2(x)))

        cam = GradCAM(net, net.get_gradcam_target_layer())
        cam_map = cam.generate(x[:1])
        self.assertEqual(cam_map.shape, (64, 64))
        cam.remove_hooks()

        unet = ODOCSegmentationUNet(base_channels=8)
        seg_out = unet(x)
        self.assertEqual(seg_out.shape, (2, 2, 64, 64))
        loss = soft_dice_bce_loss(seg_out, torch.randint(0, 2, (2, 2, 64, 64)))
        self.assertGreater(float(loss.item()), 0.0)

        brset_iqa = BRSETMultiAxisIQANet(architecture="resnet34", pretrained=False)
        eyeq_iqa = EyeQThreeClassIQANet(architecture="resnet34", pretrained=False)
        self.assertEqual(brset_iqa(x).shape, (2, 4))
        self.assertEqual(eyeq_iqa(x).shape, (2, 3))


class TestOcuLensV32Readiness(unittest.TestCase):
    """v3.2 readiness tests: MIH exactness, mocked 7-file Zenodo preflight, schema config, split safety fields."""

    def test_mih_matches_bruteforce_exact_hamming(self) -> None:
        from src.data.validation import find_near_duplicate_clusters_with_stats, hamming_distance64

        rng = np.random.default_rng(77)
        vals = [int(x) for x in rng.integers(0, np.uint64(1 << 62), size=200, dtype=np.uint64)]
        # Plant exact & near duplicates at Hamming distances 0, 1, 2, 4, and non-match at 6
        vals.append(vals[0])
        vals.append(vals[1] ^ 0b1011)          # Hamming 3 (match <= 4)
        vals.append(vals[2] ^ 0b11011)         # Hamming 4 (match <= 4)
        vals.append(vals[3] ^ 0b111111)        # Hamming 6 (NOT match <= 4)
        hashes = {f"H{i:03d}": v for i, v in enumerate(vals)}

        clusters, stats = find_near_duplicate_clusters_with_stats(hashes, max_hamming=4)
        self.assertEqual(stats["method"], "multi_index_hashing_exact")
        # Verify planted pairs are clustered and distance-6 pair is NOT clustered
        cluster_sets = [set(c) for c in clusters]
        self.assertTrue(any({"H000", "H200"}.issubset(s) for s in cluster_sets))
        self.assertTrue(any({"H001", "H201"}.issubset(s) for s in cluster_sets))
        self.assertTrue(any({"H002", "H202"}.issubset(s) for s in cluster_sets))
        self.assertFalse(any({"H003", "H203"}.issubset(s) for s in cluster_sets))

    def test_mocked_zenodo_7file_preflight_and_storage_check(self) -> None:
        from scripts.preflight_justraigs import run_preflight

        mock_payload = {
            "id": 10035093,
            "metadata": {"access_right": "open", "license": {"id": "cc-by-nc-nd-4.0"}},
            "files": [
                {"key": f"JustRAIGS_{i}.zip", "size": 9 * (1024 ** 3), "checksum": f"md5:{i:032x}", "links": {"self": f"https://zenodo.org/mock/{i}.zip"}}
                for i in range(6)
            ]
            + [
                {"key": "JustRAIGS_Train_labels.csv", "size": 15_000_000, "checksum": "md5:" + "a" * 32, "links": {"self": "https://zenodo.org/mock/labels.csv"}}
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mock_json = tmp_path / "mock_zenodo.json"
            mock_json.write_text(json.dumps(mock_payload), encoding="utf-8")
            rep = run_preflight(
                config_path=Path("configs/datasets.yaml"),
                output_dir=tmp_path / "reports",
                mock_zenodo_json=mock_json,
                disk_path=tmp_path,
            )
            self.assertTrue((tmp_path / "reports" / "justraigs_preflight.json").exists())
            self.assertTrue((tmp_path / "reports" / "justraigs_preflight.md").exists())
            self.assertTrue(rep["zenodo_live_audit"]["data"]["has_expected_seven_file_layout"])
            self.assertFalse(rep["licensing_gate"]["acquisition_authorized"])

    def test_justraigs_schema_config_and_split_safety_fields(self) -> None:
        from scripts.build_dataset_splits import build_splits_from_manifest

        schema = yaml.safe_load(Path("configs/justraigs_schema.yaml").read_text(encoding="utf-8"))
        self.assertFalse(schema["verified_from_actual_csv"])
        self.assertIn("patient_col", schema["columns"])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            man = tmp_path / "m.jsonl"
            with man.open("w", encoding="utf-8") as fh:
                for i in range(20):
                    fh.write(
                        json.dumps(
                            {
                                "image_id": f"J::{i}",
                                "source_archive": "z1.zip",
                                "shard_path": "",
                                "shard_member": "",
                                "original_sha256": f"{i:064x}",
                                "dhash64": f"{i:016x}",
                                "label": 1 if i < 6 else 0,
                                "patient_id": "",
                                "eye_id": f"E{i}",
                                "fellow_eye_id": "",
                                "site_id": "",
                                "camera": "",
                                "processing_status": "ok",
                            }
                        )
                        + "\n"
                    )
            stats = build_splits_from_manifest(man, out_csv=tmp_path / "splits.csv")
            for req_field in (
                "patient_disjoint_verified",
                "site_disjoint_verified",
                "duplicate_leakage_checked",
                "metadata_coverage_pct",
                "evaluation_limitations",
            ):
                self.assertIn(req_field, stats)
            self.assertFalse(stats["patient_disjoint_verified"])
            self.assertTrue(any("EXPLORATORY_IMAGE_LEVEL_ONLY" in x for x in stats["evaluation_limitations"]))


class TestOcuLensV33ColabOrchestration(unittest.TestCase):
    """v3.3 tests: 5 hardware profiles, OOM recovery math, Colab persistent dirs, licensing lock & ledger."""

    def test_hardware_detector_all_five_profiles_and_oom_stepdown(self) -> None:
        from src.utils.hardware import classify_hardware_profile, oom_safe_batch_step_down

        self.assertEqual(classify_hardware_profile(True, 8.0, 4).profile_id, "A_LOW_RESOURCE_GPU")
        self.assertEqual(classify_hardware_profile(True, 15.0, 2).profile_id, "B_T4_CLASS_GPU")
        self.assertEqual(classify_hardware_profile(True, 24.0, 8).profile_id, "C_L4_CLASS_GPU")
        self.assertEqual(classify_hardware_profile(True, 40.0, 12).profile_id, "D_A100_CLASS_GPU")
        self.assertEqual(classify_hardware_profile(False, None, 2).profile_id, "E_CPU_ONLY")

        # OOM step-down preserves effective batch size (32*2 == 16*4 == 64)
        bs, acc = oom_safe_batch_step_down(32, 2)
        self.assertEqual((bs, acc), (16, 4))
        self.assertEqual(bs * acc, 64)
        with self.assertRaises(MemoryError):
            oom_safe_batch_step_down(1, 64)

    def test_colab_workspace_dirs_and_runtime_env_detector(self) -> None:
        from src.utils.hardware import detect_runtime_environment, setup_colab_workspace_dirs

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            env = detect_runtime_environment(local_path=tmp_path, drive_mount_path=tmp_path / "no_drive")
            self.assertIn("recommended_profile", env)
            self.assertFalse(env["google_drive"]["mounted"])

            dirs = setup_colab_workspace_dirs(
                local_root=tmp_path / "local",
                persistent_root=tmp_path / "nonexistent_drive" / "OcuLens",
            )
            for p_str in dirs.values():
                self.assertTrue(Path(p_str).exists())

    def test_alternative_dataset_readiness_zero_illegally_unlocked(self) -> None:
        reg = load_dataset_registry(Path("configs/datasets.yaml"))
        unlocked_train = [
            ds for ds, meta in reg["datasets"].items() if meta.get("enabled_for_training", False)
        ]
        self.assertEqual(unlocked_train, [], "No classification dataset should be unlocked without human verification")
        self.assertFalse(reg["datasets"]["justraigs"]["license_clarification"]["written_permission_obtained"])

    def test_train_config_versioning_and_calibration_partition_isolation(self) -> None:
        cfg = yaml.safe_load(Path("configs/train_baseline.yaml").read_text(encoding="utf-8"))
        self.assertIn("dataset_version", cfg)
        self.assertIn("split_version", cfg)
        self.assertTrue(cfg["training"]["auto_oom_fallback"])
        self.assertEqual(cfg["training"]["checkpoint_every_n_epochs"], 1)

        df = pd.DataFrame(
            [{"image_id": f"E{i}", "patient_id": f"P{i // 2}", "label": 1 if i < 12 else 0} for i in range(40)]
        )
        groups, _ = build_leakage_groups(df, image_id_col="image_id", patient_id_col="patient_id")
        df["leakage_group"] = groups
        sp = stratified_group_train_val_cal_split(df, label_col="label", val_frac=0.2, cal_frac=0.2, seed=42)
        t_pats = set(sp.loc[sp["split"] == "train", "patient_id"])
        v_pats = set(sp.loc[sp["split"] == "val", "patient_id"])
        c_pats = set(sp.loc[sp["split"] == "calibration", "patient_id"])
        self.assertTrue(t_pats.isdisjoint(v_pats))
        self.assertTrue(t_pats.isdisjoint(c_pats))
        self.assertTrue(v_pats.isdisjoint(c_pats))


class TestOcuLensV331RecoveryAndSafety(unittest.TestCase):
    """v3.3.1 tests: atomic beginning-of-epoch OOM rollback, checkpoint consistency, and notebook safety."""

    def test_oom_mid_epoch_rollback_prevents_double_counting_and_logs_event(self) -> None:
        from src.training.recovery import run_epoch_with_oom_rollback

        state = {"weight": 10.0, "steps_committed": 0}
        oom_triggered = {"once": False}

        def capture():
            return dict(state)

        def restore(snap):
            state.clear()
            state.update(snap)

        def run_epoch(bs: int, acc: int) -> float:
            # Simulate 4 steps; OOM hits on step 2 of the first attempt (after partial mutation!)
            for step in range(1, 5):
                state["weight"] += 1.0
                state["steps_committed"] += 1
                if step == 2 and not oom_triggered["once"]:
                    oom_triggered["once"] = True
                    raise RuntimeError("CUDA out of memory during forward pass")
            return 0.42

        loss, final_bs, final_acc, events = run_epoch_with_oom_rollback(
            epoch=1,
            batch_size=32,
            grad_accum_steps=2,
            auto_oom_fallback=True,
            capture_snapshot_fn=capture,
            restore_snapshot_fn=restore,
            run_epoch_fn=run_epoch,
        )
        self.assertAlmostEqual(loss, 0.42)
        self.assertEqual((final_bs, final_acc), (16, 4))
        self.assertEqual(final_bs * final_acc, 64)
        # Critical assertion: partial 2 steps before OOM were rolled back -> exactly 4 steps committed!
        self.assertEqual(state["steps_committed"], 4)
        self.assertAlmostEqual(state["weight"], 14.0)
        self.assertEqual(len(events), 1)
        self.assertTrue(events[0]["rollback_restored"])

        # Unrecoverable OOM at batch_size=1 fails safely with MemoryError
        with self.assertRaises(MemoryError):
            run_epoch_with_oom_rollback(
                epoch=2,
                batch_size=1,
                grad_accum_steps=64,
                auto_oom_fallback=True,
                capture_snapshot_fn=capture,
                restore_snapshot_fn=restore,
                run_epoch_fn=lambda _b, _a: (_ for _ in ()).throw(RuntimeError("CUDA out of memory")),
            )

    def test_checkpoint_resume_config_consistency_guard(self) -> None:
        from src.training.recovery import validate_checkpoint_config_consistency

        cfg = yaml.safe_load(Path("configs/train_baseline.yaml").read_text(encoding="utf-8"))
        good_ckpt = {
            "experiment_config": {"architecture": cfg["model"]["architecture"], "image_size": cfg["data"]["image_size"]}
        }
        validate_checkpoint_config_consistency(good_ckpt, cfg)

        bad_arch_ckpt = {"experiment_config": {"architecture": "convnext_small", "image_size": cfg["data"]["image_size"]}}
        with self.assertRaises(ValueError):
            validate_checkpoint_config_consistency(bad_arch_ckpt, cfg)

        bad_size_ckpt = {"experiment_config": {"architecture": cfg["model"]["architecture"], "image_size": 512}}
        with self.assertRaises(ValueError):
            validate_checkpoint_config_consistency(bad_size_ckpt, cfg)

    def test_colab_notebook_cell_order_and_locked_execution(self) -> None:
        nb = json.loads(Path("notebooks/OcuLens_AI_Colab_Pipeline.ipynb").read_text(encoding="utf-8"))
        code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 8)
        self.assertIn("OcuLens-AI-v3.3.9.zip", code_cells[0])
        self.assertIn("pip install -q -r requirements.txt", code_cells[1])
        self.assertIn("src.utils.hardware", code_cells[2])
        self.assertIn("unittest discover", code_cells[3])
        # Verify full download & training remain commented out (locked)
        for line in code_cells[6].splitlines() + code_cells[7].splitlines():
            stripped = line.strip()
            if "phase1_acquire_and_shard.py" in stripped or "src/training/train.py" in stripped:
                self.assertTrue(stripped.startswith("#"), f"Uncommented heavy command found: {stripped}")


class TestOcuLensV332TrainingAndRunPod(unittest.TestCase):
    """v3.3.2 tests: GPU-safe recursive CPU snapshotting, uneven grad accum, RNG restore, 10-field ckpt, RunPod storage."""

    def test_recursive_cpu_tensor_snapshot_and_device_restore(self) -> None:
        from src.training.recovery import recursive_to_cpu_clone, recursive_to_device

        class FakeGPUTensor:
            def __init__(self, val: float, device: str = "cuda:0") -> None:
                self.val = val
                self.device = device

            def detach(self):
                return self

            def cpu(self):
                return FakeGPUTensor(self.val, device="cpu")

            def clone(self):
                return FakeGPUTensor(self.val, device=self.device)

            def to(self, dev: str):
                return FakeGPUTensor(self.val, device=dev)

        opt_state = {
            "state": {0: {"exp_avg": FakeGPUTensor(1.5, "cuda:0"), "step": 42}},
            "param_groups": [{"lr": 3e-4, "betas": (0.9, 0.999)}],
        }
        snap = recursive_to_cpu_clone(opt_state)
        self.assertEqual(snap["state"][0]["exp_avg"].device, "cpu")
        self.assertEqual(snap["state"][0]["exp_avg"].val, 1.5)
        self.assertEqual(snap["param_groups"][0]["betas"], (0.9, 0.999))
        # Mutating original GPU tensor must NOT affect CPU snapshot
        opt_state["state"][0]["exp_avg"].val = 99.0
        self.assertEqual(snap["state"][0]["exp_avg"].val, 1.5)

        restored = recursive_to_device(snap, "cuda:0")
        self.assertEqual(restored["state"][0]["exp_avg"].device, "cuda:0")
        self.assertEqual(restored["state"][0]["exp_avg"].val, 1.5)

    def test_uneven_gradient_accumulation_exact_normalization(self) -> None:
        from src.training.recovery import compute_accum_group_size

        # Divisible: 8 steps, accum=4 -> [4,4,4,4, 4,4,4,4]
        self.assertEqual([compute_accum_group_size(s, 8, 4) for s in range(1, 9)], [4] * 8)
        # Non-divisible: 10 steps, accum=4 -> [4,4,4,4, 4,4,4,4, 2,2]
        self.assertEqual([compute_accum_group_size(s, 10, 4) for s in range(1, 11)], [4] * 8 + [2, 2])
        # Final group with single microbatch: 9 steps, accum=4 -> [4]*8 + [1]
        self.assertEqual([compute_accum_group_size(s, 9, 4) for s in range(1, 10)], [4] * 8 + [1])

    def test_rng_state_restoration_determinism(self) -> None:
        import random
        from src.training.recovery import capture_rng_states, restore_rng_states

        random.seed(123)
        np.random.seed(123)
        snap = capture_rng_states()
        py1 = [random.random() for _ in range(5)]
        np1 = np.random.rand(5).tolist()

        restore_rng_states(snap)
        py2 = [random.random() for _ in range(5)]
        np2 = np.random.rand(5).tolist()
        self.assertEqual(py1, py2)
        self.assertEqual(np1, np2)

    def test_10field_checkpoint_compatibility_and_allowed_hw_batch_change(self) -> None:
        from src.training.recovery import build_experiment_signature, validate_checkpoint_config_consistency

        cfg = yaml.safe_load(Path("configs/train_baseline.yaml").read_text(encoding="utf-8"))
        sig = build_experiment_signature(cfg)
        ckpt = {
            "experiment_config": sig,
            "hardware_batch_config": {"batch_size": 16, "grad_accum_steps": 4},
        }
        # Compatible config with OOM-adjusted batch_size is ALLOWED and logged
        notes = validate_checkpoint_config_consistency(ckpt, cfg)
        self.assertEqual(len(notes), 1)
        self.assertIn("Allowed hardware-driven", notes[0])

        # Incompatible seed or loss MUST be rejected
        bad_cfg = yaml.safe_load(Path("configs/train_baseline.yaml").read_text(encoding="utf-8"))
        bad_cfg["seed"] = 999
        with self.assertRaises(ValueError):
            validate_checkpoint_config_consistency(ckpt, bad_cfg)

        bad_loss_cfg = yaml.safe_load(Path("configs/train_baseline.yaml").read_text(encoding="utf-8"))
        bad_loss_cfg["training"]["loss"] = "focal"
        with self.assertRaises(ValueError):
            validate_checkpoint_config_consistency(ckpt, bad_loss_cfg)

    def test_persistent_storage_detection_and_ephemeral_rejection(self) -> None:
        from src.utils.storage import (
            PersistentStorageError,
            resolve_storage_layout,
            verify_persistent_storage,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "workspace" / "oculens"
            root.mkdir(parents=True)
            layout = resolve_storage_layout(default_root=str(root), env={})

            # 1. Dedicated persistent Network Volume mount (e.g., nfs4) -> PASSES
            good_mounts = [
                ("overlay", "/", "overlay"),
                ("runpod-netvol:/vol1", str(root.parent), "nfs4"),
            ]
            res = verify_persistent_storage(layout, min_free_gb=0.01, mounts_override=good_mounts)
            self.assertTrue(res["verified"])
            self.assertTrue(res["sentinel_verified"])

            # 2. Ephemeral container overlayfs on / -> REFUSED
            ephemeral_mounts = [("overlay", "/", "overlay")]
            with self.assertRaises(PersistentStorageError):
                verify_persistent_storage(layout, min_free_gb=0.01, mounts_override=ephemeral_mounts)

            # 3. Insufficient capacity -> REFUSED
            with self.assertRaises(PersistentStorageError):
                verify_persistent_storage(layout, min_free_gb=999_999.0, mounts_override=good_mounts)

    def test_runpod_assets_env_overrides_and_storage_estimator(self) -> None:
        from src.utils.storage import estimate_dataset_storage_requirements, resolve_storage_layout

        for rel in (
            "platforms/runpod/Dockerfile",
            "platforms/runpod/requirements-pinned.txt",
            "platforms/runpod/env.example",
            "platforms/runpod/check_gpu_cuda.py",
            "platforms/runpod/validate_storage.py",
            "platforms/runpod/preflight_dataset.py",
            "platforms/runpod/run_synthetic_smoke.sh",
            "platforms/runpod/run_training.sh",
            "platforms/runpod/RUNPOD_SETUP_AND_RECOVERY_GUIDE.md",
        ):
            self.assertTrue(Path(rel).exists(), f"Missing RunPod deliverable: {rel}")

        layout = resolve_storage_layout(env={"OCULENS_PERSISTENT_ROOT": "/mnt/netvol/oculens"})
        self.assertEqual(str(layout.checkpoints), "/mnt/netvol/oculens/checkpoints")

        est = estimate_dataset_storage_requirements(archive_size_gb=54.2, num_images=101442, measured_kb_per_processed_image=85.0)
        self.assertGreater(est["recommended_persistent_volume_gb"], 75.0)
        self.assertGreater(est["recommended_local_scratch_gb"], 20.0)


class TestOcuLensV333KaggleIntegration(unittest.TestCase):
    """v3.3.3 tests: Kaggle hardware/pkg detection, read-only TAR streaming, 20 GB cap, time-aware stop."""

    def test_kaggle_environment_detection_and_package_audit(self) -> None:
        from src.utils.kaggle_env import check_installed_packages, detect_kaggle_environment

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            env = detect_kaggle_environment(
                input_root=tp / "no_input",
                working_root=tp,
                scratch_root=tp,
                probe_internet=False,
            )
            self.assertIn("hardware", env)
            self.assertIn("packages", env)
            self.assertEqual(env["storage"]["working_saved_output_cap_gb"], 19.5)
            pkgs = check_installed_packages(("numpy", "cv2", "nonexistent_pkg_xyz"))
            self.assertIn("numpy", pkgs["installed"])
            self.assertIn("nonexistent_pkg_xyz", pkgs["missing"])

    def test_kaggle_readonly_input_discovery_and_zero_copy_tar_streaming(self) -> None:
        import os, tarfile
        from src.utils.kaggle_env import KaggleStorageError, discover_attached_dataset

        with tempfile.TemporaryDirectory() as tmp:
            ro_dir = Path(tmp) / "kaggle_input_ro"
            ro_dir.mkdir()
            tar_p = ro_dir / "justraigs_shard_00001.tar"
            buf = io.BytesIO()
            Image.fromarray(make_synthetic_fundus(128, seed=11)).save(buf, format="JPEG")
            raw_jpg = buf.getvalue()
            with tarfile.open(tar_p, "w") as tf:
                ti = tarfile.TarInfo(name="sample_001.jpg")
                ti.size = len(raw_jpg)
                tf.addfile(ti, io.BytesIO(raw_jpg))

            man_p = ro_dir / "splits.csv"
            pd.DataFrame(
                [
                    {
                        "image_id": "justraigs::p1::sample_001",
                        "shard_path": str(tar_p),
                        "shard_member": "sample_001.jpg",
                        "label": 1,
                        "split": "train",
                        "processing_status": "ok",
                    }
                ]
            ).to_csv(man_p, index=False)

            os.chmod(ro_dir, 0o555)
            try:
                info = discover_attached_dataset(ro_dir)
                self.assertEqual(info["streaming_mode"], "tar_shards_direct_stream")
                self.assertEqual(info["tar_shard_count"], 1)
                self.assertFalse(info["copy_to_working_required"])
                # Direct read from read-only input TAR shard without copying to working dir
                ds = FundusScreeningDataset(load_manifest_df(man_p), preprocess_cfg=PreprocessConfig(image_size=128))
                self.assertTrue(ds.use_tar_shards)
                item = ds[0]
                arr = item["image"].numpy() if HAS_TORCH else item["image"]
                self.assertEqual(arr.shape, (3, 128, 128))
            finally:
                os.chmod(ro_dir, 0o755)

            with self.assertRaises(KaggleStorageError):
                discover_attached_dataset(Path(tmp) / "does_not_exist")

    def test_kaggle_working_20gb_budget_and_insufficient_storage(self) -> None:
        from src.utils.kaggle_env import KaggleStorageError, validate_kaggle_working_budget

        with tempfile.TemporaryDirectory() as tmp:
            wdir = Path(tmp) / "working" / "oculens"
            ok = validate_kaggle_working_budget(wdir, estimated_checkpoint_gb=0.35, min_free_disk_gb=0.01)
            self.assertTrue(ok["verified"])

            # Exceeding 20 GB saved-output cap -> blocked
            with self.assertRaises(KaggleStorageError):
                validate_kaggle_working_budget(wdir, estimated_checkpoint_gb=12.0, max_saved_output_gb=19.5, min_free_disk_gb=0.01)

            # Insufficient free disk -> blocked
            with self.assertRaises(KaggleStorageError):
                validate_kaggle_working_budget(wdir, min_free_disk_gb=999_999.0)

    def test_time_aware_session_interruption_guard(self) -> None:
        from src.training.recovery import should_stop_for_session_limit

        stop1, _ = should_stop_for_session_limit(elapsed_minutes=120.0, max_session_minutes=660.0, avg_epoch_minutes=45.0, safety_buffer_minutes=15.0)
        self.assertFalse(stop1)
        stop2, msg2 = should_stop_for_session_limit(elapsed_minutes=605.0, max_session_minutes=660.0, avg_epoch_minutes=45.0, safety_buffer_minutes=15.0)
        self.assertTrue(stop2)
        self.assertIn("Safe session stop", msg2)

    def test_kaggle_deliverables_and_notebook_safety(self) -> None:
        for rel in (
            "notebooks/OcuLens_AI_Kaggle_Pipeline.ipynb",
            "platforms/kaggle/README.md",
            "platforms/kaggle/detect_environment.py",
            "platforms/kaggle/validate_storage.py",
            "platforms/kaggle/preflight_dataset.py",
            "platforms/kaggle/run_synthetic_smoke.sh",
            "platforms/kaggle/run_training.sh",
            "platforms/kaggle/env.example",
        ):
            self.assertTrue(Path(rel).exists(), f"Missing Kaggle deliverable: {rel}")

        nb = json.loads(Path("notebooks/OcuLens_AI_Kaggle_Pipeline.ipynb").read_text(encoding="utf-8"))
        code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 5)
        # Ensure real training stays commented out
        for line in code_cells[-1].splitlines():
            s = line.strip()
            if "run_training.sh" in s:
                self.assertTrue(s.startswith("#"), f"Uncommented real training in Kaggle notebook: {s}")


class TestOcuLensV334KaggleHardening(unittest.TestCase):
    """v3.3.4 tests: unpacked/ZIP/ambiguous project discovery, multi-shard relative paths, config override, unbypassable gates, GPU smoke."""

    def _make_fake_project(self, root: Path) -> None:
        for d in ("src", "configs", "notebooks"):
            (root / d).mkdir(parents=True, exist_ok=True)
        (root / "README.md").write_text("# OcuLens", encoding="utf-8")

    def test_kaggle_project_discovery_unpacked_zip_and_ambiguous_rejection(self) -> None:
        from src.utils.kaggle_env import KaggleStorageError, discover_and_prepare_kaggle_project

        # 1a. Auto-unpacked READ-ONLY directory (root-safe via writable_check_fn, skips data/ & shards/, creates missing working_root)
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            inp, wrk = tp / "input", tp / "working_missing"
            unpacked = inp / "my-slug" / "OcuLens-AI"
            self._make_fake_project(unpacked)
            (unpacked / "data").mkdir(parents=True, exist_ok=True)
            (unpacked / "data" / "huge.bin").write_bytes(b"dataset")
            (unpacked / "shards").mkdir(parents=True, exist_ok=True)
            (unpacked / "shards" / "s.tar").write_bytes(b"shard")
            res = discover_and_prepare_kaggle_project(
                working_root=wrk,
                input_root=inp,
                writable_check_fn=lambda _p: False,
            )
            self.assertTrue(res["copied_to_working"])
            self.assertTrue((Path(res["project_dir"]) / "README.md").exists())
            self.assertFalse((Path(res["project_dir"]) / "data").exists())
            self.assertFalse((Path(res["project_dir"]) / "shards").exists())

        # 1b. Writable directory -> no copy performed
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            inp, wrk = tp / "input", tp / "working"
            unpacked = inp / "my-slug" / "OcuLens-AI"
            self._make_fake_project(unpacked)
            res_w = discover_and_prepare_kaggle_project(
                working_root=wrk,
                input_root=inp,
                writable_check_fn=lambda _p: True,
            )
            self.assertFalse(res_w["copied_to_working"])
            self.assertEqual(Path(res_w["project_dir"]).resolve(), unpacked.resolve())

        # 2. Uploaded ZIP archive inside /kaggle/input/
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            inp, wrk = tp / "input", tp / "working"
            inp.mkdir()
            zp = inp / "OcuLens-AI-v3.3.5.zip"
            with zipfile.ZipFile(zp, "w") as zf:
                zf.writestr("OcuLens-AI/README.md", "# OcuLens")
                zf.writestr("OcuLens-AI/src/__init__.py", "")
                zf.writestr("OcuLens-AI/configs/datasets.yaml", "datasets: {}")
                zf.writestr("OcuLens-AI/notebooks/nb.ipynb", "{}")
            res_z = discover_and_prepare_kaggle_project(working_root=wrk, input_root=inp)
            self.assertIn("extracted_from_zip", res_z["source"])
            self.assertTrue((Path(res_z["project_dir"]) / "configs" / "datasets.yaml").exists())

        # 3. Ambiguous multiple unpacked directories -> MUST fail clearly
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            inp, wrk = tp / "input", tp / "working"
            self._make_fake_project(inp / "slug1" / "OcuLens-AI")
            self._make_fake_project(inp / "slug2" / "OcuLens-AI")
            with self.assertRaises(KaggleStorageError):
                discover_and_prepare_kaggle_project(working_root=wrk, input_root=inp)

    def test_kaggle_manifest_resolution_relative_multishard_readonly_and_ambiguity(self) -> None:
        import os, tarfile
        from src.utils.kaggle_env import KaggleStorageError, resolve_kaggle_manifest

        with tempfile.TemporaryDirectory() as tmp:
            ro_dir = Path(tmp) / "attached_ro"
            shards_sub = ro_dir / "shards"
            shards_sub.mkdir(parents=True)

            # Build 2 separate TAR shards referenced via RELATIVE paths in manifest
            rows = []
            for idx in (1, 2):
                tar_p = shards_sub / f"shard_{idx:02d}.tar"
                buf = io.BytesIO()
                Image.fromarray(make_synthetic_fundus(128, seed=idx + 20)).save(buf, format="JPEG")
                raw = buf.getvalue()
                with tarfile.open(tar_p, "w") as tf:
                    ti = tarfile.TarInfo(name=f"img_{idx}.jpg")
                    ti.size = len(raw)
                    tf.addfile(ti, io.BytesIO(raw))
                rows.append(
                    {
                        "image_id": f"ds::s{idx}::img_{idx}",
                        "shard_path": f"shards/shard_{idx:02d}.tar",  # RELATIVE path!
                        "shard_member": f"img_{idx}.jpg",
                        "label": idx % 2,
                        "split": "train",
                        "processing_status": "ok",
                    }
                )

            man1 = ro_dir / "manifest_primary.csv"
            pd.DataFrame(rows).to_csv(man1, index=False)

            os.chmod(shards_sub, 0o555)
            os.chmod(ro_dir, 0o555)
            try:
                res = resolve_kaggle_manifest(ro_dir)
                self.assertTrue(res["uses_tar_shards"])
                self.assertEqual(res["usable_records"], 2)
                self.assertEqual(res["sample_decoded_shape"], (3, 384, 384))
            finally:
                os.chmod(ro_dir, 0o755)
                os.chmod(shards_sub, 0o755)

            # Adding a 2nd manifest without explicit_manifest -> MUST fail as ambiguous
            (ro_dir / "manifest_other.csv").write_text("image_id,label\nA,0\n", encoding="utf-8")
            with self.assertRaises(KaggleStorageError):
                resolve_kaggle_manifest(ro_dir)

    def test_kaggle_config_override_redirects_outputs_without_mutating_base(self) -> None:
        from src.utils.kaggle_env import generate_kaggle_training_config

        base_cfg_p = Path("configs/train_baseline.yaml")
        orig_text = base_cfg_p.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            wrk = tp / "working" / "oculens"
            inp = tp / "input_ds"
            inp.mkdir()
            man = inp / "splits.csv"
            man.write_text("image_id,label,split\nA,0,train\n", encoding="utf-8")

            out_cfg = generate_kaggle_training_config(
                base_config_path=base_cfg_p,
                working_oculens_dir=wrk,
                manifest_path=man,
                attached_input_dir=inp,
            )
            self.assertEqual(base_cfg_p.read_text(encoding="utf-8"), orig_text, "Tracked baseline config must not be mutated")
            loaded = yaml.safe_load(out_cfg.read_text(encoding="utf-8"))
            self.assertTrue(loaded["cloud_environment"])
            self.assertTrue(str(loaded["outputs"]["checkpoint_dir"]).startswith(str(wrk.resolve())))
            self.assertTrue(str(loaded["outputs"]["ledger_csv"]).startswith(str(wrk.resolve())))
            self.assertTrue(str(loaded["outputs"]["history_dir"]).startswith(str(wrk.resolve())))

    def test_unbypassable_licensing_and_cloud_gates_at_training_entrypoints(self) -> None:
        reg = load_dataset_registry(Path("configs/datasets.yaml"))
        base_cfg = yaml.safe_load(Path("configs/train_baseline.yaml").read_text(encoding="utf-8"))
        # 1. Classification gate rejects JustRAIGS
        with self.assertRaises(RegistryValidationError):
            validate_experiment_config(base_cfg, reg, enforce_license_gates=True, cloud_environment=True)
        # 2. Unknown third-party cloud permission blocks cloud processing even if enabled_for_training were flipped
        reg_copy = yaml.safe_load(Path("configs/datasets.yaml").read_text(encoding="utf-8"))
        reg_copy["datasets"]["justraigs"]["enabled_for_training"] = True
        reg_copy["datasets"]["justraigs"]["third_party_cloud_processing_permitted"] = None
        with self.assertRaises(RegistryValidationError):
            validate_experiment_config(base_cfg, reg_copy, enforce_license_gates=True, cloud_environment=True)
        # 3. Verify all 3 training entry-point files call validate_experiment_config directly
        for rel in ("src/training/train.py", "src/segmentation/train_segmentation.py", "src/training/train_iqa.py"):
            src_txt = Path(rel).read_text(encoding="utf-8")
            self.assertIn("validate_experiment_config(", src_txt, f"Missing mandatory registry gate in {rel}")

    def test_gpu_smoke_reports_not_executed_without_cuda(self) -> None:
        from platforms.kaggle.run_gpu_smoke import run_cuda_gpu_smoke

        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "gpu_smoke.json"
            res = run_cuda_gpu_smoke(output_json=out_json)
            if not HAS_ML_STACK:
                self.assertEqual(res["status"], "NOT_EXECUTED")
                self.assertFalse(res["cuda_tested"])
                self.assertTrue(out_json.exists())

    def test_kaggle_9cell_notebook_active_preflight_and_locked_training(self) -> None:
        nb = json.loads(Path("notebooks/OcuLens_AI_Kaggle_Pipeline.ipynb").read_text(encoding="utf-8"))
        code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code_cells), 9)
        self.assertIn("discover_and_prepare_kaggle_project", code_cells[0])
        self.assertIn("run_gpu_smoke.py", code_cells[4])
        # Cell 7 (index 6) preflight MUST be active (uncommented)
        self.assertIn("validate_kaggle_working_budget(", code_cells[6])
        self.assertIn("validate_experiment_config(", code_cells[6])
        # Cell 9 (index 8) real training MUST stay commented out
        for line in code_cells[8].splitlines():
            s = line.strip()
            if "src/training/train.py" in s:
                self.assertTrue(s.startswith("#"), f"Uncommented real training in Cell 9: {s}")
