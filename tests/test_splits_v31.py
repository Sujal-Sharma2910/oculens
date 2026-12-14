"""
OcuLens AI v3.1 — Unit & Synthetic Regression Tests for Canonical Splitting (`src/data/splits.py`).

Covers:
  1. Synthetic reproduction of the legacy dHash percolation mega-group bug (never auto-merged).
  2. Synthetic reproduction of the legacy un-namespaced fellow_eye_id phantom-node bug (0 leaks).
  3. One-to-many eye_id mapping & multi-image fellow_eye_id resolution.
  4. Generic/sentinel patient_id rejection & max_patient_group_size guard.
  5. Cross-namespace internal exact original_sha256 grouping.
  6. Unknown IDs in explicit duplicate_clusters rejected (GroupingValidationError).
  7. Transitive percolation across overlapping duplicate_clusters rejected (PercolationGuardError).
  8. External test exact SHA-256 contamination detection (clean + planted ZIP hit + non-visual-proof wording).
  9. Separated pre-split (validate_leakage_groups) & post-split (validate_post_split_leakage) validators.
 10. Singleton reconciliation (missing + unresolved fellow_eye_id == singletons) & patient_disjoint_verified=False.
 11. Immutable split manifest generation (refuses to overwrite existing manifests by default).
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import pandas as pd

from scripts.build_dataset_splits import build_splits_from_manifest
from src.data.splits import (
    ExternalContaminationError,
    GroupingValidationError,
    PercolationGuardError,
    PostSplitLeakageError,
    UnionFind,
    build_leakage_groups,
    build_leakage_groups_v3,
    detect_external_test_contamination,
    stratified_group_train_val_cal_split,
    validate_leakage_groups,
    validate_post_split_leakage,
)


class TestSplitsV31(unittest.TestCase):
    def test_strict_union_find_blocks_phantom_nodes(self) -> None:
        uf = UnionFind(["A", "B"], strict=True)
        self.assertTrue(uf.union("A", "B"))
        with self.assertRaises(GroupingValidationError):
            uf.union("A", "PHANTOM_NODE")
        with self.assertRaises(GroupingValidationError):
            uf.find("PHANTOM_NODE")

    def test_regression_unnamespaced_fellow_eye_and_dhash_percolation(self) -> None:
        """
        Reproduces BOTH historic v3.3 JustRAIGS defects simultaneously:
          - Namespaced image_id ('justraigs::JustRAIGS_Train_0::TRAIN000000') with un-namespaced
            eye_id ('TRAIN000000') and fellow_eye_id ('TRAIN000001').
          - Massive identical dhash64 collisions across unrelated eyes (simulating the 51.8%
            real JustRAIGS collision rate that caused the 93,589-image mega-group).
        """
        rows = []
        # 200 paired eyes (400 images), 40 missing fellow_eye, 10 unresolved fellow_eye = 450 images
        for p in range(200):
            e0 = f"TRAIN{p * 2:06d}"
            e1 = f"TRAIN{p * 2 + 1:06d}"
            lbl = 1 if p < 20 else 0
            # Deliberately give ALL 400 images the SAME dhash64 to prove dHash is NEVER auto-merged
            rows.append(
                {
                    "image_id": f"justraigs::JustRAIGS_Train_0::{e0}",
                    "dataset": "justraigs",
                    "patient_id": "",
                    "eye_id": e0,
                    "fellow_eye_id": e1,
                    "original_sha256": hashlib.sha256(e0.encode()).hexdigest(),
                    "dhash64": "aaaaaaaaaaaaaaaa",
                    "label": lbl,
                }
            )
            rows.append(
                {
                    "image_id": f"justraigs::JustRAIGS_Train_0::{e1}",
                    "dataset": "justraigs",
                    "patient_id": "",
                    "eye_id": e1,
                    "fellow_eye_id": e0,
                    "original_sha256": hashlib.sha256(e1.encode()).hexdigest(),
                    "dhash64": "aaaaaaaaaaaaaaaa",
                    "label": lbl,
                }
            )
        # 40 missing fellow_eye rows
        for m in range(40):
            em = f"TRAIN_MISS_{m:04d}"
            rows.append(
                {
                    "image_id": f"justraigs::JustRAIGS_Train_1::{em}",
                    "dataset": "justraigs",
                    "patient_id": "",
                    "eye_id": em,
                    "fellow_eye_id": "",
                    "original_sha256": hashlib.sha256(em.encode()).hexdigest(),
                    "dhash64": "aaaaaaaaaaaaaaaa",
                    "label": 1 if m < 4 else 0,
                }
            )
        # 10 unresolved fellow_eye rows (pointing to eyes absent from the manifest)
        for u in range(10):
            eu = f"TRAIN_UNRES_{u:04d}"
            rows.append(
                {
                    "image_id": f"justraigs::JustRAIGS_Train_1::{eu}",
                    "dataset": "justraigs",
                    "patient_id": "",
                    "eye_id": eu,
                    "fellow_eye_id": f"MISSING_TARGET_{u:04d}",
                    "original_sha256": hashlib.sha256(eu.encode()).hexdigest(),
                    "dhash64": "aaaaaaaaaaaaaaaa",
                    "label": 0,
                }
            )

        df = pd.DataFrame(rows)
        groups, stmt, report = build_leakage_groups_v3(df)

        # Patient disjointness MUST be False at 0% coverage
        self.assertFalse(report["patient_disjoint_verified"])
        self.assertIn("NO PATIENT IDs", stmt)

        # Component structure: exactly 200 pairs + 50 singletons = 250 components, max size 2
        comp = report["component_audit"]
        self.assertEqual(comp["total_connected_components"], 250)
        self.assertEqual(comp["max_component_size"], 2)
        self.assertEqual(comp["component_size_histogram"], {"1": 50, "2": 200})

        # Singleton reconciliation: 40 missing + 10 unresolved == 50 singletons, 0 discrepancies
        recon = comp["singleton_reconciliation"]
        self.assertEqual(recon["unlinked_singleton_components"], 50)
        self.assertEqual(recon["singleton_missing_fellow_eye_count"], 40)
        self.assertEqual(recon["singleton_unresolved_fellow_eye_count"], 10)
        self.assertEqual(recon["singleton_other_discrepancy_count"], 0)
        self.assertTrue(recon["reconciles_cleanly"])

        # dHash diagnostic recorded 450 candidate rows and NEVER auto-merged them
        self.assertFalse(report["perceptual_audit"]["auto_merged"])
        self.assertEqual(report["perceptual_audit"]["exact_dhash_candidate_rows"], 450)

        # Pre-split validation passes
        pre = validate_leakage_groups(df, groups)
        self.assertTrue(pre["valid"])

        # Split 75/15/10 and verify 0 fellow-eye leaks post-split
        df["leakage_group"] = groups
        split_df = stratified_group_train_val_cal_split(df, label_col="label", val_frac=0.15, cal_frac=0.10, seed=42)
        post = validate_post_split_leakage(split_df, expected_record_count=len(df))
        self.assertTrue(post["clean"])
        self.assertEqual(post["cross_split_fellow_eye_pairs"], 0)
        self.assertEqual(post["cross_split_leakage_groups"], 0)
        self.assertEqual(post["cross_split_exact_sha256"], 0)

        # Check 75/15/10 proportions within tight tolerance
        self.assertAlmostEqual(post["split_summary"]["train"]["fraction"], 0.75, delta=0.02)
        self.assertAlmostEqual(post["split_summary"]["val"]["fraction"], 0.15, delta=0.02)
        self.assertAlmostEqual(post["split_summary"]["calibration"]["fraction"], 0.10, delta=0.02)

    def test_one_to_many_eye_id_and_multi_image_fellow_eye_resolution(self) -> None:
        # 3 images of Eye L1 + 2 images of fellow Eye R1 -> all 5 must land in 1 component
        # Plus 100 unrelated singleton images so effective_cap (0.05 * 105 = 5) allows size 5
        rows = [
            {"image_id": "ds::L1_v1", "eye_id": "L1", "fellow_eye_id": "R1", "original_sha256": "a1", "label": 1},
            {"image_id": "ds::L1_v2", "eye_id": "L1", "fellow_eye_id": "", "original_sha256": "a2", "label": 1},
            {"image_id": "ds::L1_v3", "eye_id": "L1", "fellow_eye_id": "R1", "original_sha256": "a3", "label": 1},
            {"image_id": "ds::R1_v1", "eye_id": "R1", "fellow_eye_id": "L1", "original_sha256": "b1", "label": 1},
            {"image_id": "ds::R1_v2", "eye_id": "R1", "fellow_eye_id": "", "original_sha256": "b2", "label": 1},
        ]
        for i in range(100):
            rows.append(
                {
                    "image_id": f"ds::S{i}",
                    "eye_id": f"S{i}",
                    "fellow_eye_id": "",
                    "original_sha256": f"sha_{i}",
                    "label": 0,
                }
            )
        df = pd.DataFrame(rows)
        groups, _, report = build_leakage_groups_v3(df)
        self.assertEqual(groups.iloc[:5].nunique(), 1)
        self.assertEqual(report["eye_audit"]["multi_image_eyes"], 2)
        self.assertGreaterEqual(report["union_edge_counts"].get("same_eye_id", 0), 3)
        self.assertGreaterEqual(report["union_edge_counts"].get("fellow_eye_id", 0), 1)
        self.assertTrue(validate_leakage_groups(df, groups)["valid"])

    def test_sentinel_patient_ids_rejected_and_mega_patient_blocked(self) -> None:
        # Generic sentinel tokens ("unknown", "NA", "0", "anonymous") must NOT merge rows
        df_sent = pd.DataFrame(
            [
                {"image_id": f"ds::I{i}", "patient_id": tok, "original_sha256": f"s{i}", "label": 0}
                for i, tok in enumerate(["unknown", "UNKNOWN", "NA", "0", "anonymous", "N/A", "", "missing"])
            ]
        )
        groups, _, report = build_leakage_groups_v3(df_sent)
        self.assertEqual(groups.nunique(), len(df_sent))
        self.assertFalse(report["patient_disjoint_verified"])
        self.assertEqual(report["patient_audit"]["valid_rows"], 0)
        self.assertGreaterEqual(report["patient_audit"]["sentinel_rejected_rows"], 6)

        # Corrupted non-sentinel patient_id exceeding max_patient_group_size raises GroupingValidationError
        df_mega = pd.DataFrame(
            [{"image_id": f"ds::I{i}", "patient_id": "CORRUPT_PAT_999", "label": 0} for i in range(12)]
        )
        with self.assertRaises(GroupingValidationError):
            build_leakage_groups_v3(df_mega, max_patient_group_size=10)

    def test_cross_namespace_internal_exact_sha256_grouping(self) -> None:
        shared_sha = hashlib.sha256(b"identical-retinal-bytes").hexdigest()
        rows = [
            {"image_id": "justraigs::J1", "dataset": "justraigs", "original_sha256": shared_sha, "label": 1},
            {"image_id": "brset::B1", "dataset": "brset", "original_sha256": shared_sha, "label": 1},
        ]
        for i in range(40):
            rows.append(
                {
                    "image_id": f"justraigs::U{i}",
                    "dataset": "justraigs",
                    "original_sha256": f"{i:064x}",
                    "label": 0,
                }
            )
        df = pd.DataFrame(rows)
        groups, _, report = build_leakage_groups_v3(df)
        self.assertEqual(groups.iloc[0], groups.iloc[1])
        self.assertEqual(report["sha256_audit"]["cross_namespace_duplicate_hashes"], 1)
        self.assertEqual(report["union_edge_counts"].get("exact_sha256"), 1)

    def test_unknown_cluster_ids_and_transitive_percolation_rejected(self) -> None:
        df = pd.DataFrame([{"image_id": f"I{i}", "original_sha256": f"h{i}", "label": 0} for i in range(60)])

        # Unknown ID in duplicate_clusters MUST raise GroupingValidationError
        with self.assertRaises(GroupingValidationError):
            build_leakage_groups_v3(df, duplicate_clusters=[["I0", "DOES_NOT_EXIST"]])

        # Overlapping small clusters (each size 2) chaining past effective_cap (0.05 * 60 = 3) MUST raise PercolationGuardError
        overlapping = [["I0", "I1"], ["I1", "I2"], ["I2", "I3"], ["I3", "I4"]]
        with self.assertRaises(PercolationGuardError):
            build_leakage_groups_v3(df, duplicate_clusters=overlapping, max_final_component_frac=0.05)

    def test_external_test_sha256_contamination_clean_and_planted(self) -> None:
        img_a = b"synthetic-fundus-bytes-A"
        img_b = b"synthetic-fundus-bytes-B"
        img_c = b"synthetic-fundus-bytes-C"
        internal_df = pd.DataFrame(
            [
                {"image_id": "justraigs::A", "original_sha256": hashlib.sha256(img_a).hexdigest()},
                {"image_id": "justraigs::B", "original_sha256": hashlib.sha256(img_b).hexdigest()},
            ]
        )
        with tempfile.TemporaryDirectory(prefix="oculens_ext_") as tmp:
            clean_zip = Path(tmp) / "chaksu_clean.zip"
            with zipfile.ZipFile(clean_zip, "w") as zf:
                zf.writestr("Test/img_c.jpg", img_c)

            rep_clean = detect_external_test_contamination(
                internal_df=internal_df,
                external_zip_paths=[clean_zip],
                external_dataset_name="chaksu_test",
                raise_on_contamination=True,
            )
            self.assertTrue(rep_clean["clean_exact_byte_identity"])
            self.assertEqual(rep_clean["exact_sha256_match_count"], 0)
            self.assertIn("NOT proof of zero visual duplication", rep_clean["scope_statement"])

            dirty_zip = Path(tmp) / "chaksu_dirty.zip"
            with zipfile.ZipFile(dirty_zip, "w") as zf:
                zf.writestr("Test/img_c.jpg", img_c)
                zf.writestr("Test/leaked_a.jpg", img_a)

            rep_dirty = detect_external_test_contamination(
                internal_df=internal_df,
                external_zip_paths=[dirty_zip],
                external_dataset_name="chaksu_test",
                raise_on_contamination=False,
            )
            self.assertFalse(rep_dirty["clean_exact_byte_identity"])
            self.assertEqual(rep_dirty["exact_sha256_match_count"], 1)
            self.assertEqual(rep_dirty["matches"][0]["internal_image_ids"], ["justraigs::A"])

            with self.assertRaises(ExternalContaminationError):
                detect_external_test_contamination(
                    internal_df=internal_df,
                    external_zip_paths=[dirty_zip],
                    external_dataset_name="chaksu_test",
                    raise_on_contamination=True,
                )

    def test_separated_pre_and_post_split_validators_catch_violations(self) -> None:
        df = pd.DataFrame(
            [
                {"image_id": "ds::E0", "eye_id": "E0", "fellow_eye_id": "E1", "original_sha256": "s0", "label": 1},
                {"image_id": "ds::E1", "eye_id": "E1", "fellow_eye_id": "E0", "original_sha256": "s1", "label": 1},
                {"image_id": "ds::E2", "eye_id": "E2", "fellow_eye_id": "", "original_sha256": "s2", "label": 0},
                {"image_id": "ds::E3", "eye_id": "E3", "fellow_eye_id": "", "original_sha256": "s2", "label": 0},
            ]
        )
        bad_groups = pd.Series(["G0", "G1", "G2", "G3"], index=df.index)
        pre_rep = validate_leakage_groups(df, bad_groups, raise_on_error=False)
        self.assertFalse(pre_rep["valid"])
        self.assertEqual(pre_rep["split_fellow_eye_refs"], 2)
        self.assertEqual(pre_rep["split_sha256_hashes"], 1)
        with self.assertRaises(GroupingValidationError):
            validate_leakage_groups(df, bad_groups, raise_on_error=True)

        bad_split_df = df.copy()
        bad_split_df["leakage_group"] = bad_groups
        bad_split_df["split"] = ["train", "val", "train", "calibration"]
        post_rep = validate_post_split_leakage(bad_split_df, raise_on_error=False)
        self.assertFalse(post_rep["clean"])
        self.assertEqual(post_rep["cross_split_fellow_eye_pairs"], 1)
        self.assertEqual(post_rep["cross_split_exact_sha256"], 1)
        with self.assertRaises(PostSplitLeakageError):
            validate_post_split_leakage(bad_split_df, raise_on_error=True)

    def test_immutable_versioned_manifest_refuses_overwrite(self) -> None:
        with tempfile.TemporaryDirectory(prefix="oculens_immut_") as tmp:
            tmp_path = Path(tmp)
            manifest = tmp_path / "justraigs_manifest.jsonl"
            with manifest.open("w", encoding="utf-8") as fh:
                for p in range(30):
                    for side in (0, 1):
                        eye = f"T{p * 2 + side:04d}"
                        fellow = f"T{p * 2 + (1 - side):04d}"
                        fh.write(
                            json.dumps(
                                {
                                    "image_id": f"justraigs::p0::{eye}",
                                    "dataset": "justraigs",
                                    "eye_id": eye,
                                    "fellow_eye_id": fellow,
                                    "patient_id": "",
                                    "original_sha256": hashlib.sha256(eye.encode()).hexdigest(),
                                    "dhash64": "ffffffffffffffff",
                                    "label": 1 if p < 6 else 0,
                                    "processing_status": "ok",
                                }
                            )
                            + "\n"
                        )
            out_csv = tmp_path / "justraigs_splits_v3.4_seed42.csv"
            stats = build_splits_from_manifest(
                manifest_path=manifest,
                out_csv=out_csv,
                split_version="splits_v3.4_seed42",
                seed=42,
            )
            self.assertTrue(out_csv.exists())
            self.assertTrue(out_csv.with_suffix(".jsonl").exists())
            self.assertTrue(out_csv.with_name("justraigs_splits_v3.4_seed42.audit.json").exists())
            self.assertFalse(stats["patient_disjoint_verified"])
            self.assertEqual(stats["post_split_validation"]["cross_split_fellow_eye_pairs"], 0)
            self.assertFalse(stats["dhash_diagnostic_audit"]["auto_merged"])

            # Second call to same path MUST fail by default (immutability guard)
            with self.assertRaises(FileExistsError):
                build_splits_from_manifest(
                    manifest_path=manifest,
                    out_csv=out_csv,
                    split_version="splits_v3.4_seed42",
                    seed=42,
                )

    def test_backwards_compatible_build_leakage_groups_wrapper(self) -> None:
        df = pd.DataFrame(
            [
                {"image_id": "justraigs::p0::A0", "eye_id": "A0", "fellow_eye_id": "A1", "label": 0},
                {"image_id": "justraigs::p0::A1", "eye_id": "A1", "fellow_eye_id": "A0", "label": 0},
                {"image_id": "justraigs::p0::B0", "eye_id": "B0", "fellow_eye_id": "", "label": 1},
            ]
        )
        groups, stmt = build_leakage_groups(df, image_id_col="image_id", fellow_eye_col="fellow_eye_id")
        self.assertEqual(groups.iloc[0], groups.iloc[1])
        self.assertNotEqual(groups.iloc[0], groups.iloc[2])
        self.assertIn("NO PATIENT IDs", stmt)


if __name__ == "__main__":
    unittest.main()
