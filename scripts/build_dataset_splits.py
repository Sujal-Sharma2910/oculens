#!/usr/bin/env python3
"""
OcuLens AI v3.1 — Immutable Dataset Splitting, Pre/Post-Split Leakage Audit & External Contamination CLI.

Key v3.1 guarantees:
  1. Uses canonical `src/data/splits.py::build_leakage_groups_v3` (one-to-many `eye_id`, full
     `fellow_eye_id` resolution with zero phantom nodes, sentinel `patient_id` guard, internal
     exact `original_sha256` grouping, and percolation bounds).
  2. NEVER auto-merges images using `dhash64`; reports perceptual hash collisions strictly as an
     unmerged diagnostic (`dhash_diagnostic_audit`).
  3. Runs separated pre-split (`validate_leakage_groups`) and post-split
     (`validate_post_split_leakage`) validators.
  4. Supports optional external test set exact SHA-256 contamination detection
     (`--external-test-zip` / `--external-test-manifest`), explicitly noting that zero exact
     SHA-256 matches proves zero exact byte-identical overlap and NOT zero visual duplication.
  5. Writes immutable versioned split manifests (`justraigs_splits_v3.4_seed42.csv`, `.jsonl`,
     and `.audit.json`) and REFUSES to overwrite existing split manifests by default.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.dataset import load_manifest_df
from src.data.splits import (
    build_leakage_groups_v3,
    detect_external_test_contamination,
    inspect_identifier_coverage,
    stratified_group_train_val_cal_split,
    validate_leakage_groups,
    validate_post_split_leakage,
)


def build_splits_from_manifest(
    manifest_path: Path,
    out_csv: Path = Path("data/splits/justraigs_splits_v3.4_seed42.csv"),
    split_version: str = "splits_v3.4_seed42",
    val_frac: float = 0.15,
    cal_frac: float = 0.10,
    max_hamming: int = 4,  # retained for CLI/API backward compatibility; dHash is NEVER auto-merged
    seed: int = 42,
    require_verified_patient_ids: bool = False,
    allow_overwrite: bool = False,
    external_test_zips: Optional[Sequence[Path]] = None,
    external_test_manifest: Optional[Path] = None,
    external_dataset_name: str = "external_test",
    max_final_component_size: int = 50,
    max_final_component_frac: float = 0.05,
) -> Dict[str, Any]:
    out_csv = Path(out_csv)
    out_jsonl = out_csv.with_suffix(".jsonl")
    out_audit = out_csv.with_name(f"{out_csv.stem}.audit.json")

    if not allow_overwrite:
        for protected in (out_csv, out_jsonl, out_audit):
            if protected.exists():
                raise FileExistsError(
                    f"Immutable split guard refused to overwrite existing file: {protected}. "
                    "Choose a new versioned --out-csv / --split-version or pass --allow-overwrite explicitly."
                )

    df_all = load_manifest_df(manifest_path)
    total_manifest_rows = len(df_all)

    if "processing_status" in df_all.columns:
        df = df_all[df_all["processing_status"] == "ok"].copy()
    else:
        df = df_all.copy()

    df = df[df["label"].notna()].reset_index(drop=True)
    if len(df) == 0:
        raise ValueError(f"No readable, labelled records found in {manifest_path}")
    df["label"] = df["label"].astype(int)

    # 1. Inspect exact identifier coverage
    coverage = inspect_identifier_coverage(
        df,
        patient_id_col="patient_id",
        eye_id_col="eye_id",
        fellow_eye_col="fellow_eye_id",
        site_id_col="site_id",
        camera_col="camera",
    )
    if require_verified_patient_ids and not coverage["patient_disjoint_verified"]:
        raise RuntimeError(
            f"Blocked: patient_id_coverage_pct={coverage['patient_id_coverage_pct']}% (<100%). "
            "Cannot claim verified patient-disjoint splits."
        )

    # 2. Build v3.1 leakage groups (NO dHash auto-merging; SHA-256 exact byte-identity only)
    groups, provenance_stmt, grouping_report = build_leakage_groups_v3(
        df,
        image_id_col="image_id",
        patient_id_col="patient_id" if "patient_id" in df.columns else None,
        eye_id_col="eye_id" if "eye_id" in df.columns else None,
        fellow_eye_col="fellow_eye_id" if "fellow_eye_id" in df.columns else None,
        sha256_col="original_sha256" if "original_sha256" in df.columns else None,
        dhash_col="dhash64" if "dhash64" in df.columns else None,
        dataset_col="dataset" if "dataset" in df.columns else None,
        max_final_component_size=max_final_component_size,
        max_final_component_frac=max_final_component_frac,
    )

    # 3. Separated Pre-Split Grouping Validation
    pre_split_validation = validate_leakage_groups(
        df,
        groups,
        image_id_col="image_id",
        patient_id_col="patient_id" if "patient_id" in df.columns else None,
        eye_id_col="eye_id" if "eye_id" in df.columns else None,
        fellow_eye_col="fellow_eye_id" if "fellow_eye_id" in df.columns else None,
        sha256_col="original_sha256" if "original_sha256" in df.columns else None,
        dataset_col="dataset" if "dataset" in df.columns else None,
        max_final_component_size=max_final_component_size,
        max_final_component_frac=max_final_component_frac,
        raise_on_error=True,
    )

    df["leakage_group"] = groups
    df["split_version"] = split_version

    # 4. Reproducible stratified group train / val / calibration split
    split_df = stratified_group_train_val_cal_split(
        df, label_col="label", group_col="leakage_group", val_frac=val_frac, cal_frac=cal_frac, seed=seed
    )

    # 5. Separated Post-Split Leakage Validation
    post_split_validation = validate_post_split_leakage(
        split_df,
        image_id_col="image_id",
        group_col="leakage_group",
        split_col="split",
        label_col="label",
        patient_id_col="patient_id" if "patient_id" in split_df.columns else None,
        eye_id_col="eye_id" if "eye_id" in split_df.columns else None,
        fellow_eye_col="fellow_eye_id" if "fellow_eye_id" in split_df.columns else None,
        sha256_col="original_sha256" if "original_sha256" in split_df.columns else None,
        dataset_col="dataset" if "dataset" in split_df.columns else None,
        expected_record_count=len(df),
        raise_on_error=True,
    )

    # 6. Optional External Test Contamination Detection (exact SHA-256 only)
    external_contamination_report: Optional[Dict[str, Any]] = None
    if external_test_zips or external_test_manifest:
        ext_df = load_manifest_df(external_test_manifest) if external_test_manifest else None
        external_contamination_report = detect_external_test_contamination(
            internal_df=split_df,
            external_df=ext_df,
            external_zip_paths=external_test_zips,
            internal_image_id_col="image_id",
            internal_sha256_col="original_sha256",
            external_dataset_name=external_dataset_name,
            raise_on_contamination=False,
        )

    # 7. Write immutable versioned outputs (never overwrites legacy justraigs_splits.csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    split_df.to_csv(out_csv, index=False)

    with out_jsonl.open("w", encoding="utf-8") as fh:
        for rec in split_df.to_dict(orient="records"):
            fh.write(json.dumps(rec, default=str) + "\n")

    split_counts = split_df["split"].value_counts().to_dict()
    limitations: List[str] = []
    if not coverage["patient_disjoint_verified"]:
        limitations.append(
            f"EXPLORATORY_IMAGE_LEVEL_ONLY: patient_id coverage is {coverage['patient_id_coverage_pct']}% (<100%). "
            "Missing patient IDs are NOT treated as independent patients; do NOT claim patient-disjoint validation."
        )
    site_disjoint_verified = False
    if coverage["site_id_coverage_pct"] < 100.0:
        limitations.append(
            f"Site-disjoint internal validation unavailable (site_id coverage={coverage['site_id_coverage_pct']}%)."
        )
    limitations.append(
        "Perceptual dHash64 collisions are reported strictly as unmerged diagnostics and are NEVER auto-merged; "
        "exact byte-identity grouping uses original_sha256 only."
    )

    cross_partition_duplicate_audit = {
        "clean": post_split_validation["cross_split_exact_sha256"] == 0,
        "method": "exact_original_sha256",
        "cross_split_exact_sha256": post_split_validation["cross_split_exact_sha256"],
        "dhash_auto_merged": False,
        "dhash_max_hamming_deprecated_param": max_hamming,
        "note": (
            "Cross-partition exact duplicate audit checks exact original_sha256 byte-identity; "
            "dHash64 is strictly diagnostic and never auto-merged."
        ),
    }

    stats: Dict[str, Any] = {
        "split_version": split_version,
        "algorithm_version": "build_leakage_groups_v3.1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_manifest": str(manifest_path),
        "output_csv": str(out_csv),
        "output_jsonl": str(out_jsonl),
        "output_audit_json": str(out_audit),
        "seed": seed,
        "val_frac": val_frac,
        "cal_frac": cal_frac,
        "total_manifest_rows": total_manifest_rows,
        "eligible_ok_labelled_rows": len(split_df),
        "records_lost": len(df) - len(split_df),
        "patient_disjoint_verified": coverage["patient_disjoint_verified"],
        "site_disjoint_verified": site_disjoint_verified,
        "duplicate_leakage_checked": bool(post_split_validation["clean"]),
        "metadata_coverage_pct": {
            "patient_id": coverage["patient_id_coverage_pct"],
            "eye_id": coverage["eye_id_coverage_pct"],
            "fellow_eye_id": coverage["fellow_eye_id_coverage_pct"],
            "site_id": coverage["site_id_coverage_pct"],
            "camera": coverage["camera_coverage_pct"],
        },
        "evaluation_limitations": limitations,
        "identifier_coverage": coverage,
        "provenance_statement": provenance_stmt,
        "grouping_report": grouping_report,
        "pre_split_validation": pre_split_validation,
        "post_split_validation": post_split_validation,
        "dhash_diagnostic_audit": grouping_report["perceptual_audit"],
        "cross_partition_duplicate_audit": cross_partition_duplicate_audit,
        "external_test_contamination_audit": external_contamination_report,
        "split_counts": {k: int(v) for k, v in split_counts.items()},
        "split_positive_counts": {
            s: int(split_df.loc[split_df["split"] == s, "label"].sum()) for s in ("train", "val", "calibration")
        },
    }
    out_audit.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description="OcuLens AI v3.1 — Build Immutable Leakage-Proof Dataset Splits")
    parser.add_argument("--manifest", type=Path, required=True, help="Path to Phase 1 JSONL or CSV manifest")
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=Path("data/splits/justraigs_splits_v3.4_seed42.csv"),
        help="Versioned output CSV path (refuses overwrite unless --allow-overwrite is passed)",
    )
    parser.add_argument("--split-version", type=str, default="splits_v3.4_seed42")
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--cal-frac", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--require-verified-patient-ids", action="store_true")
    parser.add_argument(
        "--allow-overwrite",
        action="store_true",
        help="Explicitly allow overwriting an existing split manifest (disabled by default for immutability)",
    )
    parser.add_argument(
        "--external-test-zip",
        type=Path,
        action="append",
        default=None,
        help="Optional external test ZIP archive(s) (e.g. data/chaksu/Test.zip) for exact SHA-256 contamination check",
    )
    parser.add_argument(
        "--external-test-manifest",
        type=Path,
        default=None,
        help="Optional external test CSV/JSONL manifest with original_sha256 for contamination check",
    )
    parser.add_argument("--external-dataset-name", type=str, default="chaksu_test")
    parser.add_argument("--max-final-component-size", type=int, default=50)
    parser.add_argument("--max-final-component-frac", type=float, default=0.05)
    args = parser.parse_args()

    stats = build_splits_from_manifest(
        manifest_path=args.manifest,
        out_csv=args.out_csv,
        split_version=args.split_version,
        val_frac=args.val_frac,
        cal_frac=args.cal_frac,
        seed=args.seed,
        require_verified_patient_ids=args.require_verified_patient_ids,
        allow_overwrite=args.allow_overwrite,
        external_test_zips=args.external_test_zip,
        external_test_manifest=args.external_test_manifest,
        external_dataset_name=args.external_dataset_name,
        max_final_component_size=args.max_final_component_size,
        max_final_component_frac=args.max_final_component_frac,
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
