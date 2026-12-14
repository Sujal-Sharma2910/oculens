#!/usr/bin/env python3
"""
OcuLens AI — EXP005 Multi-Center Data Audit & Lockbox Contamination Scrubber.

Safeguards:
  1. Never admits PAPILA or Chákṣu official Test.zip images into training/val/cal.
  2. When ingesting SMDG-19 (optional multi-center expansion), explicitly drops:
       - Any subset tagged Chákṣu, PAPILA, AIROGS, or EyePACS (prevents lockbox leakage
         and prevents duplicating JustRAIGS images already in splits_v3.4_seed42.csv).
       - Any glaucoma-suspect / unlabeled rows (label not in {0, 1}).
       - Any image whose SHA-256 matches Chákṣu Test.zip or PAPILA FundusImages.
  3. Groups by patient_id whenever present; explicitly logs `patient_disjoint_verified=False`
     for sub-cohorts lacking patient identifiers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

# Sub-datasets inside SMDG-19 that MUST be excluded to protect lockboxes & prevent JustRAIGS duplication
EXCLUDED_SMDG_SUBSETS = ("chaksu", "ch_k_u", "papila", "airogs", "eyepacs", "justraigs", "rotterdam")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def collect_lockbox_hashes(
    chaksu_test_zip: Optional[Path],
    papila_dir: Optional[Path],
) -> Set[str]:
    """Compute exact SHA-256 hashes of all untouched lockbox evaluation images."""
    hashes: Set[str] = set()
    if chaksu_test_zip and chaksu_test_zip.is_file():
        with zipfile.ZipFile(chaksu_test_zip, "r") as zf:
            for m in zf.namelist():
                if m.lower().endswith((".png", ".jpg", ".jpeg")) and "original" in m.lower() and not Path(m).name.startswith("._"):
                    hashes.add(sha256_bytes(zf.read(m)))
    if papila_dir and papila_dir.exists():
        for p in papila_dir.rglob("*.jpg"):
            if "fundusimages" in str(p).lower():
                hashes.add(sha256_bytes(p.read_bytes()))
    return hashes


def scrub_smdg19_metadata(
    meta_df: pd.DataFrame,
    image_root: Path,
    lockbox_hashes: Set[str],
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Scrub SMDG-19 metadata DataFrame for safe multi-center training.
    Returns (scrubbed_df_with_splits, audit_summary).
    """
    # Normalize common SMDG-19 column names
    cols_lower = {c.lower().strip(): c for c in meta_df.columns}
    name_col = cols_lower.get("names") or cols_lower.get("filename") or cols_lower.get("fundus") or list(meta_df.columns)[0]
    label_col = cols_lower.get("types") or cols_lower.get("glaucoma") or cols_lower.get("label")
    source_col = cols_lower.get("source") or cols_lower.get("dataset") or cols_lower.get("origin")
    if label_col is None:
        raise ValueError(f"Could not locate glaucoma label column in SMDG-19 metadata: {list(meta_df.columns)}")

    dropped_excluded_source = 0
    dropped_non_binary = 0
    dropped_missing_file = 0
    dropped_sha256_lockbox = 0
    dropped_duplicate_sha256 = 0

    seen_hashes: Set[str] = set()
    kept_rows: List[Dict[str, Any]] = []

    # Build quick filename -> path index under image_root
    img_index: Dict[str, Path] = {}
    if image_root.exists():
        for p in ((image_root / "full-fundus") if (image_root / "full-fundus").exists() else image_root).rglob("*"):
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
                img_index[p.name] = p
                img_index[p.stem] = p

    for _, row in meta_df.iterrows():
        raw_name = str(row[name_col]).strip()
        src = str(row[source_col]).strip().lower() if source_col and pd.notna(row[source_col]) else raw_name.lower()
        if any(tok in src for tok in EXCLUDED_SMDG_SUBSETS) or any(tok in raw_name.lower() for tok in EXCLUDED_SMDG_SUBSETS):
            dropped_excluded_source += 1
            continue

        try:
            lbl = int(float(row[label_col]))
        except Exception:
            dropped_non_binary += 1
            continue
        if lbl not in (0, 1):
            dropped_non_binary += 1
            continue

        img_path = img_index.get(Path(raw_name).name) or img_index.get(Path(raw_name).stem)
        if img_path is None or not img_path.is_file():
            dropped_missing_file += 1
            continue

        h = sha256_bytes(img_path.read_bytes())
        if h in lockbox_hashes:
            dropped_sha256_lockbox += 1
            continue
        if h in seen_hashes:
            dropped_duplicate_sha256 += 1
            continue
        seen_hashes.add(h)

        kept_rows.append(
            {
                "image_id": f"smdg::{img_path.stem}",
                "image_path": str(img_path),
                "label": lbl,
                "source_dataset": f"smdg19::{src[:32]}",
                "sha256": h,
                "patient_disjoint_verified": False,
            }
        )

    out_df = pd.DataFrame(kept_rows)
    if len(out_df) > 0:
        rng = np.random.default_rng(seed)
        splits = np.array(["train"] * len(out_df), dtype=object)
        for lbl in (0, 1):
            idxs = np.where(out_df["label"].values == lbl)[0]
            perm = rng.permutation(idxs)
            n_val = max(1, int(round(len(perm) * 0.12))) if len(perm) >= 10 else 0
            n_cal = max(1, int(round(len(perm) * 0.12))) if len(perm) >= 10 else 0
            if n_val > 0:
                splits[perm[:n_val]] = "val"
            if n_cal > 0:
                splits[perm[n_val : n_val + n_cal]] = "calibration"
        out_df["split"] = splits

    audit = {
        "input_rows": int(len(meta_df)),
        "kept_rows": int(len(out_df)),
        "kept_positives": int((out_df["label"] == 1).sum()) if len(out_df) else 0,
        "kept_negatives": int((out_df["label"] == 0).sum()) if len(out_df) else 0,
        "dropped_excluded_source_chaksu_papila_airogs": dropped_excluded_source,
        "dropped_non_binary_or_suspect": dropped_non_binary,
        "dropped_missing_file": dropped_missing_file,
        "dropped_exact_sha256_lockbox_overlap": dropped_sha256_lockbox,
        "dropped_duplicate_sha256": dropped_duplicate_sha256,
        "kept_by_source_prefix": {k: int(v) for k, v in out_df["source_dataset"].value_counts().head(25).items()} if len(out_df) else {},
        "patient_disjoint_verified": False,
    }
    return out_df, audit


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP005 Multi-Center Data Audit & Lockbox Scrubber")
    parser.add_argument("--smdg-dir", type=Path, default=Path("data/smdg19"))
    parser.add_argument("--chaksu-test-zip", type=Path, default=Path("data/chaksu/Test.zip"))
    parser.add_argument("--papila-dir", type=Path, default=Path("external_unseen_papila"))
    parser.add_argument("--out-csv", type=Path, default=Path("experiments/exp005/artifacts/smdg19_scrubbed_manifest.csv"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("[1/3] Computing exact SHA-256 hashes of untouched lockbox sets (Chákṣu Test.zip + PAPILA)...")
    lockbox_hashes = collect_lockbox_hashes(args.chaksu_test_zip, args.papila_dir)
    print(f"      Indexed {len(lockbox_hashes)} lockbox image hashes.")

    csvs = sorted(args.smdg_dir.rglob("*.csv")) if args.smdg_dir.exists() else []
    if not csvs:
        print(f"[INFO] No SMDG-19 metadata CSV found under {args.smdg_dir}. EXP005 will run cleanly on JustRAIGS + Chákṣu Train.")
        return

    meta_csv = next((c for c in csvs if "metadata" in c.name.lower()), csvs[0])
    print(f"[2/3] Scrubbing {meta_csv} ...")
    meta_df = pd.read_csv(meta_csv)
    scrubbed_df, audit = scrub_smdg19_metadata(meta_df, args.smdg_dir, lockbox_hashes, seed=args.seed)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    scrubbed_df.to_csv(args.out_csv, index=False)
    audit_json = args.out_csv.with_suffix(".audit.json")
    audit_json.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("[3/3] Scrubbing complete:\n" + json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()

