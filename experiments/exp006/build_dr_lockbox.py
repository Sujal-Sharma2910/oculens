#!/usr/bin/env python3
"""
OcuLens AI — EXP006 Zero-Leakage DR Lockbox & Manifest Builder.

Auto-discovers APTOS 2019 (train/val pool), Messidor-2 (external zero-shot lockbox),
and IDRiD (optional secondary external zero-shot lockbox) under data/dr/, regardless
of whether Kaggle archives were extracted with nested subdirectories or mirror CSVs.

Strict Zero-Leakage Protocol:
  1. Computes SHA-256 hashes of every Messidor-2 and IDRiD lockbox image FIRST.
  2. Scrubs APTOS 2019 against all lockbox hashes (0 external overlaps guaranteed).
  3. Deduplicates exact SHA-256 duplicates within APTOS 2019 BEFORE train/val splitting
     so no identical image can appear in both train and validation folds.
  4. Writes stratified 85/15 APTOS train/val manifests, lockbox manifests, lockbox
     hash registry (dr_lockbox_hashes.json), and an audit summary (dr_lockbox_audit.json).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
ICDR_NAMES = {
    0: "No DR",
    1: "Mild NPDR",
    2: "Moderate NPDR",
    3: "Severe NPDR",
    4: "Proliferative DR",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def index_images(root: Path) -> Dict[str, Path]:
    """Recursively index all images under root by both full filename and stem (lowercased)."""
    idx: Dict[str, Path] = {}
    if not root.exists():
        return idx
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            # Skip segmentation masks if full IDRiD archive was downloaded
            parts_lower = {part.lower() for part in p.parts}
            if any("mask" in part or "segmentation" in part or "groundtruths" in part for part in parts_lower):
                continue
            idx[p.name.lower()] = p
            idx.setdefault(p.stem.lower(), p)
    return idx


def resolve_image(img_id: str, img_index: Dict[str, Path]) -> Optional[Path]:
    raw = str(img_id).strip()
    if not raw or raw.lower() == "nan":
        return None
    name_key = Path(raw).name.lower()
    stem_key = Path(raw).stem.lower()
    if name_key in img_index:
        return img_index[name_key]
    if stem_key in img_index:
        return img_index[stem_key]
    return None


def find_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    lower_map = {c.strip().lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    for col in df.columns:
        cl = col.strip().lower()
        for cand in candidates:
            if cand.lower() in cl:
                return col
    return None


def parse_grade(val) -> Optional[int]:
    if pd.isna(val):
        return None
    try:
        g = int(round(float(val)))
        return g if 0 <= g <= 4 else None
    except (ValueError, TypeError):
        return None


def load_aptos(aptos_dir: Path) -> pd.DataFrame:
    """Supports both official Kaggle competition (train.csv) and mariaherrerot/aptos2019 (train_1.csv + valid.csv + test.csv)."""
    img_index = index_images(aptos_dir)
    if not img_index:
        raise FileNotFoundError(f"No images found under APTOS directory: {aptos_dir}")

    csv_files = sorted(aptos_dir.rglob("*.csv"))
    rows = []
    used_csvs = []
    for csv_path in csv_files:
        name_l = csv_path.name.lower()
        if "sample_submission" in name_l:
            continue
        try:
            df = pd.read_csv(csv_path)
        except Exception:
            continue
        id_col = find_col(df, ["id_code", "image", "image_id", "filename"])
        grade_col = find_col(df, ["diagnosis", "level", "dr_grade", "grade", "label"])
        if id_col is None or grade_col is None:
            continue
        used_csvs.append(str(csv_path.relative_to(aptos_dir)))
        for _, r in df.iterrows():
            g = parse_grade(r[grade_col])
            if g is None:
                continue
            p = resolve_image(r[id_col], img_index)
            if p is None:
                continue
            rows.append(
                {
                    "image_id": p.stem,
                    "image_path": str(p.resolve()),
                    "dr_grade": g,
                    "referable_dr": int(g >= 2),
                    "vt_dr": int(g >= 3),
                    "source": "aptos2019",
                }
            )

    if not rows:
        raise RuntimeError(
            f"Found {len(img_index)//2} images in {aptos_dir} but could not match any labeled CSV "
            f"(checked: {[c.name for c in csv_files]})."
        )
    out = pd.DataFrame(rows).drop_duplicates(subset=["image_path"]).reset_index(drop=True)
    print(f"[APTOS 2019] Loaded {len(out)} labeled images from CSVs: {used_csvs}")
    return out


def load_messidor2(messidor_dir: Path) -> pd.DataFrame:
    """Supports mariaherrerot/messidor2preprocess (messidor_data.csv) and standard Messidor-2 grade CSVs."""
    if not messidor_dir.exists():
        print(f"[Messidor-2] Directory not found ({messidor_dir}); skipping.")
        return pd.DataFrame()
    img_index = index_images(messidor_dir)
    csv_files = sorted(messidor_dir.rglob("*.csv"))
    rows = []
    skipped_ungradable = 0

    for csv_path in csv_files:
        try:
            df = pd.read_csv(csv_path)
        except Exception:
            continue
        id_col = find_col(df, ["id_code", "image_id", "image", "filename"])
        grade_col = find_col(df, ["adjudicated_dr_grade", "diagnosis", "dr_grade", "grade", "retinopathy grade"])
        gradable_col = find_col(df, ["adjudicated_gradable", "gradable"])
        if id_col is None or grade_col is None:
            continue

        for _, r in df.iterrows():
            if gradable_col is not None and not pd.isna(r[gradable_col]):
                try:
                    if int(round(float(r[gradable_col]))) == 0:
                        skipped_ungradable += 1
                        continue
                except (ValueError, TypeError):
                    pass
            g = parse_grade(r[grade_col])
            if g is None:
                continue
            p = resolve_image(r[id_col], img_index)
            if p is None:
                continue
            rows.append(
                {
                    "image_id": p.stem,
                    "image_path": str(p.resolve()),
                    "dr_grade": g,
                    "referable_dr": int(g >= 2),
                    "vt_dr": int(g >= 3),
                    "source": "messidor2",
                }
            )

    if not rows:
        print(f"[Messidor-2] WARNING: No matched rows in {messidor_dir} (CSVs: {[c.name for c in csv_files]})")
        return pd.DataFrame()

    out = pd.DataFrame(rows).drop_duplicates(subset=["image_path"]).reset_index(drop=True)
    print(f"[Messidor-2] Loaded {len(out)} gradable images (skipped ungradable={skipped_ungradable})")
    return out


def load_idrid(idrid_dir: Path) -> pd.DataFrame:
    """Supports mariaherrerot/idrid-dataset (idrid_labels.csv) and official IDRiD Disease Grading CSVs."""
    if not idrid_dir.exists():
        print(f"[IDRiD] Directory not found ({idrid_dir}); skipping.")
        return pd.DataFrame()
    img_index = index_images(idrid_dir)
    csv_files = sorted(idrid_dir.rglob("*.csv"))
    rows = []

    for csv_path in csv_files:
        name_l = csv_path.name.lower()
        if "localization" in name_l or "fovea" in name_l or "optic" in name_l:
            continue
        try:
            df = pd.read_csv(csv_path)
        except Exception:
            continue
        id_col = find_col(df, ["id_code", "image name", "image_name", "image_id", "image"])
        grade_col = find_col(df, ["diagnosis", "retinopathy grade", "dr_grade", "grade"])
        if id_col is None or grade_col is None:
            continue

        for _, r in df.iterrows():
            g = parse_grade(r[grade_col])
            if g is None:
                continue
            p = resolve_image(r[id_col], img_index)
            if p is None:
                continue
            rows.append(
                {
                    "image_id": p.stem,
                    "image_path": str(p.resolve()),
                    "dr_grade": g,
                    "referable_dr": int(g >= 2),
                    "vt_dr": int(g >= 3),
                    "source": "idrid",
                }
            )

    if not rows:
        print(f"[IDRiD] WARNING: No matched rows in {idrid_dir} (CSVs: {[c.name for c in csv_files]})")
        return pd.DataFrame()

    out = pd.DataFrame(rows).drop_duplicates(subset=["image_path"]).reset_index(drop=True)
    print(f"[IDRiD] Loaded {len(out)} graded images")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build zero-leakage DR lockbox & APTOS train/val manifests.")
    parser.add_argument("--aptos-dir", type=Path, default=Path("data/dr/aptos2019"))
    parser.add_argument("--messidor-dir", type=Path, default=Path("data/dr/messidor2"))
    parser.add_argument("--idrid-dir", type=Path, default=Path("data/dr/idrid"))
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/exp006/artifacts"))
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & hash untouched external lockboxes FIRST
    messidor_df = load_messidor2(args.messidor_dir)
    idrid_df = load_idrid(args.idrid_dir)

    lockbox_hashes: Dict[str, List[str]] = {}
    for name, df in [("messidor2", messidor_df), ("idrid", idrid_df)]:
        if len(df) == 0:
            continue
        df["sha256"] = [sha256_file(Path(p)) for p in df["image_path"]]
        for h in df["sha256"]:
            lockbox_hashes.setdefault(h, []).append(name)
        df.to_csv(args.out_dir / f"{name}_lockbox.csv", index=False)

    # 2. Load APTOS 2019, hash, scrub lockbox overlaps, and deduplicate exact hashes
    aptos_df = load_aptos(args.aptos_dir)
    aptos_df["sha256"] = [sha256_file(Path(p)) for p in aptos_df["image_path"]]

    n_raw = len(aptos_df)
    overlap_mask = aptos_df["sha256"].isin(lockbox_hashes.keys())
    n_lockbox_overlap = int(overlap_mask.sum())
    aptos_clean = aptos_df[~overlap_mask].copy()

    n_before_dedup = len(aptos_clean)
    aptos_clean = aptos_clean.drop_duplicates(subset=["sha256"], keep="first").reset_index(drop=True)
    n_internal_dups = n_before_dedup - len(aptos_clean)

    # 3. Stratified 85/15 split on clean, deduplicated APTOS pool
    sss = StratifiedShuffleSplit(n_splits=1, test_size=args.val_frac, random_state=args.seed)
    train_idx, val_idx = next(sss.split(aptos_clean, aptos_clean["dr_grade"]))
    train_df = aptos_clean.iloc[train_idx].reset_index(drop=True)
    val_df = aptos_clean.iloc[val_idx].reset_index(drop=True)

    # Hard assertion: zero hash intersection across train, val, and lockboxes
    train_hashes = set(train_df["sha256"])
    val_hashes = set(val_df["sha256"])
    ext_hashes = set(lockbox_hashes.keys())
    assert len(train_hashes & val_hashes) == 0, "LEAKAGE DETECTED between APTOS train and val!"
    assert len(train_hashes & ext_hashes) == 0, "LEAKAGE DETECTED between APTOS train and external lockbox!"
    assert len(val_hashes & ext_hashes) == 0, "LEAKAGE DETECTED between APTOS val and external lockbox!"

    train_df.to_csv(args.out_dir / "aptos_train.csv", index=False)
    val_df.to_csv(args.out_dir / "aptos_val.csv", index=False)

    with (args.out_dir / "dr_lockbox_hashes.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "total_unique_lockbox_hashes": len(ext_hashes),
                "cohorts": {
                    "messidor2": int(len(messidor_df)),
                    "idrid": int(len(idrid_df)),
                },
                "hashes": sorted(ext_hashes),
            },
            f,
            indent=2,
        )

    def grade_dist(df: pd.DataFrame) -> Dict[str, int]:
        if len(df) == 0:
            return {}
        vc = df["dr_grade"].value_counts().sort_index()
        return {f"grade_{k}_{ICDR_NAMES[k]}": int(v) for k, v in vc.items()}

    audit = {
        "aptos_raw": n_raw,
        "aptos_dropped_lockbox_overlap": n_lockbox_overlap,
        "aptos_dropped_internal_sha256_duplicates": n_internal_dups,
        "aptos_clean_total": int(len(aptos_clean)),
        "aptos_train_n": int(len(train_df)),
        "aptos_val_n": int(len(val_df)),
        "aptos_train_grades": grade_dist(train_df),
        "aptos_val_grades": grade_dist(val_df),
        "messidor2_lockbox_n": int(len(messidor_df)),
        "messidor2_lockbox_grades": grade_dist(messidor_df),
        "idrid_lockbox_n": int(len(idrid_df)),
        "idrid_lockbox_grades": grade_dist(idrid_df),
        "total_lockbox_sha256_hashes": len(ext_hashes),
        "zero_leakage_verified": True,
    }
    with (args.out_dir / "dr_lockbox_audit.json").open("w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    print("\n=== EXP006 ZERO-LEAKAGE DR LOCKBOX AUDIT ===")
    print(f"APTOS 2019 : raw={n_raw} | lockbox_overlaps={n_lockbox_overlap} | internal_dups={n_internal_dups} | clean={len(aptos_clean)}")
    print(f"  -> Train : {len(train_df)}  {audit['aptos_train_grades']}")
    print(f"  -> Val   : {len(val_df)}   {audit['aptos_val_grades']}")
    print(f"Messidor-2 : {len(messidor_df)} (LOCKED ZERO-SHOT)")
    print(f"IDRiD      : {len(idrid_df)} (LOCKED ZERO-SHOT)")
    print(f"SHA-256 Lockbox Hashes Saved: {len(ext_hashes)} -> {args.out_dir / 'dr_lockbox_hashes.json'}")
    print("Zero-leakage assertions PASSED.")


if __name__ == "__main__":
    main()
