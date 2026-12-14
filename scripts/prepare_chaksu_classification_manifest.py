#!/usr/bin/env python3
"""
OcuLens AI — Chákṣu Glaucoma Screening Classification Manifest Builder (Zero-Extraction ZIP Streaming).

Reads `6.0_Glaucoma_Decision/Glaucoma_Decision_Comparison_{Bosch,Forus,Remidio}_majority.csv`
directly from official `Train.zip` and `Test.zip`, matches each sample by `(camera, stem)`
against `1.0_Original_Fundus_Images/{Camera}/`, creates stratified `train` / `val` / `calibration`
splits strictly from `Train.zip`, and writes `Test.zip` separately as `official_test`.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
CAMERAS = ("Bosch", "Forus", "Remidio")


def _extract_left_stem(raw_name: str) -> str:
    # e.g. 'Image101.jpg-Image101-1.jpg' -> 'image101', 'IMG_3709.tif-IMG_3709-1.tif' -> 'img_3709'
    s = str(raw_name).strip()
    if "-" in s:
        left = s.split("-", 1)[0].strip()
    else:
        left = s
    return Path(left).stem.strip().lower()


def _parse_label(raw_decision: object) -> int:
    s = str(raw_decision).strip().upper()
    if "GLAUCOMA" in s or "SUSPECT" in s or "SUSUPECT" in s:
        return 1
    if "NORMAL" in s:
        return 0
    raise ValueError(f"Unrecognized glaucoma decision label: {raw_decision!r}")


def _extract_partition_rows(zip_path: Path, dataset_root: Path, official_split: str) -> List[Dict[str, Any]]:
    rel_zip = str(zip_path.relative_to(dataset_root).as_posix())
    rows: List[Dict[str, Any]] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = [n for n in zf.namelist() if not n.endswith("/") and "__MACOSX" not in n]

        for cam in CAMERAS:
            # Index original images for this camera
            img_map: Dict[str, str] = {}
            for n in sorted(names):
                p = Path(n)
                parts_l = [pt.lower() for pt in p.parts[:-1]]
                if p.name.startswith(".") or p.suffix.lower() not in IMAGE_EXTS:
                    continue
                if "1.0_original_fundus_images" in parts_l and cam.lower() in parts_l:
                    stem = p.stem.strip().lower()
                    img_map[stem] = n

            # Locate majority decision CSV for this camera
            target_csv = None
            for n in sorted(names):
                low = n.lower()
                if "6.0_glaucoma_decision" in low and f"glaucoma_decision_comparison_{cam.lower()}_majority.csv" in low:
                    target_csv = n
                    break
            if target_csv is None:
                raise FileNotFoundError(
                    f"Could not find Glaucoma_Decision_Comparison_{cam}_majority.csv inside {zip_path.name}"
                )

            df_dec = pd.read_csv(io.BytesIO(zf.read(target_csv)))
            dec_col = next(
                (c for c in df_dec.columns if c.strip().lower() in {"majority decision", "glaucoma decision"}),
                None,
            )
            if dec_col is None:
                raise ValueError(f"No decision column found in {target_csv}: columns={list(df_dec.columns)}")

            label_map: Dict[str, int] = {}
            for _, r in df_dec.iterrows():
                if pd.isna(r["Images"]) or pd.isna(r[dec_col]):
                    continue
                stem = _extract_left_stem(str(r["Images"]))
                label_map[stem] = _parse_label(r[dec_col])

            matched = 0
            for stem, member in sorted(img_map.items()):
                if stem not in label_map:
                    continue
                rows.append(
                    {
                        "sample_id": f"{cam.lower()}::{stem}",
                        "camera": cam,
                        "official_split": official_split,
                        "image_archive": rel_zip,
                        "image_member": member,
                        "label": int(label_map[stem]),
                    }
                )
                matched += 1
            if matched == 0:
                raise ValueError(f"Zero images matched glaucoma decisions for camera={cam} in {zip_path.name}")

    return rows


def prepare_chaksu_classification_manifest(
    dataset_root: Path,
    out_manifest_csv: Path,
    val_fraction: float = 0.15,
    cal_fraction: float = 0.15,
    seed: int = 42,
) -> Dict[str, Any]:
    dataset_root = Path(dataset_root)
    train_zip = dataset_root / "Train.zip"
    test_zip = dataset_root / "Test.zip"
    if not train_zip.is_file() or not test_zip.is_file():
        raise FileNotFoundError(f"Expected Train.zip and Test.zip inside {dataset_root}")

    train_rows = _extract_partition_rows(train_zip, dataset_root, "train")
    test_rows = _extract_partition_rows(test_zip, dataset_root, "test")

    # Stratified split of official Train into train / val / calibration
    rng = np.random.default_rng(seed)
    df_tr = pd.DataFrame(train_rows)
    splits = np.array(["train"] * len(df_tr), dtype=object)

    for lbl in (0, 1):
        idxs = np.where(df_tr["label"].values == lbl)[0]
        perm = rng.permutation(idxs)
        n_val = max(1, int(round(len(perm) * val_fraction)))
        n_cal = max(1, int(round(len(perm) * cal_fraction)))
        splits[perm[:n_val]] = "val"
        splits[perm[n_val : n_val + n_cal]] = "calibration"

    df_tr["split"] = splits
    df_te = pd.DataFrame(test_rows)
    df_te["split"] = "test"

    out_manifest_csv = Path(out_manifest_csv)
    out_manifest_csv.parent.mkdir(parents=True, exist_ok=True)
    df_tr.to_csv(out_manifest_csv, index=False)

    test_out = out_manifest_csv.with_name(f"{out_manifest_csv.stem}_official_test.csv")
    df_te.to_csv(test_out, index=False)

    summary = {
        "dataset_id": "chaksu",
        "task": "glaucoma_screening",
        "storage_mode": "archive",
        "full_extraction_avoided": True,
        "train_val_cal_manifest_csv": str(out_manifest_csv),
        "official_test_manifest_csv": str(test_out),
        "official_test_excluded_from_train_val_cal": True,
        "split_counts": {
            "train": int((df_tr["split"] == "train").sum()),
            "val": int((df_tr["split"] == "val").sum()),
            "calibration": int((df_tr["split"] == "calibration").sum()),
            "test": int(len(df_te)),
        },
        "class_balance": {
            "train_pos": int(((df_tr["split"] == "train") & (df_tr["label"] == 1)).sum()),
            "val_pos": int(((df_tr["split"] == "val") & (df_tr["label"] == 1)).sum()),
            "cal_pos": int(((df_tr["split"] == "calibration") & (df_tr["label"] == 1)).sum()),
            "test_pos": int((df_te["label"] == 1).sum()),
        },
    }
    out_manifest_csv.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Prepare Chákṣu Glaucoma Screening Classification Manifest (ZIP streaming)")
    parser.add_argument("--dataset-root", type=Path, default=Path("data/chaksu"))
    parser.add_argument("--out-manifest-csv", type=Path, default=Path("artifacts/manifests/chaksu_cls_train_val_cal.csv"))
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--cal-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    summary = prepare_chaksu_classification_manifest(
        dataset_root=args.dataset_root,
        out_manifest_csv=args.out_manifest_csv,
        val_fraction=args.val_fraction,
        cal_fraction=args.cal_fraction,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
