#!/usr/bin/env python3
"""
OcuLens AI v3.3.8 — Official Chákṣu Archive & Directory Segmentation Manifest Adapter.

Supports the actual official Figshare Chákṣu structure (record 20123135 / PMC9898274):
  - Direct ZIP streaming from `Train.zip` and `Test.zip` (~11.33 GB compressed) WITHOUT
    extracting the ~230 GB uncompressed dataset to disk.
  - Also supports an already-extracted official Chákṣu directory tree (`Train/` and `Test/`).

Structure-aware rules (zero unsafe substring guessing):
  - Original fundus images are discovered strictly under `1.0_Original_Fundus_Images`
    scoped by camera folder (`Bosch`, `Forus`, `Remidio`).
  - Ground-truth masks are discovered strictly under `5.0_OD_OC_Mean_Median_Majority_STAPLE`
    and specifically the `STAPLE` fusion subset (the published paper shows STAPLE achieves
    the best agreement with the 5 expert ophthalmologists).
  - Explicitly ignores `2.0_Doctors_Annotations`, `3.0_Doctors_Annotations_Binary_OD_OC`,
    `4.0_OD_OC_Fusion_Images`, `6.0_Glaucoma_Decision`, and non-STAPLE fusion folders
    (`Mean`, `Median`, `Majority`, `Overlay`).
  - Keys every sample by `(camera, normalized_stem)` so identical filenames in different
    camera folders never collide, and preserves `camera` in manifest metadata.
  - Refuses to guess channel/pixel encodings if combined single-image OD/OC files are found
    without separate OD and OC mask files.
  - Strictly separates official Train (internal `train`/`val`) from official Test (`test` only).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.segmentation.dataset import validate_segmentation_manifest

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
KNOWN_CAMERAS = {"bosch": "Bosch", "forus": "Forus", "remidio": "Remidio"}
EXCLUDED_TOP_PREFIXES = (
    "2.0_doctors_annotations",
    "3.0_doctors_annotations",
    "4.0_od_oc_fusion",
    "6.0_glaucoma_decision",
)
NON_STAPLE_FUSIONS = {"mean", "median", "majority", "overlay"}
OD_TOKENS = {"od", "disc", "optic_disc", "opticdisc", "optic disc", "od_mask", "disc_mask"}
OC_TOKENS = {"oc", "cup", "optic_cup", "opticcup", "optic cup", "oc_mask", "cup_mask"}

MASK_SUFFIX_RE = re.compile(
    r"(?:[_\-\s]+(?:od|oc|disc|cup|mask|staple|gt|seg|binary|mean|median|majority|overlay))+$",
    re.IGNORECASE,
)


def normalize_chaksu_stem(name_or_path: str | Path) -> str:
    stem = Path(name_or_path).stem.strip()
    prev = None
    while prev != stem:
        prev = stem
        stem = MASK_SUFFIX_RE.sub("", stem).strip()
    return stem.lower()


def _norm_seg(seg: str) -> str:
    return re.sub(r"\s+", "_", seg.strip().lower())


def _extract_camera(parts_norm: List[str]) -> Optional[str]:
    found = [KNOWN_CAMERAS[p] for p in parts_norm if p in KNOWN_CAMERAS]
    if len(found) == 1:
        return found[0]
    # Also allow camera folders like "remidio_fop" or "forus_3nethra" if exact token starts with camera name
    if not found:
        for p in parts_norm:
            head = p.split("_")[0]
            if head in KNOWN_CAMERAS:
                found.append(KNOWN_CAMERAS[head])
    unique = list(dict.fromkeys(found))
    return unique[0] if len(unique) == 1 else None


def _classify_anatomy(parts_norm: List[str], filename_stem: str) -> Optional[str]:
    """Identify exact OD vs OC anatomy from explicit path segments or delimited filename tokens (never substring matching)."""
    hits = set()
    for p in parts_norm:
        if p in OD_TOKENS:
            hits.add("od")
        elif p in OC_TOKENS:
            hits.add("oc")
    if len(hits) == 1:
        return next(iter(hits))
    if len(hits) > 1:
        return None  # Ambiguous combined path

    # Fallback: delimited filename suffix tokens only (e.g. img01_OD.png, img01_cup.png)
    tokens = [t.lower() for t in re.split(r"[_\-\s]+", filename_stem.strip()) if t]
    fn_hits = set()
    for tok in tokens[-2:]:
        if tok in {"od", "disc"}:
            fn_hits.add("od")
        elif tok in {"oc", "cup"}:
            fn_hits.add("oc")
    return next(iter(fn_hits)) if len(fn_hits) == 1 else None


def _parse_official_entries(
    entries: List[str],
    official_split: str,
    archive_rel: Optional[str],
) -> List[Dict[str, Any]]:
    """
    Parse a list of relative POSIX paths (either ZIP member names or relative filesystem paths)
    belonging to one official Chákṣu partition (`train` or `test`).
    """
    orig_imgs: Dict[Tuple[str, str], str] = {}
    staple_od: Dict[Tuple[str, str], str] = {}
    staple_oc: Dict[Tuple[str, str], str] = {}
    staple_unclassified: List[str] = []

    saw_orig_root = False
    saw_staple_root = False

    for raw_entry in sorted(entries):
        if raw_entry.endswith("/") or "__MACOSX" in raw_entry:
            continue
        p = Path(raw_entry)
        if p.name.startswith(".") or p.suffix.lower() not in IMAGE_EXTS:
            continue

        parts_raw = list(p.parts[:-1])
        parts_norm = [_norm_seg(seg) for seg in parts_raw]

        # Skip explicitly excluded folders (individual expert annotations, fusion images, glaucoma decisions)
        if any(any(seg.startswith(ex) for ex in EXCLUDED_TOP_PREFIXES) for seg in parts_norm):
            continue

        # 1. Original fundus images under 1.0_Original_Fundus_Images
        if "1.0_original_fundus_images" in parts_norm:
            saw_orig_root = True
            idx = parts_norm.index("1.0_original_fundus_images")
            sub_parts = parts_norm[idx + 1 :]
            camera = _extract_camera(sub_parts)
            if camera is None:
                raise ValueError(
                    f"Original fundus image '{raw_entry}' under 1.0_Original_Fundus_Images is missing a valid camera "
                    f"folder ({sorted(KNOWN_CAMERAS.values())}). Refusing ambiguous layout."
                )
            key = (camera, normalize_chaksu_stem(p.name))
            if key in orig_imgs:
                raise ValueError(
                    f"Duplicate original image stem '{key}' in {official_split}: '{orig_imgs[key]}' vs '{raw_entry}'."
                )
            orig_imgs[key] = raw_entry
            continue

        # 2. Ground truth under 5.0_OD_OC_Mean_Median_Majority_STAPLE -> STAPLE only
        if "5.0_od_oc_mean_median_majority_staple" in parts_norm:
            idx = parts_norm.index("5.0_od_oc_mean_median_majority_staple")
            sub_parts = parts_norm[idx + 1 :]
            # Explicitly reject non-STAPLE fusion methods (mean, median, majority, overlay)
            if any(seg in NON_STAPLE_FUSIONS for seg in sub_parts):
                continue
            # Require explicit STAPLE segment
            if not any(seg == "staple" or seg.startswith("staple_") or seg.endswith("_staple") for seg in sub_parts):
                continue
            saw_staple_root = True
            camera = _extract_camera(sub_parts)
            if camera is None:
                raise ValueError(
                    f"STAPLE mask '{raw_entry}' is missing a valid camera folder ({sorted(KNOWN_CAMERAS.values())})."
                )
            anatomy = _classify_anatomy(sub_parts, p.stem)
            if anatomy is None:
                staple_unclassified.append(raw_entry)
                continue
            key = (camera, normalize_chaksu_stem(p.name))
            target_map = staple_od if anatomy == "od" else staple_oc
            if key in target_map:
                raise ValueError(
                    f"Duplicate STAPLE {anatomy.upper()} mask stem '{key}' in {official_split}: "
                    f"'{target_map[key]}' vs '{raw_entry}'."
                )
            target_map[key] = raw_entry

    if not saw_orig_root or not orig_imgs:
        raise ValueError(
            f"Official Chákṣu folder '1.0_Original_Fundus_Images' with camera subfolders (Bosch/Forus/Remidio) "
            f"was not found in {official_split}."
        )
    if not saw_staple_root:
        raise ValueError(
            f"Official Chákṣu STAPLE ground-truth folder under '5.0_OD_OC_Mean_Median_Majority_STAPLE' "
            f"was not found in {official_split}."
        )
    if staple_unclassified and (not staple_od or not staple_oc):
        raise ValueError(
            f"Found {len(staple_unclassified)} STAPLE files under '5.0_OD_OC_Mean_Median_Majority_STAPLE' "
            f"(e.g., '{staple_unclassified[0]}') without separate OD and OC mask directories/tokens. "
            "Refusing to guess channel/pixel encoding for combined OD/OC images without explicit configuration."
        )

    rows: List[Dict[str, Any]] = []
    missing_od, missing_oc = [], []
    for (camera, stem), img_ref in sorted(orig_imgs.items()):
        key = (camera, stem)
        if key not in staple_od:
            missing_od.append(f"{camera}/{Path(img_ref).name}")
            continue
        if key not in staple_oc:
            missing_oc.append(f"{camera}/{Path(img_ref).name}")
            continue
        row: Dict[str, Any] = {
            "sample_id": f"{camera.lower()}::{stem}",
            "camera": camera,
            "official_split": official_split,
        }
        if archive_rel is not None:
            row.update(
                {
                    "image_archive": archive_rel,
                    "image_member": img_ref,
                    "od_mask_archive": archive_rel,
                    "od_mask_member": staple_od[key],
                    "oc_mask_archive": archive_rel,
                    "oc_mask_member": staple_oc[key],
                }
            )
        else:
            row.update(
                {
                    "image_path": img_ref,
                    "od_mask_path": staple_od[key],
                    "oc_mask_path": staple_oc[key],
                }
            )
        rows.append(row)

    if missing_od or missing_oc:
        raise ValueError(
            f"Unmatched Chákṣu STAPLE masks in '{official_split}' (refusing to invent masks or guess ordering): "
            f"missing_od={missing_od[:5]} (total {len(missing_od)}), "
            f"missing_oc={missing_oc[:5]} (total {len(missing_oc)})."
        )
    return rows


def _locate_archive_or_dir(dataset_root: Path, split_name: str) -> Tuple[Optional[Path], Optional[Path]]:
    """Locate official Train.zip/Test.zip (preferred for zero-extraction streaming) or extracted Train/Test dir."""
    want_zip = f"{split_name.lower()}.zip"
    for p in sorted(dataset_root.iterdir()):
        if p.is_file() and p.name.lower() == want_zip:
            return p, None
    for p in sorted(dataset_root.rglob("*.zip")):
        if p.name.lower() == want_zip:
            return p, None
    for p in sorted(dataset_root.iterdir()):
        if p.is_dir() and p.name.lower() == split_name.lower():
            return None, p
    return None, None


def _collect_partition_rows(dataset_root: Path, split_name: str) -> Tuple[List[Dict[str, Any]], str]:
    zip_p, dir_p = _locate_archive_or_dir(dataset_root, split_name)
    if zip_p is not None:
        with zipfile.ZipFile(zip_p, "r") as zf:
            members = [info.filename for info in zf.infolist() if not info.is_dir()]
        rel_zip = str(zip_p.relative_to(dataset_root))
        return _parse_official_entries(members, split_name.lower(), archive_rel=rel_zip), "archive"
    if dir_p is not None:
        files = [str(p.relative_to(dataset_root).as_posix()) for p in sorted(dir_p.rglob("*")) if p.is_file()]
        return _parse_official_entries(files, split_name.lower(), archive_rel=None), "file"
    raise FileNotFoundError(
        f"Could not locate official Chákṣu '{split_name}.zip' or '{split_name}/' directory inside {dataset_root}."
    )


def prepare_chaksu_manifest(
    dataset_root: Path,
    out_manifest_csv: Path,
    val_fraction: float = 0.2,
    seed: int = 42,
    metadata_csv: Optional[Path] = None,
    out_test_manifest_csv: Optional[Path] = None,
    verify_sample_decode: bool = True,
) -> Dict[str, Any]:
    dataset_root = Path(dataset_root)
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Chákṣu dataset root does not exist: {dataset_root}")
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"val_fraction must be in (0, 1); got {val_fraction}")

    train_rows, train_mode = _collect_partition_rows(dataset_root, "Train")
    test_rows, test_mode = _collect_partition_rows(dataset_root, "Test")
    if train_mode != test_mode:
        raise ValueError(f"Mixed Train ({train_mode}) and Test ({test_mode}) storage modes are not supported.")

    # Optional verified patient-ID metadata join
    patient_map: Dict[str, str] = {}
    if metadata_csv is not None:
        meta_df = pd.read_csv(metadata_csv)
        id_col = next((c for c in ("sample_id", "image_id", "filename", "image_name") if c in meta_df.columns), None)
        pid_col = next((c for c in ("patient_id", "subject_id") if c in meta_df.columns), None)
        cam_col = "camera" if "camera" in meta_df.columns else None
        if id_col and pid_col:
            for _, mrow in meta_df.iterrows():
                if pd.notna(mrow[id_col]) and pd.notna(mrow[pid_col]):
                    raw_id = str(mrow[id_col]).strip()
                    pid = str(mrow[pid_col]).strip()
                    if not pid:
                        continue
                    if "::" in raw_id:
                        patient_map[raw_id.lower()] = pid
                    elif cam_col and pd.notna(mrow[cam_col]):
                        patient_map[f"{str(mrow[cam_col]).strip().lower()}::{normalize_chaksu_stem(raw_id)}"] = pid
                    else:
                        patient_map[normalize_chaksu_stem(raw_id)] = pid

    def _lookup_pid(r: Dict[str, Any]) -> str:
        sid = r["sample_id"].lower()
        if sid in patient_map:
            return patient_map[sid]
        stem = sid.split("::", 1)[-1]
        return patient_map.get(stem, "")

    all_train_have_pid = bool(train_rows) and all(bool(_lookup_pid(r)) for r in train_rows)
    rng = np.random.default_rng(seed)

    if all_train_have_pid:
        groups = sorted({_lookup_pid(r) for r in train_rows})
        if len(groups) < 2:
            raise ValueError("Need at least 2 distinct patients in official Train to create train and val splits.")
        perm = rng.permutation(len(groups))
        n_val_groups = max(1, int(round(len(groups) * val_fraction)))
        if n_val_groups >= len(groups):
            n_val_groups = len(groups) - 1
        val_groups = {groups[i] for i in perm[:n_val_groups]}
        for r in train_rows:
            pid = _lookup_pid(r)
            r["patient_id"] = pid
            r["split"] = "val" if pid in val_groups else "train"
        patient_disjoint_guaranteed = True
        disjoint_note = "Grouped strictly by verified patient_id from metadata CSV; zero patient overlap between train and val."
    else:
        if len(train_rows) < 2:
            raise ValueError("Need at least 2 images in official Train to create non-empty train and val splits.")
        perm = rng.permutation(len(train_rows))
        n_val = max(1, int(round(len(train_rows) * val_fraction)))
        if n_val >= len(train_rows):
            n_val = len(train_rows) - 1
        val_idx = set(int(i) for i in perm[:n_val])
        for idx, r in enumerate(train_rows):
            r["patient_id"] = _lookup_pid(r)
            r["split"] = "val" if idx in val_idx else "train"
        patient_disjoint_guaranteed = False
        disjoint_note = (
            "Image-level internal split performed from official Train only because verified patient IDs were "
            "unavailable; patient_disjoint_guaranteed=false. Official Test remains strictly untouched."
        )

    # Official Test remains 100% untouched as split='test'
    for r in test_rows:
        r["patient_id"] = _lookup_pid(r)
        r["split"] = "test"

    train_val_df = pd.DataFrame(train_rows)
    test_df = pd.DataFrame(test_rows)

    train_audit = validate_segmentation_manifest(
        train_val_df, base_dir=dataset_root, verify_sample_decode=verify_sample_decode, require_train_val=True
    )
    test_audit = validate_segmentation_manifest(
        test_df, base_dir=dataset_root, verify_sample_decode=verify_sample_decode, require_train_val=False
    )

    out_manifest_csv = Path(out_manifest_csv)
    out_manifest_csv.parent.mkdir(parents=True, exist_ok=True)
    # Write train/val manifest strictly WITHOUT official test rows so training never sees official Test
    train_val_df.to_csv(out_manifest_csv, index=False)

    test_out = (
        Path(out_test_manifest_csv)
        if out_test_manifest_csv is not None
        else out_manifest_csv.with_name(f"{out_manifest_csv.stem}_official_test.csv")
    )
    test_df.to_csv(test_out, index=False)

    camera_counts_train_val = train_val_df["camera"].value_counts().to_dict()
    camera_counts_test = test_df["camera"].value_counts().to_dict()

    summary = {
        "dataset_id": "chaksu",
        "ground_truth_fusion": "STAPLE",
        "storage_mode": train_mode,
        "full_extraction_avoided": train_mode == "archive",
        "dataset_root": str(dataset_root),
        "train_val_manifest_csv": str(out_manifest_csv),
        "official_test_manifest_csv": str(test_out),
        "official_test_excluded_from_train_val": True,
        "patient_disjoint_guaranteed": patient_disjoint_guaranteed,
        "patient_disjoint_note": disjoint_note,
        "split_counts": {
            "train": train_audit["split_counts"]["train"],
            "val": train_audit["split_counts"]["val"],
            "test": test_audit["split_counts"]["test"],
        },
        "camera_counts_train_val": camera_counts_train_val,
        "camera_counts_test": camera_counts_test,
        "all_paths_verified": bool(train_audit["all_paths_verified"] and test_audit["all_paths_verified"]),
        "decoded_samples_checked": int(train_audit["decoded_samples_checked"]) + int(test_audit["decoded_samples_checked"]),
    }
    summary_path = out_manifest_csv.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="OcuLens AI v3.3.8 — Official Chákṣu Archive/Directory Segmentation Manifest Adapter"
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--out-manifest-csv", type=Path, required=True)
    parser.add_argument("--out-test-manifest-csv", type=Path, default=None)
    parser.add_argument("--metadata-csv", type=Path, default=None)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    summary = prepare_chaksu_manifest(
        dataset_root=args.dataset_root,
        out_manifest_csv=args.out_manifest_csv,
        out_test_manifest_csv=args.out_test_manifest_csv,
        metadata_csv=args.metadata_csv,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
