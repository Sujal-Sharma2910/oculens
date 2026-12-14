#!/usr/bin/env python3
"""
OcuLens AI v3 — Complete 13-Stage Full-Corpus Processing & Accounting Pipeline (Issues C & D).

Stages:
  1. Archive discovery
  2. Archive integrity verification (checksum + ZipFile testzip)
  3. Sequential archive extraction (one archive at a time)
  4. Image decoding & format verification
  5. Heuristic image-quality diagnostics
  6. Raw SHA-256 & 64-bit dHash computation
  7. Exact & near-duplicate detection across archives
  8. Schema-flexible label & metadata CSV joining
  9. Namespaced image IDs (`dataset::archive::stem`) & provenance preservation
 10. TAR shard writing (direct consumption by TarShardFundusDataset)
 11. Incremental streaming JSONL manifest (`manifest.jsonl`)
 12. Mutually exclusive CorpusAccountingLedger (zero double-counting)
 13. Post-run shard & manifest integrity verification
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import tarfile
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.phase1_acquire_and_shard import verify_file_checksum
from src.data.preprocessing import PreprocessConfig, preprocess_fundus_rgb
from src.data.validation import compute_basic_image_quality, compute_dhash64_rgb


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass
class CorpusAccountingLedger:
    """
    Mutually exclusive record accounting.
    Every extracted source image lands in EXACTLY ONE terminal bucket:
      - assigned_train / assigned_val / assigned_calibration / assigned_unsplit
      - excluded_corrupted / excluded_duplicate / excluded_missing_label / excluded_other
    """

    dataset_name: str = "JustRAIGS"
    expected_records: int = 0
    downloaded_records: int = 0
    extracted_records: int = 0
    readable_records: int = 0
    labelled_records: int = 0

    # Mutually exclusive terminal states (sum MUST equal extracted_records)
    assigned_train: int = 0
    assigned_val: int = 0
    assigned_calibration: int = 0
    assigned_unsplit: int = 0
    excluded_corrupted: int = 0
    excluded_duplicate: int = 0
    excluded_missing_label: int = 0
    excluded_other: int = 0
    exclusion_reasons: Dict[str, int] = field(default_factory=dict)

    def record_terminal(self, state: str, reason: Optional[str] = None) -> None:
        valid = {
            "assigned_train",
            "assigned_val",
            "assigned_calibration",
            "assigned_unsplit",
            "excluded_corrupted",
            "excluded_duplicate",
            "excluded_missing_label",
            "excluded_other",
        }
        if state not in valid:
            raise ValueError(f"Invalid terminal accounting state: {state}")
        setattr(self, state, getattr(self, state) + 1)
        if state.startswith("excluded_"):
            key = reason or state
            self.exclusion_reasons[key] = self.exclusion_reasons.get(key, 0) + 1

    def validate_accounting(self, strict_expected: bool = False) -> Dict[str, Any]:
        assigned_total = (
            self.assigned_train + self.assigned_val + self.assigned_calibration + self.assigned_unsplit
        )
        excluded_total = (
            self.excluded_corrupted
            + self.excluded_duplicate
            + self.excluded_missing_label
            + self.excluded_other
        )
        terminal_sum = assigned_total + excluded_total
        unaccounted = self.extracted_records - terminal_sum
        expected_match = (self.expected_records == 0) or (self.extracted_records == self.expected_records)
        clean = (unaccounted == 0) and (expected_match if strict_expected else True)
        return {
            "ledger": asdict(self),
            "assigned_total": assigned_total,
            "excluded_total": excluded_total,
            "terminal_sum": terminal_sum,
            "unaccounted_extracted_records": unaccounted,
            "expected_count_matches_extracted": expected_match,
            "accounting_clean": clean,
        }


def measure_compression_fidelity(rgb_uint8: np.ndarray, qualities=(98, 95, 90, 80)) -> List[Dict[str, float]]:
    """Benchmark PSNR (dB) and byte size across JPEG qualities vs lossless PNG."""
    png_buf = io.BytesIO()
    Image.fromarray(rgb_uint8).save(png_buf, format="PNG")
    png_kb = round(len(png_buf.getvalue()) / 1024.0, 2)

    orig_f = rgb_uint8.astype(np.float64)
    results = [{"format": "PNG_lossless", "quality": 100, "size_kb": png_kb, "psnr_db": float("inf")}]
    for q in qualities:
        buf = io.BytesIO()
        Image.fromarray(rgb_uint8).save(buf, format="JPEG", quality=q, subsampling=0)
        size_kb = round(len(buf.getvalue()) / 1024.0, 2)
        buf.seek(0)
        rec = np.array(Image.open(buf).convert("RGB"), dtype=np.float64)
        mse = float(np.mean((orig_f - rec) ** 2))
        psnr = 99.0 if mse < 1e-10 else float(10.0 * np.log10((255.0 ** 2) / mse))
        results.append({"format": f"JPEG_Q{q}", "quality": q, "size_kb": size_kb, "psnr_db": round(psnr, 2)})
    return results


def load_label_lookup(
    label_csv: Optional[Path],
    id_col: str = "Eye ID",
    label_col: str = "Final Label",
    label_map: Optional[Dict[str, int]] = None,
    patient_col: Optional[str] = None,
    fellow_eye_col: Optional[str] = None,
    site_col: Optional[str] = None,
    camera_col: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    """Load label & metadata lookup keyed by normalized image stem."""
    if label_csv is None:
        return {}
    if not label_csv.exists():
        raise FileNotFoundError(f"Label CSV not found: {label_csv}")
    lmap = label_map or {"RG": 1, "NRG": 0, "1": 1, "0": 0, "glaucoma": 1, "normal": 0, "healthy": 0}
    lookup: Dict[str, Dict[str, Any]] = {}
    with label_csv.open("r", encoding="utf-8-sig", errors="replace") as fh:
        first_line = fh.readline(); fh.seek(0); delim = ";" if first_line.count(";") > first_line.count(",") else ","; reader = csv.DictReader(fh, delimiter=delim)
        for row in reader:
            raw_id = (row.get(id_col) or "").strip()
            if not raw_id:
                continue
            stem = Path(raw_id).stem
            raw_lbl = (row.get(label_col) or "").strip()
            mapped = lmap.get(raw_lbl, lmap.get(raw_lbl.lower()))
            lookup[stem] = {
                "raw_id": raw_id,
                "label": mapped,
                "raw_label": raw_lbl,
                "patient_id": (row.get(patient_col) or "").strip() if patient_col else "",
                "eye_id": raw_id,
                "fellow_eye_id": (row.get(fellow_eye_col) or "").strip() if fellow_eye_col else "",
                "site_id": (row.get(site_col) or "").strip() if site_col else "",
                "camera": (row.get(camera_col) or "").strip() if camera_col else "",
            }
    return lookup


def verify_tar_shards_and_manifest(manifest_jsonl: Path) -> Dict[str, Any]:
    """Post-run verification: confirm every shard referenced in manifest exists and is readable."""
    if not manifest_jsonl.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_jsonl}")
    shard_members: Dict[str, set] = {}
    records_checked = 0
    missing_shards = set()
    missing_members = []

    with manifest_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("processing_status") != "ok":
                continue
            records_checked += 1
            sp = rec["shard_path"]
            sm = rec["shard_member"]
            if sp not in shard_members:
                p = Path(sp)
                if not p.exists():
                    missing_shards.add(sp)
                    shard_members[sp] = set()
                else:
                    with tarfile.open(p, "r") as tf:
                        shard_members[sp] = set(tf.getnames())
            if sm not in shard_members[sp]:
                missing_members.append(f"{sp}::{sm}")

    return {
        "verified": len(missing_shards) == 0 and len(missing_members) == 0,
        "ok_records_verified": records_checked,
        "shards_verified": len(shard_members) - len(missing_shards),
        "missing_shards": sorted(missing_shards),
        "missing_members": missing_members[:20],
    }


def run_full_corpus_pipeline(
    zip_archives: Sequence[Path],
    output_dir: Path,
    dataset_name: str = "justraigs",
    label_csv: Optional[Path] = None,
    id_col: str = "Eye ID",
    label_col: str = "Final Label",
    patient_col: Optional[str] = None,
    fellow_eye_col: Optional[str] = None,
    site_col: Optional[str] = None,
    camera_col: Optional[str] = None,
    expected_records: int = 0,
    archive_checksums: Optional[Dict[str, str]] = None,
    target_size: int = 512,
    jpeg_quality: int = 95,
    images_per_shard: int = 2500,
    crop_fov: bool = True,
    delete_raw_after: bool = False,
    confirm_delete_raw: bool = False,
) -> Dict[str, Any]:
    """
    Execute all 13 full-corpus stages sequentially with streaming JSONL manifest
    and mutually-exclusive accounting.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = output_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    manifest_jsonl = output_dir / f"{dataset_name}_manifest.jsonl"
    accounting_json = output_dir / f"{dataset_name}_accounting_report.json"

    pp_cfg = PreprocessConfig(image_size=target_size, crop_fov=crop_fov, apply_clahe=False, normalize_imagenet=False)
    label_lookup = load_label_lookup(
        label_csv,
        id_col=id_col,
        label_col=label_col,
        patient_col=patient_col,
        fellow_eye_col=fellow_eye_col,
        site_col=site_col,
        camera_col=camera_col,
    )

    ledger = CorpusAccountingLedger(dataset_name=dataset_name, expected_records=expected_records)
    seen_sha256: Dict[str, str] = {}
    seen_dhash: Dict[int, List[str]] = {}
    shard_idx = 0
    in_shard = 0
    tar_handle: Optional[tarfile.TarFile] = None
    current_shard_path: Optional[Path] = None
    shards_created: List[str] = []

    def open_next_shard() -> Tuple[tarfile.TarFile, Path]:
        nonlocal shard_idx, in_shard
        shard_idx += 1
        in_shard = 0
        sp = shard_dir / f"{dataset_name}_shard_{shard_idx:05d}.tar"
        shards_created.append(str(sp))
        return tarfile.open(sp, "w"), sp

    with manifest_jsonl.open("w", encoding="utf-8") as mf:
        try:
            for zpath in sorted(zip_archives):
                if not zpath.exists():
                    raise FileNotFoundError(f"Archive not found: {zpath}")
                if archive_checksums and zpath.name in archive_checksums:
                    verify_file_checksum(zpath, archive_checksums[zpath.name])

                try:
                    zf = zipfile.ZipFile(zpath, "r")
                except zipfile.BadZipFile as exc:
                    raise zipfile.BadZipFile(f"Corrupt ZIP archive {zpath.name}: {exc}") from exc

                with zf:
                    bad_member = zf.testzip()
                    if bad_member is not None:
                        raise zipfile.BadZipFile(f'CRC integrity failure in {zpath.name} at member {bad_member}')
                    members = sorted(
                        (m for m in zf.infolist() if not m.is_dir() and Path(m.filename).suffix.lower() in IMAGE_EXTS),
                        key=lambda m: m.filename,
                    )
                    ledger.downloaded_records += len(members)
                    archive_had_error = False

                    for info in members:
                        ledger.extracted_records += 1
                        stem = Path(info.filename).stem
                        namespaced_id = f"{dataset_name}::{zpath.stem}::{stem}"

                        raw_bytes = zf.read(info)
                        raw_sha = hashlib.sha256(raw_bytes).hexdigest()

                        # Stage 4: Decode
                        try:
                            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
                            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                            if bgr is None:
                                raise ValueError("cv2.imdecode returned None")
                            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        except Exception as exc:
                            archive_had_error = True
                            ledger.record_terminal("excluded_corrupted", reason="decode_error")
                            mf.write(
                                json.dumps(
                                    {
                                        "image_id": namespaced_id,
                                        "source_archive": zpath.name,
                                        "shard_path": "",
                                        "shard_member": "",
                                        "original_sha256": raw_sha,
                                        "dhash64": "",
                                        "label": None,
                                        "patient_id": "",
                                        "eye_id": stem,
                                        "site_id": "",
                                        "camera": "",
                                        "split": "excluded",
                                        "processing_status": "excluded_corrupted",
                                        "exclusion_reason": f"decode_error: {exc}",
                                    }
                                )
                                + "\n"
                            )
                            continue

                        ledger.readable_records += 1

                        # Stage 8: Label joining BEFORE registering SHA-256 so an unlabelled duplicate
                        # can never shadow a valid labelled record regardless of archive sort order.
                        meta = label_lookup.get(stem)
                        if label_csv is not None and (meta is None or meta["label"] is None):
                            if raw_sha in seen_sha256:
                                ledger.record_terminal("excluded_duplicate", reason="exact_sha256_duplicate")
                                status_str, reason_str = "excluded_duplicate", f"duplicate_of:{seen_sha256[raw_sha]}"
                            else:
                                ledger.record_terminal("excluded_missing_label", reason="missing_or_unmapped_label")
                                status_str, reason_str = "excluded_missing_label", "missing_or_unmapped_label"
                            mf.write(
                                json.dumps(
                                    {
                                        "image_id": namespaced_id,
                                        "source_archive": zpath.name,
                                        "shard_path": "",
                                        "shard_member": "",
                                        "original_sha256": raw_sha,
                                        "dhash64": "",
                                        "label": None,
                                        "patient_id": "",
                                        "eye_id": stem,
                                        "site_id": "",
                                        "camera": "",
                                        "split": "excluded",
                                        "processing_status": status_str,
                                        "exclusion_reason": reason_str,
                                    }
                                )
                                + "\n"
                            )
                            continue

                        # Stage 6-7: Exact SHA-256 duplicate isolation across valid labelled records
                        if raw_sha in seen_sha256:
                            ledger.record_terminal("excluded_duplicate", reason="exact_sha256_duplicate")
                            mf.write(
                                json.dumps(
                                    {
                                        "image_id": namespaced_id,
                                        "source_archive": zpath.name,
                                        "shard_path": "",
                                        "shard_member": "",
                                        "original_sha256": raw_sha,
                                        "dhash64": "",
                                        "label": meta["label"] if meta else None,
                                        "patient_id": meta["patient_id"] if meta else "",
                                        "eye_id": stem,
                                        "site_id": "",
                                        "camera": "",
                                        "split": "excluded",
                                        "processing_status": "excluded_duplicate",
                                        "exclusion_reason": f"duplicate_of:{seen_sha256[raw_sha]}",
                                    }
                                )
                                + "\n"
                            )
                            continue
                        seen_sha256[raw_sha] = namespaced_id

                        if meta is not None and meta["label"] is not None:
                            ledger.labelled_records += 1

                        # Stage 5 & 10: Quality diagnostics, dHash, FOV preprocess & TAR write
                        qual = compute_basic_image_quality(rgb)
                        dh = compute_dhash64_rgb(rgb)
                        seen_dhash.setdefault(dh, []).append(namespaced_id)

                        proc_rgb = preprocess_fundus_rgb(rgb, pp_cfg)
                        out_buf = io.BytesIO()
                        Image.fromarray(proc_rgb).save(out_buf, format="JPEG", quality=jpeg_quality, subsampling=0)
                        out_bytes = out_buf.getvalue()

                        if tar_handle is None or in_shard >= images_per_shard:
                            if tar_handle is not None:
                                tar_handle.close()
                            tar_handle, current_shard_path = open_next_shard()

                        member_name = f"{zpath.stem}__{stem}.jpg"
                        ti = tarfile.TarInfo(name=member_name)
                        ti.size = len(out_bytes)
                        tar_handle.addfile(ti, io.BytesIO(out_bytes))
                        in_shard += 1

                        ledger.record_terminal("assigned_unsplit")
                        mf.write(
                            json.dumps(
                                {
                                    "image_id": namespaced_id,
                                    "source_archive": zpath.name,
                                    "shard_path": str(current_shard_path),
                                    "shard_member": member_name,
                                    "original_sha256": raw_sha,
                                    "dhash64": f"{dh:016x}",
                                    "label": meta["label"] if meta else None,
                                    "patient_id": meta["patient_id"] if meta else "",
                                    "eye_id": meta["eye_id"] if meta else stem,
                                    "fellow_eye_id": meta["fellow_eye_id"] if meta else "",
                                    "site_id": meta["site_id"] if meta else "",
                                    "camera": meta["camera"] if meta else "",
                                    "quality_heuristic": qual,
                                    "split": "unsplit",
                                    "processing_status": "ok",
                                    "exclusion_reason": "",
                                }
                            )
                            + "\n"
                        )

                    # Safe deletion gate: only if requested AND zero archive errors
                    if delete_raw_after and confirm_delete_raw and not archive_had_error:
                        if tar_handle is not None:
                            tar_handle.close()
                            tar_handle = None
                        zpath.unlink()
        finally:
            if tar_handle is not None:
                tar_handle.close()

    # Stage 12 & 13: Accounting & post-run shard verification
    acct = ledger.validate_accounting(strict_expected=(expected_records > 0))
    verification = verify_tar_shards_and_manifest(manifest_jsonl)
    near_dup_groups = sum(1 for v in seen_dhash.values() if len(v) > 1)

    report = {
        "manifest_jsonl": str(manifest_jsonl),
        "shards_created": shards_created,
        "exact_dhash_collision_groups": near_dup_groups,
        "accounting": acct,
        "verification": verification,
    }
    accounting_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def save_accounting_report(ledger: CorpusAccountingLedger, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(ledger.validate_accounting(), indent=2), encoding="utf-8")
    return out_path
