#!/usr/bin/env python3
"""
OcuLens AI v3 — Phase 1: Dynamic Multi-Archive Resumable Acquisition & Verification (Issue A).

Capabilities:
  1. Queries live Zenodo API metadata to discover exact downloadable archives,
     URLs, byte sizes, and MD5/SHA-256 checksums (never hardcoded).
  2. Performs disk-space pre-checks before downloading each archive.
  3. Supports HTTP Range resumable downloads via `.part` temporary files.
  4. Verifies archive checksums (md5/sha256) and maintains `download_manifest.json`.
  5. Enforces the JustRAIGS `enabled_for_training` hard gate in `configs/datasets.yaml`.
  6. Never deletes a raw archive unless full archive validation AND manifest
     verification succeed AND `--delete-raw-after` is explicitly passed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.registry import RegistryValidationError, load_dataset_registry


class AcquisitionError(RuntimeError):
    """Raised on checksum mismatch, incomplete download, or insufficient disk space."""


def check_free_disk_gb(target_dir: Path, required_gb: float) -> float:
    target_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(target_dir).free / (1024 ** 3)
    if free_gb < required_gb:
        raise AcquisitionError(
            f"Insufficient disk space at {target_dir}: {free_gb:.2f} GB free, "
            f"but {required_gb:.2f} GB required."
        )
    return round(free_gb, 2)


def compute_file_digest(path: Path, algorithm: str = "md5") -> str:
    alg = algorithm.lower().strip()
    if alg not in {"md5", "sha256"}:
        raise ValueError(f"Unsupported checksum algorithm: {algorithm}")
    h = hashlib.new(alg)
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_file_checksum(path: Path, expected_checksum: Optional[str]) -> bool:
    """
    Verify checksum in Zenodo format ('md5:<hex>' or 'sha256:<hex>').
    Raises AcquisitionError on mismatch.
    """
    if not expected_checksum:
        return True
    if ":" in expected_checksum:
        alg, expected_hex = expected_checksum.split(":", 1)
    else:
        alg, expected_hex = ("md5" if len(expected_checksum) == 32 else "sha256"), expected_checksum
    actual_hex = compute_file_digest(path, algorithm=alg)
    if actual_hex.lower() != expected_hex.lower():
        raise AcquisitionError(
            f"Checksum mismatch for {path.name}: expected {alg}:{expected_hex}, got {alg}:{actual_hex}"
        )
    return True


def fetch_zenodo_record_files(zenodo_api_url: str, timeout: int = 20) -> Dict[str, Any]:
    """Dynamically inspect Zenodo API metadata to discover all files, URLs, sizes, and checksums."""
    req = urllib.request.Request(zenodo_api_url, headers={"User-Agent": "OcuLens-AI-Acquirer/3.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8", errors="replace"))

    meta = payload.get("metadata", {})
    files_out: List[Dict[str, Any]] = []
    for f in payload.get("files", []):
        links = f.get("links") or {}
        url = links.get("self") or links.get("download")
        files_out.append(
            {
                "filename": f.get("key"),
                "size_bytes": int(f.get("size", 0)),
                "checksum": f.get("checksum"),
                "download_url": url,
            }
        )
    return {
        "record_id": payload.get("id"),
        "access_right": meta.get("access_right"),
        "license_id": (meta.get("license") or {}).get("id"),
        "file_count": len(files_out),
        "total_size_gb": round(sum(x["size_bytes"] for x in files_out) / (1024 ** 3), 3),
        "files": sorted(files_out, key=lambda x: str(x["filename"])),
    }


def download_file_resumable(
    url: str,
    dest: Path,
    expected_size_bytes: Optional[int] = None,
    expected_checksum: Optional[str] = None,
    chunk_bytes: int = 1024 * 1024,
    timeout: int = 60,
) -> Path:
    """
    Download a file with HTTP Range resume support via `<dest>.part`.
    Verifies final size and checksum before atomically renaming to `<dest>`.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if expected_size_bytes and dest.stat().st_size != expected_size_bytes:
            raise AcquisitionError(
                f"Existing file {dest.name} has incomplete size {dest.stat().st_size} != {expected_size_bytes}."
            )
        verify_file_checksum(dest, expected_checksum)
        return dest

    part_path = dest.with_suffix(dest.suffix + ".part")
    existing_bytes = part_path.stat().st_size if part_path.exists() else 0

    headers = {"User-Agent": "OcuLens-AI-Acquirer/3.0"}
    if existing_bytes > 0:
        headers["Range"] = f"bytes={existing_bytes}-"

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = getattr(resp, "status", 200)
        mode = "ab" if (existing_bytes > 0 and status == 206) else "wb"
        if mode == "wb":
            existing_bytes = 0
        with part_path.open(mode) as out:
            while True:
                buf = resp.read(chunk_bytes)
                if not buf:
                    break
                out.write(buf)

    final_size = part_path.stat().st_size
    if expected_size_bytes is not None and final_size != expected_size_bytes:
        raise AcquisitionError(
            f"Incomplete download for {dest.name}: got {final_size} bytes, expected {expected_size_bytes}."
        )
    verify_file_checksum(part_path, expected_checksum)
    part_path.replace(dest)
    return dest


def load_or_init_download_manifest(manifest_path: Path) -> Dict[str, Any]:
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    return {"created_utc": datetime.now(timezone.utc).isoformat(), "archives": {}}


def save_download_manifest(manifest_path: Path, data: Dict[str, Any]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    data["updated_utc"] = datetime.now(timezone.utc).isoformat()
    manifest_path.write_text(json.dumps(data, indent=2), encoding="utf-8")




def classify_zenodo_artifacts(record: Dict[str, Any]) -> Dict[str, Any]:
    """Separate downloadable ZIP archives from label CSV files in a Zenodo record."""
    zips = [f for f in record.get("files", []) if str(f.get("filename", "")).lower().endswith(".zip")]
    csvs = [f for f in record.get("files", []) if str(f.get("filename", "")).lower().endswith(".csv")]
    return {
        "record_id": record.get("record_id"),
        "archive_count": len(zips),
        "label_csv_count": len(csvs),
        "archives": zips,
        "label_csvs": csvs,
        "has_labels": len(csvs) > 0,
    }

def main() -> int:
    parser = argparse.ArgumentParser(description="OcuLens AI v3 — Resumable Multi-Archive Acquisition")
    parser.add_argument("--config", type=Path, default=Path("configs/datasets.yaml"))
    parser.add_argument("--dataset", type=str, default="justraigs")
    parser.add_argument("--download-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--shard-dir", type=Path, default=Path("data/shards"))
    parser.add_argument("--inspect-only", action="store_true", help="Inspect Zenodo API files without downloading")
    parser.add_argument("--delete-raw-after", action="store_true", help="Delete zip ONLY after verified sharding")
    args = parser.parse_args()

    registry = load_dataset_registry(args.config)
    if args.dataset not in registry["datasets"]:
        raise SystemExit(f"Unknown dataset '{args.dataset}' in {args.config}")
    ds_cfg = registry["datasets"][args.dataset]

    if args.inspect_only:
        api_url = ds_cfg.get("zenodo_api_url")
        if not api_url:
            raise SystemExit(f"Dataset '{args.dataset}' does not define a zenodo_api_url.")
        info = fetch_zenodo_record_files(api_url)
        print(json.dumps(info, indent=2))
        return 0

    if not ds_cfg.get("enabled_for_training", False):
        raise SystemExit(
            f"[BLOCKED] License/access gate is locked for '{args.dataset}' "
            f"(status={ds_cfg.get('license_status')}).\n"
            "Verify written permissions, then set enabled_for_training: true in configs/datasets.yaml."
        )

    api_url = ds_cfg.get("zenodo_api_url")
    if not api_url:
        raise SystemExit(f"Automatic Zenodo download requires zenodo_api_url for '{args.dataset}'.")

    record = fetch_zenodo_record_files(api_url)
    dl_manifest_path = args.download_dir / f"{args.dataset}_download_manifest.json"
    dl_manifest = load_or_init_download_manifest(dl_manifest_path)

    for entry in record["files"]:
        fname = entry["filename"]
        size_gb = entry["size_bytes"] / (1024 ** 3)
        check_free_disk_gb(args.download_dir, required_gb=max(2.0, size_gb + 2.0))
        dest = args.download_dir / fname
        print(f"Downloading {fname} ({size_gb:.2f} GB)...")
        download_file_resumable(
            url=entry["download_url"],
            dest=dest,
            expected_size_bytes=entry["size_bytes"],
            expected_checksum=entry["checksum"],
        )
        dl_manifest["archives"][fname] = {
            "path": str(dest),
            "size_bytes": entry["size_bytes"],
            "checksum": entry["checksum"],
            "verified": True,
        }
        save_download_manifest(dl_manifest_path, dl_manifest)
        print(f"[OK] Verified {fname}")

    print(f"[OK] Acquisition complete. Manifest saved to {dl_manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
