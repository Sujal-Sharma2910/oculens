#!/usr/bin/env python3
"""
OcuLens AI v3.2 — Non-Destructive JustRAIGS Pre-Acquisition Preflight Tool (Reqs 5, 6, 7).

Inspects the official Zenodo record (https://zenodo.org/records/10035093) WITHOUT
downloading the 54.2 GB archive, verifies licensing hard gates, benchmarks local
storage feasibility on representative synthetic/real images, and generates:
  - reports/justraigs_preflight.json
  - reports/justraigs_preflight.md
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.phase1_acquire_and_shard import classify_zenodo_artifacts, fetch_zenodo_record_files
from src.data.registry import load_dataset_registry


def parse_zenodo_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Parse raw Zenodo API JSON into normalized file & license metadata."""
    meta = payload.get("metadata", {})
    files_out: List[Dict[str, Any]] = []
    for f in payload.get("files", []):
        links = f.get("links") or {}
        files_out.append(
            {
                "filename": f.get("key"),
                "size_bytes": int(f.get("size", 0)),
                "size_gb": round(int(f.get("size", 0)) / (1024 ** 3), 3),
                "checksum": f.get("checksum"),
                "download_url": links.get("self") or links.get("download"),
            }
        )
    files_sorted = sorted(files_out, key=lambda x: str(x["filename"]))
    record = {
        "record_id": payload.get("id"),
        "access_right": meta.get("access_right"),
        "license_id": (meta.get("license") or {}).get("id"),
        "file_count": len(files_sorted),
        "total_size_gb": round(sum(x["size_bytes"] for x in files_sorted) / (1024 ** 3), 3),
        "files": files_sorted,
    }
    classified = classify_zenodo_artifacts(record)
    return {
        **record,
        "archive_count": classified["archive_count"],
        "label_csv_count": classified["label_csv_count"],
        "archives": classified["archives"],
        "label_csvs": classified["label_csvs"],
        "has_expected_seven_file_layout": (classified["archive_count"] == 6 and classified["label_csv_count"] >= 1),
    }


def benchmark_storage_feasibility(
    disk_path: Path,
    total_compressed_gb: float = 54.2,
    largest_single_archive_gb: float = 10.0,
    expected_images: int = 101442,
    representative_rgb: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Non-destructive disk & sharded-size projection benchmarked on representative images
    rather than relying blindly on rough estimates.
    """
    usage = shutil.disk_usage(disk_path)
    free_gb = round(usage.free / (1024 ** 3), 2)
    total_gb = round(usage.total / (1024 ** 3), 2)

    if representative_rgb is None:
        rng = np.random.default_rng(42)
        representative_rgb = rng.integers(20, 210, size=(512, 512, 3), dtype=np.uint8)
        sample_note = "Synthetic 512x512 high-entropy RGB benchmark (upper-bound JPEG size; re-run with real fundus image for exact ratio)."
    else:
        sample_note = "Measured directly on supplied representative fundus image."

    buf = io.BytesIO()
    Image.fromarray(representative_rgb).save(buf, format="JPEG", quality=95, subsampling=0)
    kb_per_img = len(buf.getvalue()) / 1024.0
    est_shards_gb = round((kb_per_img * expected_images) / (1024 ** 2), 2)
    est_manifest_gb = round((500 * expected_images) / (1024 ** 3), 3)  # ~500 B per JSONL line
    est_ckpt_gb = 1.5  # 3-4 checkpoints
    temp_work_gb = round(largest_single_archive_gb * 2.2, 2)  # 1 zip + streaming headroom
    min_sequential_gb = round(est_shards_gb + est_manifest_gb + est_ckpt_gb + temp_work_gb, 2)

    return {
        "disk_path": str(disk_path.resolve()),
        "disk_total_gb": total_gb,
        "disk_free_gb": free_gb,
        "benchmark_sample_note": sample_note,
        "measured_kb_per_512px_jpeg_q95": round(kb_per_img, 2),
        "projected_tar_shards_gb": est_shards_gb,
        "projected_manifest_gb": est_manifest_gb,
        "projected_checkpoints_gb": est_ckpt_gb,
        "projected_sequential_temp_gb": temp_work_gb,
        "min_required_sequential_gb": min_sequential_gb,
        "sequential_processing_feasible": free_gb >= min_sequential_gb,
        "full_simultaneous_extract_feasible": free_gb >= (total_compressed_gb * 2.2),
        "raw_archive_deletion_policy": "NEVER automatic; requires explicit user confirmation after full verification.",
    }


def render_preflight_markdown(report: Dict[str, Any]) -> str:
    live = report["zenodo_live_audit"]
    lic = report["licensing_gate"]
    st = report["storage_feasibility"]
    lines = [
        "# OcuLens AI v3.2 — JustRAIGS Pre-Acquisition Preflight Report",
        "",
        f"- **Generated (UTC):** {report['timestamp_utc']}",
        f"- **Official Record:** {report['official_record_url']}",
        f"- **Live Zenodo API Status:** `{live['status']}`",
        "",
        "## 1. Licensing Hard Gate",
        f"- **Training Enabled:** `{lic['enabled_for_training']}`",
        f"- **License Status:** `{lic['license_status']}`",
        f"- **Written Permission Obtained:** `{lic['license_clarification'].get('written_permission_obtained')}`",
        f"- **Verification Date:** `{lic['license_clarification'].get('verification_date')}`",
        f"- **Action Required:** {lic['gate_message']}",
        "",
        "## 2. Live Zenodo Metadata Audit",
    ]
    if live["status"] == "verified_live":
        d = live["data"]
        lines.extend(
            [
                f"- **Record ID:** `{d['record_id']}`",
                f"- **Access Right:** `{d['access_right']}` | **Zenodo Rights License ID:** `{d['license_id']}`",
                f"- **Files Discovered:** {d['file_count']} ({d['archive_count']} ZIP archives, {d['label_csv_count']} CSV files)",
                f"- **Total Compressed Size:** {d['total_size_gb']} GB",
                f"- **7-File Layout Verified (6 ZIPs + >=1 CSV):** `{d['has_expected_seven_file_layout']}`",
            ]
        )
    else:
        lines.append(
            f"- **Pending Live Colab Execution:** `{live.get('error')}` — Run `python3 scripts/preflight_justraigs.py` in Google Colab with internet enabled to capture live checksums and URLs."
        )

    lines.extend(
        [
            "",
            "## 3. Non-Destructive Storage Feasibility",
            f"- **Free Disk:** {st['disk_free_gb']} GB / {st['disk_total_gb']} GB",
            f"- **Measured 512px Q95 JPEG Size:** {st['measured_kb_per_512px_jpeg_q95']} KB/image ({st['benchmark_sample_note']})",
            f"- **Projected 101,442-Image TAR Shards:** ~{st['projected_tar_shards_gb']} GB",
            f"- **Projected Minimum Sequential Space:** {st['min_required_sequential_gb']} GB",
            f"- **Sequential Processing Feasible Here:** `{st['sequential_processing_feasible']}`",
            f"- **Raw Archive Policy:** {st['raw_archive_deletion_policy']}",
        ]
    )
    return "\n".join(lines) + "\n"


def run_preflight(
    config_path: Path = Path("configs/datasets.yaml"),
    output_dir: Path = Path("reports"),
    mock_zenodo_json: Optional[Path] = None,
    disk_path: Path = Path("."),
) -> Dict[str, Any]:
    reg = load_dataset_registry(config_path)
    jcfg = reg["datasets"]["justraigs"]
    api_url = jcfg["zenodo_api_url"]

    live_audit: Dict[str, Any]
    total_gb = float(jcfg.get("download_size_gb", 54.2))
    largest_gb = 10.0

    if mock_zenodo_json is not None:
        raw_payload = json.loads(mock_zenodo_json.read_text(encoding="utf-8"))
        parsed = parse_zenodo_payload(raw_payload)
        live_audit = {"status": "verified_mock_fixture", "data": parsed}
        total_gb = parsed["total_size_gb"] or total_gb
        if parsed["archives"]:
            largest_gb = max(a["size_gb"] for a in parsed["archives"])
    else:
        try:
            import urllib.request
            req = urllib.request.Request(api_url, headers={"User-Agent": "OcuLens-AI-Preflight/3.2"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                raw_payload = json.loads(resp.read().decode("utf-8", errors="replace"))
            parsed = parse_zenodo_payload(raw_payload)
            live_audit = {"status": "verified_live", "data": parsed}
            total_gb = parsed["total_size_gb"] or total_gb
            if parsed["archives"]:
                largest_gb = max(a["size_gb"] for a in parsed["archives"])
        except Exception as exc:
            live_audit = {
                "status": "unavailable_offline_or_network_error",
                "error": str(exc),
                "note": "Re-run in Google Colab with internet access to verify live Zenodo archives and checksums.",
            }

    storage = benchmark_storage_feasibility(
        disk_path=disk_path,
        total_compressed_gb=total_gb,
        largest_single_archive_gb=largest_gb,
        expected_images=int(jcfg.get("expected_images", 101442)),
    )

    lic_clar = jcfg.get("license_clarification", {})
    gate_open = bool(jcfg.get("enabled_for_training", False)) and bool(lic_clar.get("written_permission_obtained", False))
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "official_record_url": jcfg["official_record_url"],
        "zenodo_api_url": api_url,
        "licensing_gate": {
            "enabled_for_training": bool(jcfg.get("enabled_for_training", False)),
            "license_status": jcfg.get("license_status"),
            "license_clarification": lic_clar,
            "acquisition_authorized": gate_open,
            "gate_message": (
                "LOCKED: Obtain written clarification on CC BY-NC-SA vs CC BY-NC-ND 4.0 and record "
                "written_permission_obtained: true + verification_date in configs/datasets.yaml."
                if not gate_open
                else "AUTHORIZED: Written permission recorded."
            ),
        },
        "zenodo_live_audit": live_audit,
        "storage_feasibility": storage,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "justraigs_preflight.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output_dir / "justraigs_preflight.md").write_text(render_preflight_markdown(report), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="OcuLens AI v3.2 — JustRAIGS Preflight Inspector")
    parser.add_argument("--config", type=Path, default=Path("configs/datasets.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    parser.add_argument("--mock-zenodo-json", type=Path, default=None)
    args = parser.parse_args()
    rep = run_preflight(args.config, args.output_dir, args.mock_zenodo_json)
    print(f"[OK] Wrote {args.output_dir / 'justraigs_preflight.json'} and .md")
    print(f"     Live Zenodo status : {rep['zenodo_live_audit']['status']}")
    print(f"     Acquisition gate   : {rep['licensing_gate']['acquisition_authorized']}")
    print(f"     Sequential storage : {rep['storage_feasibility']['sequential_processing_feasible']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
