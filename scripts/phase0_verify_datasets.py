#!/usr/bin/env python3
"""
OcuLens AI — Phase 0: Environment, License, Metadata & Leakage Verification Tool.

Purpose:
  1. Audit Colab / local compute environment (GPU VRAM, RAM, free disk) against
     JustRAIGS raw (~54.2 GB) vs sharded resized cache (~6-8 GB) requirements.
  2. Query live official APIs (Zenodo, GitHub, Figshare) to verify current
     dataset accessibility, file sizes, and license metadata (e.g., JustRAIGS
     CC BY-NC-SA vs CC BY-NC-ND 4.0 conflict).
  3. Inspect locally downloaded CSV/metadata files WITHOUT assuming column names
     to verify whether Patient ID, Eye ID, Fellow Eye ID, Site ID, or Camera ID
     exist, and check class balance + missingness.
  4. Audit exact duplicates (SHA-256) and near-duplicates (64-bit dHash) across
     image directories to flag intra- and cross-dataset leakage before training.

Usage:
  # 1) Verify script end-to-end with synthetic mock data (no downloads required):
  python3 phase0_verify_datasets.py --config datasets.yaml --self-test

  # 2) Run live API & environment verification in Google Colab:
  python3 phase0_verify_datasets.py --config datasets.yaml --check-remote

  # 3) Inspect downloaded CSV metadata and image folders (offline-safe):
  python3 phase0_verify_datasets.py --config datasets.yaml \
      --inspect-csv justraigs:/content/data/JustRAIGS_Train_labels.csv \
      --scan-images justraigs:/content/data/justraigs_sample \
      --scan-images papila:/content/data/papila/FundusImages \
      --output-dir ./phase0_reports
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import yaml
except ImportError:
    yaml = None

try:
    from PIL import Image
except ImportError:
    Image = None


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
ID_KEYWORDS = ("patient", "subject", "eye", "fellow", "site", "center", "hospital", "camera", "device", "laterality")
LABEL_KEYWORDS = ("label", "glaucoma", "class", "diagnosis", "final", "target", "rg", "referable")


def load_yaml_config(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    if yaml is None:
        raise RuntimeError("PyYAML is required. Install with: pip install pyyaml")
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def inspect_environment(thresholds: Dict[str, float], disk_path: str = ".") -> Dict[str, Any]:
    """Check Python, CPU, RAM, GPU, and disk capacity."""
    usage = shutil.disk_usage(disk_path)
    free_gb = round(usage.free / (1024 ** 3), 2)
    total_gb = round(usage.total / (1024 ** 3), 2)

    ram_gb: Optional[float] = None
    try:
        if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names:
            ram_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
            ram_gb = round(ram_bytes / (1024 ** 3), 2)
    except (ValueError, OSError):
        ram_gb = None

    gpu_info: Dict[str, Any] = {"available": False, "device_name": None, "vram_gb": None}
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gpu_info = {
                "available": True,
                "device_name": props.name,
                "vram_gb": round(props.total_memory / (1024 ** 3), 2),
                "cuda_version": torch.version.cuda,
            }
    except Exception:
        gpu_info["note"] = "PyTorch not installed or CUDA unavailable in this environment."

    min_raw = float(thresholds.get("min_free_disk_gb_raw_justraigs", 120.0))
    min_sharded = float(thresholds.get("min_free_disk_gb_sharded_cache", 20.0))

    if free_gb >= min_raw:
        storage_rec = "RAW_LOCAL_OK: Sufficient free disk for raw JustRAIGS archives + extraction."
    elif free_gb >= min_sharded:
        storage_rec = (
            "USE_SHARDED_STREAMING: Insufficient disk for full 54.2 GB raw extraction. "
            "Download one JustRAIGS zip at a time, resize to 512x512 RGB shards (~6-8 GB total), "
            "verify checksums, and delete each raw zip immediately."
        )
    else:
        storage_rec = (
            "DISK_CRITICAL: Less than 20 GB free. Mount expanded cloud storage or run on a "
            "higher-disk Colab runtime before acquiring JustRAIGS."
        )

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "os": f"{platform.system()} {platform.release()}",
        "cpu_count": os.cpu_count(),
        "ram_gb": ram_gb,
        "disk_path": str(Path(disk_path).resolve()),
        "disk_total_gb": total_gb,
        "disk_free_gb": free_gb,
        "gpu": gpu_info,
        "storage_recommendation": storage_rec,
    }


def fetch_json(url: str, timeout: int = 15) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    req = urllib.request.Request(url, headers={"User-Agent": "OcuLens-AI-Phase0-Auditor/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
            return data, None
    except urllib.error.HTTPError as exc:
        return None, f"HTTP {exc.code}: {exc.reason}"
    except Exception as exc:
        return None, str(exc)


def check_remote_records(datasets_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Query Zenodo, GitHub, and Figshare APIs to verify live access & license metadata."""
    results: Dict[str, Any] = {}
    for name, cfg in datasets_cfg.items():
        entry: Dict[str, Any] = {
            "role": cfg.get("role"),
            "configured_license_status": cfg.get("license_status"),
            "remote_check": "skipped_no_api_url",
        }
        if "zenodo_api_url" in cfg:
            data, err = fetch_json(cfg["zenodo_api_url"])
            if err:
                entry["remote_check"] = f"error: {err}"
            else:
                meta = data.get("metadata", {})
                files = data.get("files", [])
                total_gb = round(sum(f.get("size", 0) for f in files) / (1024 ** 3), 2)
                entry["remote_check"] = "ok"
                entry["live_access_right"] = meta.get("access_right")
                entry["live_license_id"] = (meta.get("license") or {}).get("id")
                entry["live_file_count"] = len(files)
                entry["live_total_size_gb"] = total_gb
                entry["live_filenames"] = [f.get("key") for f in files[:15]]
        elif "github_api_url" in cfg:
            data, err = fetch_json(cfg["github_api_url"])
            if err:
                entry["remote_check"] = f"error: {err}"
            else:
                entry["remote_check"] = "ok"
                entry["live_repo_full_name"] = data.get("full_name")
                entry["live_license"] = (data.get("license") or {}).get("spdx_id")
                entry["live_pushed_at"] = data.get("pushed_at")
        elif "figshare_api_url" in cfg:
            data, err = fetch_json(cfg["figshare_api_url"])
            if err:
                entry["remote_check"] = f"error: {err}"
            else:
                entry["remote_check"] = "ok"
                entry["live_title"] = data.get("title")
                entry["live_license"] = (data.get("license") or {}).get("name")
                entry["live_file_count"] = len(data.get("files", []))
        results[name] = entry
    return results


def inspect_csv_metadata(dataset_name: str, csv_path: Path) -> Dict[str, Any]:
    """Inspect an actual metadata CSV without assuming column names."""
    if not csv_path.exists():
        return {"dataset": dataset_name, "path": str(csv_path), "status": "not_found"}

    with csv_path.open("r", encoding="utf-8-sig", errors="replace") as fh:
        sample = fh.read(4096)
        fh.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        reader = csv.DictReader(fh, dialect=dialect)
        columns = list(reader.fieldnames or [])
        row_count = 0
        missing_counts: Counter = Counter()
        candidate_id_cols = [c for c in columns if any(k in c.lower() for k in ID_KEYWORDS)]
        candidate_label_cols = [c for c in columns if any(k in c.lower() for k in LABEL_KEYWORDS)]

        unique_trackers: Dict[str, set] = {c: set() for c in candidate_id_cols}
        label_dists: Dict[str, Counter] = {c: Counter() for c in candidate_label_cols}

        for row in reader:
            row_count += 1
            for col in columns:
                val = (row.get(col) or "").strip()
                if val == "" or val.lower() in {"na", "nan", "none", "null"}:
                    missing_counts[col] += 1
                else:
                    if col in unique_trackers and len(unique_trackers[col]) < 200000:
                        unique_trackers[col].add(val)
                    if col in label_dists and len(label_dists[col]) < 50:
                        label_dists[col][val] += 1

    return {
        "dataset": dataset_name,
        "path": str(csv_path),
        "status": "ok",
        "delimiter": repr(dialect.delimiter),
        "row_count": row_count,
        "column_count": len(columns),
        "columns": columns,
        "candidate_id_columns": {
            col: {"unique_non_null": len(vals), "missing": missing_counts[col]}
            for col, vals in unique_trackers.items()
        },
        "candidate_label_columns": {
            col: dict(dist.most_common(10)) for col, dist in label_dists.items()
        },
        "columns_with_missing_values": {
            col: cnt for col, cnt in missing_counts.items() if cnt > 0
        },
        "patient_id_warning": (
            "No explicit patient/subject ID column detected — do NOT claim patient-disjoint "
            "splits without fellow-eye grouping or perceptual-hash clustering."
            if not any("patient" in c.lower() or "subject" in c.lower() for c in candidate_id_cols)
            else "Candidate patient/subject identifier column detected; verify uniqueness before splitting."
        ),
    }


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash64(img: "Image.Image") -> str:
    """Compute a 64-bit difference hash (dHash) for near-duplicate screening."""
    gray = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    pixels = list(gray.getdata())
    bits = 0
    for row in range(8):
        offset = row * 9
        for col in range(8):
            bits = (bits << 1) | (1 if pixels[offset + col] > pixels[offset + col + 1] else 0)
    return f"{bits:016x}"


def scan_image_directories(dir_specs: List[Tuple[str, Path]], max_images: int = 5000) -> Dict[str, Any]:
    """Verify image readability, dimensions, exact SHA-256 duplicates, and dHash near-duplicates."""
    if Image is None:
        return {"status": "error", "message": "Pillow is required. Install with: pip install pillow"}

    sha_index: Dict[str, List[str]] = defaultdict(list)
    dhash_index: Dict[str, List[str]] = defaultdict(list)
    per_dataset: Dict[str, Any] = {}

    for ds_name, root in dir_specs:
        if not root.exists():
            per_dataset[ds_name] = {"status": "not_found", "path": str(root)}
            continue
        files = sorted(
            p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        sampled = files[:max_images]
        corrupted: List[str] = []
        formats: Counter = Counter()
        modes: Counter = Counter()
        sizes: Counter = Counter()

        for fp in sampled:
            tag = f"{ds_name}:{fp.relative_to(root)}"
            sha = compute_sha256(fp)
            sha_index[sha].append(tag)
            try:
                with Image.open(fp) as im:
                    im.load()
                    formats[im.format or fp.suffix.lower()] += 1
                    modes[im.mode] += 1
                    sizes[f"{im.width}x{im.height}"] += 1
                    dh = compute_dhash64(im)
                    dhash_index[dh].append(tag)
            except Exception as exc:
                corrupted.append(f"{tag} ({exc})")

        per_dataset[ds_name] = {
            "status": "ok",
            "path": str(root),
            "total_files_found": len(files),
            "files_audited": len(sampled),
            "corrupted_count": len(corrupted),
            "corrupted_examples": corrupted[:10],
            "formats": dict(formats),
            "color_modes": dict(modes),
            "top_dimensions": dict(sizes.most_common(5)),
        }

    exact_dups = {k: v for k, v in sha_index.items() if len(v) > 1}
    near_dups = {k: v for k, v in dhash_index.items() if len(v) > 1}
    cross_ds_exact = {
        k: v for k, v in exact_dups.items() if len({item.split(":", 1)[0] for item in v}) > 1
    }
    cross_ds_near = {
        k: v for k, v in near_dups.items() if len({item.split(":", 1)[0] for item in v}) > 1
    }

    return {
        "status": "ok",
        "per_dataset": per_dataset,
        "exact_duplicate_groups": len(exact_dups),
        "near_duplicate_dhash_groups": len(near_dups),
        "cross_dataset_exact_duplicates": cross_ds_exact,
        "cross_dataset_near_duplicates": cross_ds_near,
    }


def run_self_test(config: Dict[str, Any]) -> Dict[str, Any]:
    """Validate CSV inspection, corrupted-file detection, and duplicate auditing on synthetic data."""
    if Image is None:
        raise RuntimeError("Pillow is required for --self-test")

    with tempfile.TemporaryDirectory(prefix="oculens_phase0_selftest_") as tmp:
        tmp_path = Path(tmp)
        csv_path = tmp_path / "mock_justraigs_labels.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["Eye ID", "Fellow Eye ID", "Final Label", "ANRS", "ANRI"])
            writer.writerow(["TRAIN000001", "TRAIN000002", "NRG", "0", "0"])
            writer.writerow(["TRAIN000002", "TRAIN000001", "RG", "1", "0"])
            writer.writerow(["TRAIN000003", "", "NRG", "0", "0"])

        ds_a = tmp_path / "mock_train"
        ds_b = tmp_path / "mock_ext"
        ds_a.mkdir()
        ds_b.mkdir()

        # Create one valid image, one exact duplicate across datasets, and one corrupted file
        img = Image.new("RGB", (256, 256), color=(140, 60, 40))
        img.save(ds_a / "eye_001.jpg", format="JPEG", quality=92)
        shutil.copy2(ds_a / "eye_001.jpg", ds_b / "leaked_001.jpg")
        (ds_a / "corrupted_002.jpg").write_bytes(b"not-a-valid-jpeg")

        csv_audit = inspect_csv_metadata("mock_justraigs", csv_path)
        img_audit = scan_image_directories([("mock_train", ds_a), ("mock_ext", ds_b)])

        assert csv_audit["row_count"] == 3, "Expected 3 CSV rows"
        assert img_audit["per_dataset"]["mock_train"]["corrupted_count"] == 1, "Expected 1 corrupted file"
        assert len(img_audit["cross_dataset_exact_duplicates"]) == 1, "Expected 1 cross-dataset duplicate"

        return {
            "self_test_passed": True,
            "environment": inspect_environment(config.get("hardware_thresholds", {})),
            "mock_csv_audit": csv_audit,
            "mock_image_audit": img_audit,
        }


def parse_named_paths(items: List[str]) -> List[Tuple[str, Path]]:
    parsed: List[Tuple[str, Path]] = []
    for item in items:
        if ":" not in item:
            raise ValueError(f"Expected 'dataset_name:/path/to/target', got: {item}")
        name, raw_path = item.split(":", 1)
        parsed.append((name.strip(), Path(raw_path.strip())))
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(description="OcuLens AI — Phase 0 Dataset & Environment Auditor")
    parser.add_argument("--config", type=Path, default=Path("datasets.yaml"), help="Path to datasets.yaml")
    parser.add_argument("--check-remote", action="store_true", help="Query live Zenodo/GitHub/Figshare APIs")
    parser.add_argument("--inspect-csv", action="append", default=[], help="Format: name:/path/to/labels.csv")
    parser.add_argument("--scan-images", action="append", default=[], help="Format: name:/path/to/images_dir")
    parser.add_argument("--max-images", type=int, default=5000, help="Max images per directory to audit")
    parser.add_argument("--output-dir", type=Path, default=Path("phase0_reports"), help="Report output folder")
    parser.add_argument("--self-test", action="store_true", help="Run built-in verification test on mock data")
    args = parser.parse_args()

    config = load_yaml_config(args.config)

    if args.self_test:
        report = run_self_test(config)
        print(json.dumps(report, indent=2))
        print("\n[OK] Phase 0 self-test passed: environment, CSV schema, corruption, and leakage checks verified.")
        return 0

    report: Dict[str, Any] = {
        "project": config.get("project", {}),
        "environment": inspect_environment(config.get("hardware_thresholds", {})),
        "license_gate_summary": {
            ds: {
                "role": cfg.get("role"),
                "enabled_for_training": cfg.get("enabled_for_training"),
                "license_status": cfg.get("license_status"),
            }
            for ds, cfg in config.get("datasets", {}).items()
        },
    }

    if args.check_remote:
        report["remote_api_audit"] = check_remote_records(config.get("datasets", {}))
    if args.inspect_csv:
        report["csv_audits"] = [
            inspect_csv_metadata(name, p) for name, p in parse_named_paths(args.inspect_csv)
        ]
    if args.scan_images:
        report["image_audits"] = scan_image_directories(
            parse_named_paths(args.scan_images), max_images=args.max_images
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.output_dir / "phase0_audit_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[OK] Saved Phase 0 audit report to {out_json}")
    print(f"     Storage advice: {report['environment']['storage_recommendation']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())