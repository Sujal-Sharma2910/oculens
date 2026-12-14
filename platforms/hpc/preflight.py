#!/usr/bin/env python3
"""OcuLens AI v3.3.10 — HPC Storage, Manifest & Licensing Preflight Checker."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.data.registry import load_dataset_registry, validate_experiment_config
from src.segmentation.dataset import validate_segmentation_manifest
from src.utils.hpc_env import detect_hpc_hardware, detect_hpc_scheduler, validate_hpc_storage


def run_hpc_preflight(
    dataset_id: str = "chaksu",
    task: str = "segmentation",
    registry_path: Path = Path("configs/datasets.yaml"),
    manifest_csv: Path | None = None,
    base_dir: Path | None = None,
    min_checkpoint_gb: float = 2.0,
    min_scratch_gb: float = 2.0,
    stage_archives_to_local_ssd: bool = False,
) -> dict:
    scheduler = detect_hpc_scheduler()
    hardware = detect_hpc_hardware()
    storage = validate_hpc_storage(
        min_checkpoint_gb=min_checkpoint_gb,
        min_scratch_gb=min_scratch_gb,
        stage_archives_to_local_ssd=stage_archives_to_local_ssd,
    )
    reg = load_dataset_registry(registry_path)
    validate_experiment_config(
        {"experiment_id": f"hpc_preflight_{dataset_id}", "task": task, "training_datasets": [dataset_id]},
        reg,
        enforce_license_gates=True,
        cloud_environment=False,
    )
    manifest_report = None
    if manifest_csv is not None:
        df = pd.read_csv(manifest_csv)
        manifest_report = validate_segmentation_manifest(
            df,
            base_dir=base_dir or manifest_csv.parent,
            verify_sample_decode=True,
        )
    return {
        "status": "PREFLIGHT_PASSED",
        "scheduler": scheduler,
        "hardware": hardware,
        "storage": storage,
        "licensing_gate": "CLEARED",
        "manifest_audit": manifest_report,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="OcuLens AI v3.3.10 — HPC Preflight Verification")
    parser.add_argument("--dataset-id", type=str, default="chaksu")
    parser.add_argument("--task", type=str, default="segmentation")
    parser.add_argument("--registry-path", type=Path, default=Path("configs/datasets.yaml"))
    parser.add_argument("--manifest-csv", type=Path, default=None)
    parser.add_argument("--base-dir", type=Path, default=None)
    parser.add_argument("--min-checkpoint-gb", type=float, default=2.0)
    parser.add_argument("--min-scratch-gb", type=float, default=2.0)
    parser.add_argument("--stage-archives-to-local-ssd", action="store_true")
    args = parser.parse_args(argv)
    report = run_hpc_preflight(
        dataset_id=args.dataset_id,
        task=args.task,
        registry_path=args.registry_path,
        manifest_csv=args.manifest_csv,
        base_dir=args.base_dir,
        min_checkpoint_gb=args.min_checkpoint_gb,
        min_scratch_gb=args.min_scratch_gb,
        stage_archives_to_local_ssd=args.stage_archives_to_local_ssd,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
