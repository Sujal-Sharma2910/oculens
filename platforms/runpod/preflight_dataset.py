#!/usr/bin/env python3
"""Run non-destructive Zenodo preflight + metadata-driven RunPod storage sizing."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.preflight_justraigs import run_preflight
from src.utils.storage import estimate_dataset_storage_requirements, resolve_storage_layout

if __name__ == "__main__":
    layout = resolve_storage_layout()
    out_dir = layout.reports if layout.root.exists() else Path("reports")
    rep = run_preflight(Path("configs/datasets.yaml"), out_dir)
    est = estimate_dataset_storage_requirements(
        archive_size_gb=54.2,
        num_images=101442,
        measured_kb_per_processed_image=rep["storage_feasibility"]["measured_kb_per_512px_jpeg_q95"],
    )
    print(json.dumps({"preflight_status": rep["zenodo_live_audit"]["status"], "storage_estimate": est}, indent=2))
