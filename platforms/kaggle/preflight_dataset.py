#!/usr/bin/env python3
"""Non-destructive Kaggle preflight: verifies direct input streaming (zero 52 GB copy) & license gates."""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.registry import load_dataset_registry
from src.utils.kaggle_env import discover_attached_dataset, validate_kaggle_working_budget

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OcuLens AI — Kaggle Dataset Preflight")
    parser.add_argument("--input-dir", type=Path, default=Path(os.environ.get("OCULENS_KAGGLE_INPUT_DIR", "/kaggle/input")))
    parser.add_argument("--working-dir", type=Path, default=Path(os.environ.get("OCULENS_KAGGLE_WORKING_DIR", "/kaggle/working/oculens")))
    parser.add_argument("--config", type=Path, default=Path("configs/datasets.yaml"))
    args = parser.parse_args()

    reg = load_dataset_registry(args.config)
    jcfg = reg["datasets"]["justraigs"]
    report = {
        "attached_input": discover_attached_dataset(args.input_dir),
        "working_budget": validate_kaggle_working_budget(args.working_dir),
        "justraigs_license_gate_open": bool(jcfg.get("enabled_for_training", False)),
        "brset_license_gate_open": bool(reg["datasets"]["brset"].get("enabled_for_training", False)),
        "zero_copy_streaming_policy": "Stream TAR shards/images directly from read-only /kaggle/input; NEVER copy 52 GB into /kaggle/working.",
    }
    print(json.dumps(report, indent=2))
