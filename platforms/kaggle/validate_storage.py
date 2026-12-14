#!/usr/bin/env python3
"""Verify attached Kaggle read-only input & `/kaggle/working/oculens` 20 GB output budget."""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.kaggle_env import (
    KaggleStorageError,
    discover_attached_dataset,
    validate_kaggle_working_budget,
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate Kaggle read-only input & 20 GB working cap")
    parser.add_argument("--input-dir", type=Path, default=Path(os.environ.get("OCULENS_KAGGLE_INPUT_DIR", "/kaggle/input")))
    parser.add_argument("--working-dir", type=Path, default=Path(os.environ.get("OCULENS_KAGGLE_WORKING_DIR", "/kaggle/working/oculens")))
    parser.add_argument("--estimated-ckpt-gb", type=float, default=0.35)
    parser.add_argument("--skip-input-check", action="store_true", help="For synthetic smoke runs without attached dataset")
    args = parser.parse_args()
    try:
        out = {
            "working_budget": validate_kaggle_working_budget(args.working_dir, estimated_checkpoint_gb=args.estimated_ckpt_gb),
        }
        if not args.skip_input_check:
            out["attached_input"] = discover_attached_dataset(args.input_dir)
        print(json.dumps(out, indent=2))
    except KaggleStorageError as exc:
        print(f"[BLOCKED] {exc}", file=sys.stderr)
        sys.exit(2)
