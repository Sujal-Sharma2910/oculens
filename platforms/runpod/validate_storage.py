#!/usr/bin/env python3
"""Verify RunPod persistent Network Volume mount, free capacity, and read/write sentinel."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.storage import PersistentStorageError, resolve_storage_layout, verify_persistent_storage

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify RunPod persistent Network Volume")
    parser.add_argument("--min-free-gb", type=float, default=20.0)
    parser.add_argument("--allow-non-mount", action="store_true", help="ONLY for local/synthetic dry runs")
    args = parser.parse_args()
    layout = resolve_storage_layout()
    try:
        res = verify_persistent_storage(
            layout,
            min_free_gb=args.min_free_gb,
            require_separate_mount=not args.allow_non_mount,
        )
        print(json.dumps(res, indent=2))
    except PersistentStorageError as exc:
        print(f"[BLOCKED] {exc}", file=sys.stderr)
        sys.exit(2)
