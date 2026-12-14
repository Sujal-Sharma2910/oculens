#!/usr/bin/env python3
"""OcuLens AI v3.3.10 — HPC Scheduler, Hardware, GPU & Storage Environment Diagnostics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.utils.hpc_env import detect_hpc_hardware, detect_hpc_scheduler, resolve_hpc_storage_paths


def main() -> int:
    report = {
        "scheduler": detect_hpc_scheduler(),
        "hardware": detect_hpc_hardware(),
        "storage_tiers": resolve_hpc_storage_paths()["tiers"],
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
