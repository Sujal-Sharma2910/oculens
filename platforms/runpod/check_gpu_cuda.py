#!/usr/bin/env python3
"""Verify RunPod GPU, CUDA, PyTorch, timm, and recommended hardware profile."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.hardware import detect_runtime_environment

if __name__ == "__main__":
    env = detect_runtime_environment()
    print(json.dumps(env, indent=2))
    if not env["cuda_available"]:
        print("[WARN] CUDA GPU not detected. Suitable for CPU tests only, NOT full training.", file=sys.stderr)
