#!/usr/bin/env bash
set -euo pipefail
CONFIG="${1:-configs/train_baseline.yaml}"
echo "=== OcuLens AI v3.3.2 — RunPod Persistent Training Launcher ==="
python3 platforms/runpod/check_gpu_cuda.py
python3 platforms/runpod/validate_storage.py --min-free-gb 25.0
python3 src/training/train.py --config "$CONFIG" --auto-resume
