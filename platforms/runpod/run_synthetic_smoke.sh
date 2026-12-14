#!/usr/bin/env bash
set -euo pipefail
echo "=== OcuLens AI v3.3.2 — RunPod Synthetic Smoke Launcher ==="
python3 platforms/runpod/check_gpu_cuda.py
python3 -m unittest discover -s tests -v
echo "[OK] Synthetic smoke suite completed."
