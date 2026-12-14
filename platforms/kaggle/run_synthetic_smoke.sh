#!/usr/bin/env bash
set -euo pipefail
echo "=== OcuLens AI v3.3.3 — Kaggle Synthetic GPU Smoke Verification ==="
python3 platforms/kaggle/detect_environment.py
python3 -m unittest discover -s tests -v
echo "[OK] Kaggle synthetic test suite completed."
