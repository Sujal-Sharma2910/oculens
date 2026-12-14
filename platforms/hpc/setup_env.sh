#!/usr/bin/env bash
set -euo pipefail

# OcuLens AI v3.3.10 — Non-Root, No-Docker HPC Dependency Setup Helper
# Inspects the active Python/Conda/venv/module environment and installs ONLY missing
# compatible packages without overwriting HPC-provided PyTorch or CUDA modules.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${OCULENS_PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

echo "=== OcuLens AI v3.3.10 — HPC Environment Inspection ==="
echo "Python: $(command -v python3) ($(python3 --version))"
python3 "${PROJECT_ROOT}/platforms/hpc/detect_environment.py"

MISSING_PKGS="$(python3 - << 'PY'
import importlib
req = [
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("pandas", "pandas"),
    ("cv2", "opencv-python-headless"),
    ("PIL", "Pillow"),
    ("matplotlib", "matplotlib"),
    ("yaml", "PyYAML"),
]
missing = []
for mod, pip_name in req:
    try:
        importlib.import_module(mod)
    except ImportError:
        missing.append(pip_name)
print(" ".join(missing))
PY
)"

if [[ -z "${MISSING_PKGS}" ]]; then
  echo "[OK] All non-PyTorch core dependencies are already installed."
else
  echo "[INFO] Installing missing compatible packages with --user / active env (PyTorch/CUDA untouched): ${MISSING_PKGS}"
  if [[ -n "${VIRTUAL_ENV:-}" || -n "${CONDA_PREFIX:-}" ]]; then
    python3 -m pip install --no-deps ${MISSING_PKGS} || python3 -m pip install ${MISSING_PKGS}
  else
    python3 -m pip install --user ${MISSING_PKGS}
  fi
fi

python3 - << 'PY'
try:
    import torch
    print(f"[OK] Existing PyTorch preserved: torch=={torch.__version__}, cuda_available={torch.cuda.is_available()}, cuda={torch.version.cuda}")
except ImportError:
    print("[ACTION REQUIRED] PyTorch is not installed in this environment.")
    print("  Load your HPC PyTorch/CUDA module (e.g., `module load pytorch` or `module load cuda`) OR install")
    print("  a PyTorch wheel matching your cluster driver inside your Conda/venv environment.")
PY
