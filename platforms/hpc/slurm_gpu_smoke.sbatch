#!/usr/bin/env bash
# =============================================================================
# OcuLens AI v3.3.10 — Short Slurm GPU Smoke Test Template
# Replace <YOUR_PARTITION> and <YOUR_ACCOUNT> with your institutional values.
# =============================================================================
#SBATCH --job-name=oculens-gpu-smoke
#SBATCH --partition=<YOUR_PARTITION>
#SBATCH --account=<YOUR_ACCOUNT>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail
export OCULENS_PROJECT_ROOT="${OCULENS_PROJECT_ROOT:-${SLURM_SUBMIT_DIR}}"
export PYTHONPATH="${OCULENS_PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
cd "${OCULENS_PROJECT_ROOT}"

python3 platforms/hpc/detect_environment.py
python3 platforms/hpc/gpu_smoke.py --output-json "${OCULENS_REPORT_DIR:-reports}/hpc_gpu_smoke_result.json"
