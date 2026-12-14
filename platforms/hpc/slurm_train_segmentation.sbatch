#!/usr/bin/env bash
# =============================================================================
# OcuLens AI v3.3.10 — Configurable Slurm Training Job Template (Chákṣu U-Net)
# Replace <YOUR_PARTITION> and <YOUR_ACCOUNT> with your institutional values.
# =============================================================================
#SBATCH --job-name=oculens-chaksu-seg
#SBATCH --partition=<YOUR_PARTITION>
#SBATCH --account=<YOUR_ACCOUNT>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --signal=USR1@300
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail

# 1. Load your cluster modules or activate your Conda/venv environment:
# module load cuda
# source "${HOME}/miniconda3/etc/profile.d/conda.sh" && conda activate oculens-hpc

# 2. Configure persistent storage paths (NEVER put OCULENS_CHECKPOINT_DIR in $SLURM_TMPDIR):
export OCULENS_PROJECT_ROOT="${OCULENS_PROJECT_ROOT:-${SLURM_SUBMIT_DIR}}"
export OCULENS_DATA_ROOT="${OCULENS_DATA_ROOT:-<YOUR_CHAKSU_ZIP_DIR>}"
export OCULENS_SCRATCH_ROOT="${OCULENS_SCRATCH_ROOT:-<YOUR_PERSISTENT_SCRATCH_DIR>}"
export OCULENS_CHECKPOINT_DIR="${OCULENS_CHECKPOINT_DIR:-${OCULENS_SCRATCH_ROOT}/oculens/checkpoints}"
export OCULENS_LOG_DIR="${OCULENS_LOG_DIR:-${OCULENS_SCRATCH_ROOT}/oculens/logs}"
export OCULENS_REPORT_DIR="${OCULENS_REPORT_DIR:-${OCULENS_SCRATCH_ROOT}/oculens/reports}"
export PYTHONPATH="${OCULENS_PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

MANIFEST_CSV="${OCULENS_MANIFEST_CSV:-${OCULENS_SCRATCH_ROOT}/oculens/manifests/chaksu_train_val.csv}"
LATEST_CKPT="${OCULENS_CHECKPOINT_DIR}/od_oc_unet_chaksu_latest.pt"

RESUME_ARGS=()
if [[ -f "${LATEST_CKPT}" ]]; then
  echo "[INFO] Auto-resuming from existing persistent checkpoint: ${LATEST_CKPT}"
  RESUME_ARGS=(--resume-from "${LATEST_CKPT}")
fi

# Run via srun so Slurm delivers --signal=USR1@300 directly to the Python process
srun bash "${OCULENS_PROJECT_ROOT}/platforms/hpc/run_training.sh" \
  --dataset-id chaksu \
  --manifest-csv "${MANIFEST_CSV}" \
  --base-dir "${OCULENS_DATA_ROOT}" \
  --image-size 256 \
  --epochs 25 \
  --batch-size 8 \
  --lr 0.001 \
  --num-workers 4 \
  "${RESUME_ARGS[@]}"
