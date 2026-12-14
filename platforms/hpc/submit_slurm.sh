#!/usr/bin/env bash
set -euo pipefail

# OcuLens AI v3.3.10 — Safe Slurm Submission Wrapper (supports --dry-run)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${PBS_JOBID:-}" || "${OCULENS_HPC_SCHEDULER:-}" == "pbs" ]]; then
  echo "[BLOCKED] This environment is configured for PBS. On MANIT, use submit_setup_and_download.sh, submit_gpu_smoke.sh, or submit_training.sh." >&2
  exit 2
fi
TEMPLATE="${SCRIPT_DIR}/slurm_train_segmentation.sbatch"
PARTITION=""
ACCOUNT=""
GPUS="1"
CPUS="8"
MEM="32G"
WALLTIME="08:00:00"
SIGNAL="USR1@300"
DRY_RUN="false"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --template) TEMPLATE="$2"; shift 2 ;;
    --partition) PARTITION="$2"; shift 2 ;;
    --account) ACCOUNT="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --cpus) CPUS="$2"; shift 2 ;;
    --mem) MEM="$2"; shift 2 ;;
    --time) WALLTIME="$2"; shift 2 ;;
    --signal) SIGNAL="$2"; shift 2 ;;
    --dry-run) DRY_RUN="true"; shift ;;
    *) shift ;;
  esac
done

if [[ ! -f "${TEMPLATE}" ]]; then
  echo "[ERROR] Slurm template not found: ${TEMPLATE}" >&2
  exit 2
fi

if [[ -z "${PARTITION}" || -z "${ACCOUNT}" ]]; then
  echo "[BLOCKED] You must explicitly pass --partition <CLUSTER_PARTITION> and --account <CLUSTER_ACCOUNT> (OcuLens never guesses cluster-specific values)." >&2
  exit 2
fi

CMD=(
  sbatch
  --partition="${PARTITION}"
  --account="${ACCOUNT}"
  --gres="gpu:${GPUS}"
  --cpus-per-task="${CPUS}"
  --mem="${MEM}"
  --time="${WALLTIME}"
  --signal="${SIGNAL}"
  "${TEMPLATE}"
)

if [[ "${DRY_RUN}" == "true" ]]; then
  echo "[DRY-RUN] ${CMD[*]}"
  exit 0
fi

if ! command -v sbatch >/dev/null 2>&1; then
  echo "[ERROR] sbatch not found on PATH. Run on a Slurm login node or use interactive execution." >&2
  exit 2
fi

exec "${CMD[@]}"
