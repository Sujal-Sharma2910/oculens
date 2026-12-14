#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
QUEUE="${GPU_QUEUE:-dgx}"; HOST="${PBS_HOST:-gpu2}"
CPUS="${PBS_NCPUS:-12}"; MEM="${PBS_MEM:-24gb}"; WALLTIME="${PBS_WALLTIME:-24:00:00}"
PROJECT_ROOT="${OCULENS_PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
DATA_ROOT="${OCULENS_MANIT_DATA_ROOT:-$HOME/OcuLens-AI-data}"
PYTHON_BIN="${PYTHON_BIN:-$HOME/.conda/envs/oculens-hpc/bin/python}"
CHAKSU_ROOT="$DATA_ROOT/chaksu"; MANIFEST="$DATA_ROOT/manifests/chaksu_train_val.csv"
[[ "$QUEUE" == dgx || "$QUEUE" == max_dgx ]] || { echo 'GPU_QUEUE must be dgx or max_dgx' >&2; exit 2; }
[[ "$CPUS" =~ ^[1-9][0-9]*$ ]] || { echo 'PBS_NCPUS must be a positive integer' >&2; exit 2; }
[[ "$MEM" =~ ^[1-9][0-9]*[gG][bB]$ ]] || { echo 'PBS_MEM example: 24gb' >&2; exit 2; }
if [[ "${DRY_RUN:-0}" != 1 ]]; then
  [[ -f "$CHAKSU_ROOT/Train.zip" && -f "$CHAKSU_ROOT/Test.zip" ]] || { echo "Missing Chákṣu archives. Submit submit_setup_and_download.sh first." >&2; exit 2; }
  [[ -f "$MANIFEST" ]] || { echo "Missing manifest: $MANIFEST. Submit setup job first." >&2; exit 2; }
else
  echo '[DRY RUN] Dataset/manifest existence checks skipped; no job will be submitted.'
fi
SELECT="select=1:ncpus=${CPUS}:mem=${MEM}:ngpus=1"
if [[ "$QUEUE" == dgx && -n "$HOST" ]]; then SELECT="${SELECT}:host=${HOST}"; fi
VARS="OCULENS_PROJECT_ROOT=$PROJECT_ROOT,OCULENS_MANIT_DATA_ROOT=$DATA_ROOT,PYTHON_BIN=$PYTHON_BIN,OCULENS_EPOCHS=${OCULENS_EPOCHS:-25},OCULENS_BATCH_SIZE=${OCULENS_BATCH_SIZE:-8},OCULENS_NUM_WORKERS=${OCULENS_NUM_WORKERS:-4},OCULENS_IMAGE_SIZE=${OCULENS_IMAGE_SIZE:-256},OCULENS_SEED=${OCULENS_SEED:-42},OCULENS_RESUME=${OCULENS_RESUME:-1}"
CMD=(qsub -q "$QUEUE" -l "$SELECT" -l "walltime=$WALLTIME" -v "$VARS" "$SCRIPT_DIR/train_segmentation.pbs")
printf 'MANIT segmentation job command:'; printf ' %q' "${CMD[@]}"; printf '\n'
if [[ "${DRY_RUN:-0}" == 1 ]]; then echo '[DRY RUN] Not submitted.'; exit 0; fi
command -v qsub >/dev/null || { echo 'qsub not found; run on MANIT login node' >&2; exit 2; }
cd "$PROJECT_ROOT"; "${CMD[@]}"
