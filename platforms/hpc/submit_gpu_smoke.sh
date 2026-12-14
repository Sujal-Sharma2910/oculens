#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
QUEUE="${GPU_QUEUE:-dgx}"; HOST="${PBS_HOST:-gpu2}"
CPUS="${PBS_NCPUS:-4}"; MEM="${PBS_MEM:-16gb}"; WALLTIME="${PBS_WALLTIME:-00:15:00}"
PROJECT_ROOT="${OCULENS_PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
DATA_ROOT="${OCULENS_MANIT_DATA_ROOT:-$HOME/OcuLens-AI-data}"
PYTHON_BIN="${PYTHON_BIN:-$HOME/.conda/envs/oculens-hpc/bin/python}"
[[ "$QUEUE" == dgx || "$QUEUE" == max_dgx ]] || { echo 'GPU_QUEUE must be dgx or max_dgx' >&2; exit 2; }
[[ "$CPUS" =~ ^[1-9][0-9]*$ ]] || { echo 'PBS_NCPUS must be a positive integer' >&2; exit 2; }
[[ "$MEM" =~ ^[1-9][0-9]*[gG][bB]$ ]] || { echo 'PBS_MEM example: 16gb' >&2; exit 2; }
SELECT="select=1:ncpus=${CPUS}:mem=${MEM}:ngpus=1"
if [[ "$QUEUE" == dgx && -n "$HOST" ]]; then SELECT="${SELECT}:host=${HOST}"; fi
VARS="OCULENS_PROJECT_ROOT=$PROJECT_ROOT,OCULENS_MANIT_DATA_ROOT=$DATA_ROOT,PYTHON_BIN=$PYTHON_BIN"
CMD=(qsub -q "$QUEUE" -l "$SELECT" -l "walltime=$WALLTIME" -v "$VARS" "$SCRIPT_DIR/gpu_smoke.pbs")
printf 'MANIT GPU smoke command:'; printf ' %q' "${CMD[@]}"; printf '\n'
if [[ "${DRY_RUN:-0}" == 1 ]]; then echo '[DRY RUN] Not submitted.'; exit 0; fi
command -v qsub >/dev/null || { echo 'qsub not found; run on MANIT login node' >&2; exit 2; }
cd "$PROJECT_ROOT"; "${CMD[@]}"
