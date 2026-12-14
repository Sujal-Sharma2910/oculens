#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${OCULENS_PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$HOME/.conda/envs/oculens-hpc/bin/python}"
DATA_ROOT="${OCULENS_MANIT_DATA_ROOT:-$HOME/OcuLens-AI-data}"
CHAKSU_ROOT="${DATA_ROOT}/chaksu"
MANIFEST_ROOT="${DATA_ROOT}/manifests"
DOWNLOAD_CHAKSU="${DOWNLOAD_CHAKSU:-1}"
DRY_RUN="${DRY_RUN:-0}"
[[ -d "$PROJECT_ROOT" ]] || { echo "Missing project root: $PROJECT_ROOT" >&2; exit 2; }
[[ "$DOWNLOAD_CHAKSU" == 0 || "$DOWNLOAD_CHAKSU" == 1 ]] || { echo 'DOWNLOAD_CHAKSU must be 0 or 1' >&2; exit 2; }
mkdir -p "$DATA_ROOT/logs" "$CHAKSU_ROOT" "$MANIFEST_ROOT"
PBS_SCRIPT="$SCRIPT_DIR/setup_and_download.pbs"
VARS="OCULENS_PROJECT_ROOT=$PROJECT_ROOT,OCULENS_MANIT_DATA_ROOT=$DATA_ROOT,PYTHON_BIN=$PYTHON_BIN,DOWNLOAD_CHAKSU=$DOWNLOAD_CHAKSU"
CMD=(qsub -q long -l select=1:ncpus=8:mem=32gb -l walltime=24:00:00 -v "$VARS" "$PBS_SCRIPT")
printf 'MANIT PBS setup command:'; printf ' %q' "${CMD[@]}"; printf '\n'
if [[ "$DRY_RUN" == 1 ]]; then echo '[DRY RUN] Not submitted.'; exit 0; fi
command -v qsub >/dev/null || { echo 'qsub not found. Run this on the MANIT HPC login node.' >&2; exit 2; }
cd "$PROJECT_ROOT"
"${CMD[@]}"
