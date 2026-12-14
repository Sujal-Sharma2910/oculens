#!/usr/bin/env bash
set -euo pipefail

# OcuLens AI v3.3.10 — HPC segmentation launcher (Slurm/PBS/LSF/interactive).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export OCULENS_PROJECT_ROOT="${OCULENS_PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
export OCULENS_CHECKPOINT_DIR="${OCULENS_CHECKPOINT_DIR:-${OCULENS_PROJECT_ROOT}/artifacts/checkpoints}"
export OCULENS_LOG_DIR="${OCULENS_LOG_DIR:-${OCULENS_PROJECT_ROOT}/artifacts/logs}"
export OCULENS_REPORT_DIR="${OCULENS_REPORT_DIR:-${OCULENS_PROJECT_ROOT}/reports}"
export PYTHONPATH="${OCULENS_PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
cd "${OCULENS_PROJECT_ROOT}"

DATASET_ID="chaksu"; MANIFEST_CSV=""; BASE_DIR="${OCULENS_DATA_ROOT:-}"; RESUME_FROM=""
IMAGE_SIZE="256"; EPOCHS="25"; BATCH_SIZE="8"; LR="0.001"; NUM_WORKERS="4"
MAX_SESSION_MINUTES=""; STAGE_LOCAL_SSD="false"; SEED="42"
need_value() { [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || { echo "[ERROR] $1 requires a value" >&2; exit 2; }; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset-id|--manifest-csv|--base-dir|--resume-from|--image-size|--epochs|--batch-size|--lr|--num-workers|--max-session-minutes|--seed)
      need_value "$1" "${2:-}"; key="$1"; val="$2"; shift 2
      case "$key" in
        --dataset-id) DATASET_ID="$val";; --manifest-csv) MANIFEST_CSV="$val";; --base-dir) BASE_DIR="$val";;
        --resume-from) RESUME_FROM="$val";; --image-size) IMAGE_SIZE="$val";; --epochs) EPOCHS="$val";;
        --batch-size) BATCH_SIZE="$val";; --lr) LR="$val";; --num-workers) NUM_WORKERS="$val";;
        --max-session-minutes) MAX_SESSION_MINUTES="$val";; --seed) SEED="$val";;
      esac;;
    --stage-archives-to-local-ssd) STAGE_LOCAL_SSD="true"; shift;;
    -h|--help) echo "Usage: $0 --manifest-csv CSV [--base-dir DIR] [--resume-from CKPT] [--epochs N] [--batch-size N]"; exit 0;;
    *) echo "[ERROR] Unknown argument: $1" >&2; exit 2;;
  esac
done
if [[ -z "${MANIFEST_CSV}" ]]; then echo "[BLOCKED] --manifest-csv is required." >&2; exit 2; fi
if [[ -z "${BASE_DIR}" ]]; then echo "[BLOCKED] --base-dir or OCULENS_DATA_ROOT is required." >&2; exit 2; fi
if [[ ! -f "${MANIFEST_CSV}" ]]; then echo "[BLOCKED] Manifest not found: ${MANIFEST_CSV}" >&2; exit 2; fi
if [[ "${OCULENS_REQUIRE_CUDA:-0}" == "1" ]]; then
  "${PYTHON_BIN}" - <<'PY'
import torch
if not torch.cuda.is_available(): raise SystemExit('[BLOCKED] CUDA unavailable; HPC training will not fall back to CPU.')
torch.cuda.init()
if torch.cuda.device_count() < 1: raise SystemExit('[BLOCKED] No CUDA device is visible.')
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f'[CUDA] {i}: {p.name}; VRAM={p.total_memory / 1024**3:.2f} GiB; torch={torch.__version__}; cuda={torch.version.cuda}')
PY
fi
PREFLIGHT_ARGS=(--dataset-id "${DATASET_ID}" --task segmentation --manifest-csv "${MANIFEST_CSV}" --base-dir "${BASE_DIR}")
"${PYTHON_BIN}" platforms/hpc/preflight.py "${PREFLIGHT_ARGS[@]}"
mkdir -p "${OCULENS_CHECKPOINT_DIR}" "${OCULENS_LOG_DIR}" "${OCULENS_REPORT_DIR}"
BEST_CKPT="${OCULENS_CHECKPOINT_DIR}/od_oc_unet_${DATASET_ID}_best.pt"
LATEST_CKPT="${OCULENS_CHECKPOINT_DIR}/od_oc_unet_${DATASET_ID}_latest.pt"
LEDGER_PATH="${OCULENS_LOG_DIR}/segmentation_experiment_ledger.jsonl"
TRAIN_ARGS=(--manifest-csv "${MANIFEST_CSV}" --out-ckpt "${BEST_CKPT}" --latest-ckpt "${LATEST_CKPT}"
  --ledger-path "${LEDGER_PATH}" --dataset-id "${DATASET_ID}" --registry-path configs/datasets.yaml
  --image-size "${IMAGE_SIZE}" --epochs "${EPOCHS}" --batch-size "${BATCH_SIZE}" --lr "${LR}"
  --num-workers "${NUM_WORKERS}" --seed "${SEED}" --base-dir "${BASE_DIR}")
[[ -n "${RESUME_FROM}" ]] && TRAIN_ARGS+=(--resume-from "${RESUME_FROM}")
[[ -n "${MAX_SESSION_MINUTES}" ]] && TRAIN_ARGS+=(--max-session-minutes "${MAX_SESSION_MINUTES}")
echo "=== OcuLens AI v3.3.10 — Launching resumable OD/OC segmentation ==="
exec "${PYTHON_BIN}" -m src.segmentation.train_segmentation "${TRAIN_ARGS[@]}"
