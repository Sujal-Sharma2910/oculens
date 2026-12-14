#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_DIR}"
export PYTHONPATH="${PROJECT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

WORKING_DIR="${OCULENS_KAGGLE_WORKING_DIR:-/kaggle/working/oculens}"
TASK="classification"
RESOLVED_CFG="${WORKING_DIR}/manifests/kaggle_resolved_train_config.yaml"
MAX_MIN="${OCULENS_SESSION_MAX_MINUTES:-660}"
DATASET_ID=""
MANIFEST_CSV=""
BASE_DIR=""
OUT_CKPT=""
LATEST_CKPT=""
RESUME_FROM=""
IMAGE_SIZE=""
EPOCHS=""
BATCH_SIZE=""
LR=""
SEED=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --task) TASK="$2"; shift 2 ;;
    --config) RESOLVED_CFG="$2"; shift 2 ;;
    --max-session-minutes) MAX_MIN="$2"; shift 2 ;;
    --dataset-id) DATASET_ID="$2"; shift 2 ;;
    --manifest-csv|--manifest) MANIFEST_CSV="$2"; shift 2 ;;
    --base-dir) BASE_DIR="$2"; shift 2 ;;
    --out-ckpt) OUT_CKPT="$2"; shift 2 ;;
    --latest-ckpt) LATEST_CKPT="$2"; shift 2 ;;
    --resume-from) RESUME_FROM="$2"; shift 2 ;;
    --image-size) IMAGE_SIZE="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --lr) LR="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    *) shift ;;
  esac
done

echo "=== OcuLens AI v3.3.8 — Kaggle Task-Aware Training Launcher (task=${TASK}) ==="
python3 platforms/kaggle/detect_environment.py
python3 platforms/kaggle/validate_storage.py --working-dir "${WORKING_DIR}"

if [[ "${TASK}" == "classification" || "${TASK}" == "glaucoma_screening" ]]; then
  if [[ ! -f "${RESOLVED_CFG}" ]]; then
    echo "[BLOCKED] Generated Kaggle config not found: ${RESOLVED_CFG}" >&2
    echo "          Refusing to fall back to tracked configs/train_baseline.yaml. Run Cell 8 first." >&2
    exit 2
  fi
  exec python3 -m src.training.train \
    --config "${RESOLVED_CFG}" \
    --auto-resume \
    --max-session-minutes "${MAX_MIN}"
elif [[ "${TASK}" == "segmentation" ]]; then
  if [[ -z "${MANIFEST_CSV}" || -z "${DATASET_ID}" ]]; then
    echo "[BLOCKED] Segmentation task requires --dataset-id and --manifest-csv (refusing to invoke classification trainer)." >&2
    exit 2
  fi
  CKPT_DIR="${WORKING_DIR}/checkpoints"
  mkdir -p "${CKPT_DIR}"
  CKPT="${OUT_CKPT:-${CKPT_DIR}/od_oc_unet_${DATASET_ID}_best.pt}"
  LATEST="${LATEST_CKPT:-${CKPT_DIR}/od_oc_unet_${DATASET_ID}_latest.pt}"
  SEG_ARGS=(
    --manifest-csv "${MANIFEST_CSV}"
    --out-ckpt "${CKPT}"
    --latest-ckpt "${LATEST}"
    --dataset-id "${DATASET_ID}"
    --registry-path configs/datasets.yaml
    --max-session-minutes "${MAX_MIN}"
  )
  [[ -n "${BASE_DIR}" ]] && SEG_ARGS+=(--base-dir "${BASE_DIR}")
  [[ -n "${RESUME_FROM}" ]] && SEG_ARGS+=(--resume-from "${RESUME_FROM}")
  [[ -n "${IMAGE_SIZE}" ]] && SEG_ARGS+=(--image-size "${IMAGE_SIZE}")
  [[ -n "${EPOCHS}" ]] && SEG_ARGS+=(--epochs "${EPOCHS}")
  [[ -n "${BATCH_SIZE}" ]] && SEG_ARGS+=(--batch-size "${BATCH_SIZE}")
  [[ -n "${LR}" ]] && SEG_ARGS+=(--lr "${LR}")
  [[ -n "${SEED}" ]] && SEG_ARGS+=(--seed "${SEED}")
  exec python3 -m src.segmentation.train_segmentation "${SEG_ARGS[@]}"
elif [[ "${TASK}" == "iqa" ]]; then
  if [[ -z "${MANIFEST_CSV}" || -z "${DATASET_ID}" ]]; then
    echo "[BLOCKED] IQA task requires --dataset-id and --manifest-csv." >&2
    exit 2
  fi
  CKPT_DIR="${WORKING_DIR}/checkpoints"
  mkdir -p "${CKPT_DIR}"
  CKPT="${OUT_CKPT:-${CKPT_DIR}/iqa_${DATASET_ID}_best.pt}"
  exec python3 -m src.training.train_iqa \
    --manifest "${MANIFEST_CSV}" \
    --out-ckpt "${CKPT}" \
    --dataset-id "${DATASET_ID}" \
    --registry-path configs/datasets.yaml
else
  echo "[BLOCKED] Unsupported --task '${TASK}'. Expected classification, segmentation, or iqa." >&2
  exit 2
fi
