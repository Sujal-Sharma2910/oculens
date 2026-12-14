# OcuLens AI v3.3.8 — Segmentation Training & Safe Checkpoint Recovery Guide

> **Research Prototype Notice:** Educational & research screening prototype only — NOT a clinical diagnostic system.

## 1. Standalone Clean-Shell Execution & Task-Aware GPU Smoke Check

All three trainers (`src/segmentation/train_segmentation.py`, `src/training/train.py`, `src/training/train_iqa.py`) work directly from a clean shell with `PYTHONPATH` unset, and `platforms/kaggle/run_training.sh` sets `PYTHONPATH="${PROJECT_DIR}"` and invokes trainers via `python3 -m`.

Before starting real segmentation training on Kaggle GPU, verify live CUDA with `ODOCSegmentationUNet` (requires PyTorch + CUDA only; does **not** require `timm`):

```bash
python3 platforms/kaggle/run_gpu_smoke.py \
  --task segmentation \
  --output-json /kaggle/working/oculens/reports/gpu_smoke_segmentation.json
```

Confirm `"status": "PASSED_CUDA"`, `"cuda_tested": true`, `"optimizer_params_changed": true`, and `"checkpoint_reloaded_ok": true`.

## 2. Launching Archive-Backed Chákṣu Segmentation on Kaggle

```bash
bash platforms/kaggle/run_training.sh \
  --task segmentation \
  --dataset-id chaksu \
  --manifest-csv /kaggle/working/oculens/manifests/chaksu_train_val_manifest.csv \
  --base-dir /kaggle/input/your-chaksu-dataset-slug \
  --image-size 256 \
  --epochs 25 \
  --batch-size 8 \
  --lr 0.001 \
  --seed 42 \
  --max-session-minutes 660
```

- Streams individual images and STAPLE OD/OC masks directly from `Train.zip` — **never extracts the ~230 GB dataset**.
- Saves checkpoints under `/kaggle/working/oculens/checkpoints/`:
  - `od_oc_unet_chaksu_latest.pt` (every completed epoch)
  - `od_oc_unet_chaksu_best.pt` (best validation mean Dice)

## 3. Safe `weights_only=True` Checkpoints & Session-Limit Recovery

- **PyTorch 2.6+ / 2.10+ Safe Serialization:** `capture_rng_states()` serializes NumPy and Python RNG states into pure primitive dictionaries (`oculens_numpy_mt19937_v1`, `oculens_python_rng_v1`) with zero raw `numpy.ndarray` objects.
- **Safe Load Guard:** `safe_torch_load()` uses `weights_only=True` whenever supported and **never** silently falls back to `weights_only=False`. If an old pre-v3.3.8 legacy checkpoint must be upgraded, use the explicit opt-in `src.training.recovery.migrate_legacy_checkpoint(src_path, dst_path)` helper on trusted checkpoints only.
- **Session-Limit Safety:** Before `--max-session-minutes` expires, `train_segmentation()` completes the current epoch, saves a full checkpoint, and exits with `"status": "INTERRUPTED_SAVED"` and `"completed": false`.
- **Session 2 Resume:** Click **Save Version** on Kaggle to persist `/kaggle/working/oculens/checkpoints/`, reattach in Session 2, and pass `--resume-from /kaggle/working/oculens/checkpoints/od_oc_unet_chaksu_latest.pt`. Incompatible `dataset_id`, `manifest_sha256`, `split_counts`, `architecture`, `image_size`, or `preprocessing` are rejected automatically.
