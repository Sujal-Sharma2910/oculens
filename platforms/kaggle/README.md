# OcuLens AI v3.3.3 — Free Kaggle GPU Training & Session-Continuation Guide

> **Licensing Reminder:** Never upload restricted medical datasets to Kaggle unless dataset terms explicitly permit third-party cloud storage and processing. `JustRAIGS` and `BRSET` remain locked in `configs/datasets.yaml` until permissions are verified.

## 1. Storage Architecture on Kaggle (~52 GB Dataset Safe)
- **Read-Only Input (`/kaggle/input/<your-dataset-slug>/`):** Attach your permitted dataset via Kaggle's **+ Add Input** UI (no Kaggle API tokens required). OcuLens streams TAR shards and images **directly from `/kaggle/input`** without ever copying 52 GB to `/kaggle/working`.
- **Working Output (`/kaggle/working/oculens/`):** Stores ONLY manifests, logs, reports, `_best.pt`, and `_latest.pt` checkpoints (strictly monitored below Kaggle's ~20 GB saved output ceiling).
- **Important Persistence Rule:** `/kaggle/working` does **NOT** survive an unsaved disconnected session!

## 2. Continuing Training Across Kaggle's ~12-Hour GPU Session Limit
1. Launch training with `--max-session-minutes 660` (11-hour budget inside a 12-hour session). `train.py` stops cleanly before timeout and writes `*_latest.pt` (containing model, optimizer, scheduler, scaler, RNG states, epoch, and history).
2. Click **Save Version → Save & Run All** (or Quick Save after an interactive run) so Kaggle archives `/kaggle/working/oculens/`.
3. In Session 2, click **+ Add Input → Your Work → Notebook Output** and attach Session 1's saved notebook output.
4. Set `OCULENS_KAGGLE_RESUME_CKPT=/kaggle/input/<session1-output>/oculens/checkpoints/<exp>_latest.pt` and run `bash platforms/kaggle/run_training.sh configs/train_baseline.yaml`.
