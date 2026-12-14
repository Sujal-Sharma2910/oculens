# OcuLens AI v3.3.1 — Troubleshooting, Atomic OOM Recovery & Disconnect Recovery

## Atomic Beginning-of-Epoch OOM Recovery
- **Behavior:** Before every training epoch starts, `src/training/train.py` captures an in-memory CPU snapshot of model weights, optimizer state, and AMP scaler state via `src/training/recovery.py`. If CUDA OOM occurs partway through the epoch, the trainer clears GPU cache, **restores the exact beginning-of-epoch snapshot** (preventing any partial mid-epoch updates from being double-counted), halves `batch_size`, doubles `grad_accum_steps` to preserve the effective batch size, logs the event in `training_history.json` and `experiment_ledger.csv` (`oom_recovery_count`), and cleanly retries the epoch from step 1.
- **Limitations:**
  1. Holding a beginning-of-epoch CPU snapshot temporarily uses ~2–3× model parameter memory in system RAM (typically ~0.4–1.0 GB for ResNet-50 / ConvNeXt-Small; verify RAM headroom on 12 GB Colab Free runtimes).
  2. If CUDA OOM still occurs at `batch_size=1`, recovery cannot step down further and fails safely with a clear `MemoryError`—lower `data.image_size` (e.g., `384` → `256`) or switch to a larger GPU tier.
  3. DataLoader shuffle order restarts cleanly on retry; exact batch ordering differs after `batch_size` changes, though effective batch size is preserved.

## Colab Runtime Disconnection Recovery
- Re-run Cells 1–5 (extract/cd, install, mount Drive), restore TAR shards to `/content/oculens_local/shards`, and run `python3 src/training/train.py --config configs/train_baseline.yaml --auto-resume`.
- `validate_checkpoint_config_consistency` verifies architecture and `image_size` before restoring model, optimizer, scheduler, scaler, epoch, history, and `oom_recovery_events`.
