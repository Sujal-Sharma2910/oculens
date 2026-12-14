# OcuLens AI v3.3.2 — Training Recovery, GPU-Safe OOM Rollback & Portability Guide

## 1. GPU-Safe Recursive CPU OOM Rollback
- At the beginning of every epoch, `capture_torch_epoch_snapshot` recursively detaches and clones all model parameters and optimizer state tensors (e.g., AdamW momentum/variance buffers) to **CPU memory**—never duplicating optimizer tensors in GPU VRAM—alongside scheduler, AMP GradScaler, counters, and Python/NumPy/PyTorch CPU+CUDA RNG states.
- On CUDA OOM mid-epoch, `run_epoch_with_oom_rollback` clears GPU cache, restores the exact beginning-of-epoch state (zero double-counted partial updates), halves `batch_size`, doubles `grad_accum_steps`, logs the recovery event, and retries cleanly.
- **Numerical Trajectory Note:** Even with exact state and RNG rollback, changing physical `batch_size` can slightly alter the numerical trajectory (BatchNorm batch statistics and floating-point reduction order).

## 2. Exact Uneven Gradient Accumulation
- `compute_accum_group_size(step, total_steps, grad_accum_steps)` divides each microbatch loss by the **exact** number of microbatches in its accumulation group, preventing under-weighting of uneven tail groups (including single-microbatch final groups).

## 3. Strict 10-Field Checkpoint Resume Validation
- `validate_checkpoint_config_consistency` rejects incompatible checkpoints across dataset version, split/manifest identity, architecture, resolution, preprocessing, label mapping, loss, optimizer, scheduler, and seed—while allowing and logging hardware-driven `batch_size` / `grad_accum_steps` adjustments.
