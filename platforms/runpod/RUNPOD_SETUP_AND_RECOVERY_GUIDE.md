# OcuLens AI v3.3.2 — RunPod GPU Pod & Persistent Network Volume Guide

> **Important:** Do not upload or transfer restricted medical datasets to third-party cloud storage unless dataset licensing and data-use agreements explicitly permit it.

## 1. Create a Persistent Network Volume First
1. In RunPod Console → **Storage** → **New Network Volume**, choose a data center with your target GPU (e.g., RTX 4090 / L4 / A100 40GB).
2. Size the volume using `python3 platforms/runpod/preflight_dataset.py` (never blindly assume 200 GB is enough—account for raw archives, TAR shards, caches, checkpoints, and a 20% safety margin).

## 2. Attach the Network Volume During Pod Creation
1. Select a GPU in the **exact same data center** as your Network Volume.
2. Under **Volume / Network Volume**, attach your persistent Network Volume (typically mounted at `/workspace`).
3. Create the persistent root: `mkdir -p /workspace/oculens`.

## 3. Verify GPU, Mount Persistence & Tests
```bash
cp platforms/runpod/env.example .env && set -a && source .env && set +a
python3 platforms/runpod/check_gpu_cuda.py
python3 platforms/runpod/validate_storage.py --min-free-gb 25.0
bash platforms/runpod/run_synthetic_smoke.sh
```
`validate_storage.py` inspects `/proc/mounts` and **refuses** to start real training if `/workspace/oculens` sits on ephemeral container `overlayfs`/`tmpfs`.

## 4. Run Training, Stop Compute & Recover on a Replacement Pod
- **Start / Resume Training:** `bash platforms/runpod/run_training.sh configs/train_baseline.yaml` (automatically passes `--auto-resume`).
- **Pause Without Losing Data:** Stop or terminate the GPU Pod; all checkpoints (`/workspace/oculens/checkpoints`), manifests, logs, and reports remain intact on your Network Volume.
- **Recover on a New Pod:** Deploy a replacement Pod in the **same data center**, attach the same Network Volume, re-verify `validate_storage.py`, and run `bash platforms/runpod/run_training.sh configs/train_baseline.yaml` — `train.py` validates all 10 experiment-identity fields and resumes from `*_latest.pt`.
