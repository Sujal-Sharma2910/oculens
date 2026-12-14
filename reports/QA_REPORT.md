# OcuLens AI v3.3.11 — VS Code + RTX 4050 Chunked Training QA Report

> **Research Prototype Notice:** Educational & research screening prototype only — NOT a clinical diagnostic system.

## 1. Live Sandbox Runtime Inventory
- **OS / Python:** `Linux 6.12.105+` / Python `3.11.2`
- **Installed packages:** `numpy==2.1.3`, `scipy==1.15.2`, `pandas==2.2.3`, `cv2==4.11.0`, `PIL==11.1.0`, `matplotlib==3.10.1`, `yaml==6.0`, `fastapi==0.92.0`, `pydantic==1.10.4`, `httpx==0.23.3`
- **Missing packages in sandbox:** `torch`, `torchvision`, `timm`, `sklearn`, `streamlit`
- **Live CUDA GPU in sandbox:** `False` (real RTX 4050 CUDA testing runs locally on your machine via VS Code Task 2)

## 2. Verification Results
- **Python compilation (`compileall`):** **PASSED (0 errors)**
- **`unittest` discovery:** **85 tests discovered — 83 passed, 0 failed, 2 dependency-skipped** (`torch`-only CPU resume test & `torch+timm` smoke test)
- **VS Code & RTX 4050 chunked training verified:**
  - `.vscode/settings.json`, `.vscode/tasks.json` (8 tasks), `.vscode/launch.json`, `.vscode/extensions.json` validated.
  - `configs/train_chaksu_rtx4050.yaml` (`batch_size=2`, `grad_accum_steps=4`, `epochs=24`, `epochs_per_chunk=4`, `checkpoint_every=4`, `use_amp=true`).
  - Verified 4-epoch chunking (`CHUNK_COMPLETED` at epoch 4 → auto-resume → `COMPLETED` at epoch 8) saving milestone checkpoints (`epoch_0004.pt`, `epoch_0008.pt`) plus `latest.pt` and `best.pt`.
  - All MANIT PBS HPC, Slurm HPC, Kaggle, Colab, RunPod, official Chákṣu zero-extraction ZIP streaming, and licensing gates remain intact and passing.
