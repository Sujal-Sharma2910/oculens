# OcuLens AI v3.3.11 — VS Code + RTX 4050 (6 GB VRAM) Chunked Training Guide

> **Research Prototype Notice:** Educational & research screening prototype only — NOT a clinical diagnostic system.

## 1. Open in VS Code & Create `.venv`

1. Unzip `OcuLens-AI-v3.3.11.zip` and open the `OcuLens-AI` folder in **VS Code** (`File -> Open Folder...`).
2. Open a VS Code terminal (`Ctrl+\``) and run:
   - **Windows PowerShell:** `powershell -ExecutionPolicy Bypass -File platforms/local_vscode/setup_windows.ps1`
   - **Linux / WSL2:** `bash platforms/local_vscode/setup_linux.sh`
3. Press `Ctrl+Shift+P` -> **Python: Select Interpreter** -> choose `.venv`.

## 2. Verify Your RTX 4050 GPU

Press `Ctrl+Shift+P` -> **Tasks: Run Task** -> **OcuLens: 2. Check RTX 4050 GPU & Run U-Net CUDA Smoke Test** (or run `python platforms/hpc/gpu_smoke.py`). Confirm `"status": "PASSED_CUDA"`.

## 3. Download Chákṣu Archives & Prepare Zero-Extraction Manifest

Run Tasks **3** and **4** (or run from terminal):

```bash
python scripts/download_chaksu_archives.py --out-dir data/chaksu
python scripts/prepare_chaksu_manifest.py --dataset-root data/chaksu --out-manifest-csv artifacts/manifests/chaksu_train_val.csv
```

- Streams directly from `data/chaksu/Train.zip` and `Test.zip` (~11.33 GB total) — **never extracts ~230 GB to your SSD**.
- Keeps `Test.zip` strictly separated in `artifacts/manifests/chaksu_train_val_official_test.csv`.

## 4. Train in 4-Epoch Chunks on Your RTX 4050 (Checkpoint Every 4 Epochs)

Default RTX 4050 6 GB VRAM settings (`configs/train_chaksu_rtx4050.yaml`):
- `image_size: 256`, `batch_size: 2`, `grad_accum_steps: 4` (effective batch size `8`), AMP FP16 enabled.
- `epochs: 24`, `epochs_per_chunk: 4`, `checkpoint_every: 4`.

Run **one 4-epoch chunk at a time** (Task **5**, auto-resumes from `od_oc_unet_chaksu_latest.pt` every time you run it):

```bash
python platforms/local_vscode/run_rtx4050_chunks.py --mode single-chunk
```

Or run **all remaining 4-epoch chunks sequentially** with a 15-second GPU cooldown pause between chunks (Task **6**):

```bash
python platforms/local_vscode/run_rtx4050_chunks.py --mode all-chunks --cooldown-seconds 15
```

Checkpoints saved automatically under `artifacts/checkpoints/`:
- `od_oc_unet_chaksu_epoch_0004.pt`, `_0008.pt`, `_0012.pt`, `_0016.pt`, `_0020.pt`, `_0024.pt` (durable 4-epoch milestones)
- `od_oc_unet_chaksu_latest.pt` (updated every epoch for instant resume)
- `od_oc_unet_chaksu_best.pt` (highest validation mean Dice)

## 5. Final Evaluation on Official Chákṣu Test.zip

Run Task **7** after training completes:

```bash
python scripts/evaluate_chaksu_official_test.py \
  --checkpoint artifacts/checkpoints/od_oc_unet_chaksu_best.pt \
  --test-manifest-csv artifacts/manifests/chaksu_train_val_official_test.csv \
  --base-dir data/chaksu \
  --out-json reports/chaksu_official_test_metrics.json
```
