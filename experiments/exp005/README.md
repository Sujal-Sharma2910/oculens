# OcuLens AI — EXP005 Experiment Suite

Controlled research milestone targeting stronger zero-shot glaucoma generalization on unseen retinal populations (PAPILA) while preserving JustRAIGS and Chákṣu performance on an **NVIDIA RTX 4050 Laptop GPU (6 GB VRAM)**.

## Directory Structure
- `configs/exp005a_convnext_source_balanced.yaml` — Experiment A: Source-aware balanced sampling + EMA + cosine warmup + label smoothing on ConvNeXt-Tiny.
- `configs/exp005b_convnext_photometric_dg.yaml` — Experiment B: Anatomically safe photometric domain generalization (color temperature, HSV saturation, uneven retinal illumination gradient, sensor noise; strictly no vertical flips, FOV border preserved).
- `configs/exp005c_foundation_retfound_dinov2.yaml` — Experiment C: Foundation ViT (`vit_base_patch14_dinov2.lvd142m` or local RETFound CFP `vit_large_patch16_224`) with partial last-4-block fine-tuning and gradient checkpointing.
- `dg_augmentations.py` — Photometric DG augmentation module with hard no-vflip assertion.
- `data_audit_and_scrubber.py` — Optional SMDG-19 lockbox contamination scrubber (drops Chákṣu, PAPILA, AIROGS, EyePACS, suspects, and SHA-256 lockbox overlaps).
- `train_exp005.py` — Config-driven RTX 4050 trainer (`--pilot` sanity mode, `--resume`, AMP FP16, grad accumulation, real measured peak VRAM).
- `evaluate_exp005.py` — Unified evaluator & Experiment D ensemble runner (patient-clustered 95% CIs, paired ΔAUROC/ΔAUPRC p-values, latency/VRAM, ROC/PR/Calibration plots).
- `tests/test_exp005_pipeline.py` — Unit tests for safeguards and scrubber.
- `MODEL_CARD.md` — Honest scientific model card.

## Execution Protocol (Windows PowerShell on RTX 4050)

### 0. Optional: Scrub SMDG-19 (only if downloaded to `data/smdg19`)
```powershell
.\.venv\Scripts\python.exe experiments\exp005\data_audit_and_scrubber.py `
  --smdg-dir data\smdg19 `
  --chaksu-test-zip data\chaksu\Test.zip `
  --papila-dir external_unseen_papila
```

### 1. Run 1-Epoch Pilot Sanity Checks First (Measures Real Peak VRAM & Timing)
```powershell
.\.venv\Scripts\python.exe experiments\exp005\train_exp005.py --config experiments\exp005\configs\exp005a_convnext_source_balanced.yaml --pilot
.\.venv\Scripts\python.exe experiments\exp005\train_exp005.py --config experiments\exp005\configs\exp005b_convnext_photometric_dg.yaml --pilot
.\.venv\Scripts\python.exe experiments\exp005\train_exp005.py --config experiments\exp005\configs\exp005c_foundation_retfound_dinov2.yaml --pilot
```

### 2. Run Full Experiments A, B, and C
```powershell
.\.venv\Scripts\python.exe experiments\exp005\train_exp005.py --config experiments\exp005\configs\exp005a_convnext_source_balanced.yaml
.\.venv\Scripts\python.exe experiments\exp005\train_exp005.py --config experiments\exp005\configs\exp005b_convnext_photometric_dg.yaml
.\.venv\Scripts\python.exe experiments\exp005\train_exp005.py --config experiments\exp005\configs\exp005c_foundation_retfound_dinov2.yaml
```

### 3. Run Unified Evaluation + Experiment D Ensembles
```powershell
.\.venv\Scripts\python.exe experiments\exp005\evaluate_exp005.py `
  --models `
    exp002=artifacts\checkpoints\exp002_convnext_tiny_384_v34_clean_best.pt `
    exp004=artifacts\checkpoints\exp004_joint_multicenter_dg_convnext_tiny_384_best.pt `
    exp005a=experiments\exp005\artifacts\exp005a_convnext_source_balanced_ema\exp005a_convnext_source_balanced_ema_best.pt `
    exp005b=experiments\exp005\artifacts\exp005b_convnext_photometric_dg_ema\exp005b_convnext_photometric_dg_ema_best.pt `
    exp005c=experiments\exp005\artifacts\exp005c_foundation_vit_partial_ft\exp005c_foundation_vit_partial_ft_best.pt `
  --ensembles `
    ens_002_004=exp002+exp004 `
    ens_004_005c=exp004+exp005c `
    ens_005b_005c=exp005b+exp005c `
  --baseline-name exp004
```
