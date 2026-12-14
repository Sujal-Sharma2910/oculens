# OcuLens AI — EXP006 Diabetic Retinopathy Suite (v4.0)

Adds **5-Stage ICDR Diabetic Retinopathy + Calibrated Referable DR** (`convnext_tiny` at `384x384`, RTX 4050 6 GB VRAM) with a strict **SHA-256 zero-leakage lockbox** (Messidor-2 + IDRiD) plus the **Stage-2 OD/OC U-Net stray-island cleanup**.

## Windows PowerShell Runbook

Unzip `OcuLens-EXP006-DR-Suite.zip` into your `OcuLens-AI` repo root, then run:

### 1. Build SHA-256 Lockbox & Clean APTOS Splits
```powershell
.\.venv\Scripts\python.exe experiments\exp006\build_dr_lockbox.py `
  --aptos-dir data\dr\aptos2019 `
  --messidor-dir data\dr\messidor2 `
  --idrid-dir data\dr\idrid
```

### 2. Run 1-Epoch RTX 4050 Pilot Sanity Check (~1 min, verifies peak VRAM)
```powershell
.\.venv\Scripts\python.exe experiments\exp006\train_exp006_dr_convnext.py --pilot
```

### 3. Run Full Calibrated DR Training (~25-35 min on RTX 4050)
```powershell
.\.venv\Scripts\python.exe experiments\exp006\train_exp006_dr_convnext.py --epochs 18
```
*(If interrupted, resume cleanly anytime with `--resume`.)*

### 4. Evaluate Strictly Zero-Shot on Locked Messidor-2 & IDRiD
```powershell
.\.venv\Scripts\python.exe experiments\exp006\eval_exp006_dr_zeroshot.py
```

### 5. Apply Stage-2 OD/OC U-Net Cleanup Patch to Backend
```powershell
.\.venv\Scripts\python.exe experiments\exp006\od_oc_postprocess.py --apply-to-backend
```
