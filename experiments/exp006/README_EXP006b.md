# OcuLens AI — EXP006b Multi-Center DR Upgrade (APTOS + DDR, 512px)

## Windows PowerShell Runbook

```powershell
# 1. Extract DDR (archive (6).zip) and this EXP006b upgrade zip
$dl = Join-Path $env:USERPROFILE "Downloads"
New-Item -ItemType Directory -Force -Path "data\dr\ddr" | Out-Null
tar -xf (Join-Path $dl "archive (6).zip") -C "data\dr\ddr"
tar -xf (Join-Path $dl "OcuLens-EXP006b-MultiCenter-DR-Upgrade.zip") -C "."

# 2. Pool APTOS + DDR with SHA-256 lockbox scrubbing & build fast 512x512 cache (~60-90s)
.\.venv\Scripts\python.exe experiments\exp006\prepare_exp006b_multicenter_cache.py

# 3. Train EXP006b (12 epochs @ 512x512 on RTX 4050, ~25-30 min, resume-safe)
.\.venv\Scripts\python.exe experiments\exp006\train_exp006b_multicenter_512.py --epochs 12

# 4. Zero-shot evaluation on locked Messidor-2 & IDRiD (2-view TTA + tuned thresholds)
.\.venv\Scripts\python.exe experiments\exp006\eval_exp006b_zeroshot.py
```
