# OcuLens AI v4.0 — Multi-Disease (Glaucoma + DR) + Bilateral OD/OS + Clinical PDF Deployment

Run this PowerShell sequence once `EXP006b` finishes training:

```powershell
Set-Location "D:\ashu chachu\OcuLens-AI-v3.3.11-VSCode-RTX4050\OcuLens-AI"

# 1. Extract v4.0 upgrade zip & apply backend + frontend patches
tar -xf (Join-Path $env:USERPROFILE "Downloads\OcuLens-AI-v4.0-MultiDisease-Deploy.zip") -C "."
.\.venv\Scripts\python.exe scripts\apply_v4_multidisease_patch.py

# 2. Upload the new EXP006b DR checkpoint (~106 MB) to Hugging Face Hub
.\.venv\Scripts\python.exe scripts\upload_checkpoints_to_hf.py --repo-id Sujal0912/oculens-ai-weights --private

# 3. Redeploy Modal FastAPI Backend (now serves Glaucoma + DR + cleaned OD/OC U-Net)
.\.venv\Scripts\modal.exe deploy modal_app.py

# 4. Build & verify React frontend locally, then push to Vercel
Set-Location "frontend"
npm run build
npx vercel --prod
```
