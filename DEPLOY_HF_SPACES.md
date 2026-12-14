# Deploying OcuLens AI to Hugging Face Spaces (+ Optional Vercel Frontend)

## Step 1: Upload Your 5 Trained Checkpoints to Hugging Face Hub
Run in PowerShell on your laptop (replace `<YOUR_HF_USER>`):
```powershell
cd "D:\ashu chachu\OcuLens-AI-v3.3.11-VSCode-RTX4050\OcuLens-AI"
.\.venv\Scripts\huggingface-cli.exe login
.\.venv\Scripts\python.exe scripts\upload_checkpoints_to_hf.py --repo-id <YOUR_HF_USER>/oculens-ai-weights
```

## Step 2: Create a Docker Space on Hugging Face
1. Go to https://huggingface.co/new-space
2. Name it `oculens-ai`, select **Docker** (Blank template), **CPU basic (16 GB RAM, Free)**, and create the Space.
3. In Space **Settings → Variables and secrets**, add:
   - Variable: `OCULENS_HF_MODEL_REPO` = `<YOUR_HF_USER>/oculens-ai-weights`
   - (If your weights repo is private) Secret: `HF_TOKEN` = your read token.

## Step 3: Push Code to Your Space (No Heavy `.pt` or Dataset Files Needed)
Clone your Space repo, copy `Dockerfile`, `backend/`, `frontend/`, `src/`, `experiments/exp005/{__init__.py,dg_augmentations.py,train_exp005.py}`, and `scripts/hf_bootstrap_checkpoints.py` into it (skip `data/`, `artifacts/`, `node_modules/`), then `git push`.

Within ~3 minutes, your live public URL (`https://<YOUR_HF_USER>-oculens-ai.hf.space`) serves both the React UI and the full 3-model CNN+ViT Ensemble + Stage-0 Gatekeeper + OD/OC U-Net.

## Optional Step 4: Host the React UI on Vercel
If you also want a custom Vercel URL (`https://oculens-ai.vercel.app`):
1. Import `frontend/` into Vercel (Framework: Vite, Root Directory: `frontend`).
2. Add Environment Variable: `VITE_API_BASE_URL` = `https://<YOUR_HF_USER>-oculens-ai.hf.space`.
3. Deploy — Vercel serves the React UI and calls your Hugging Face Space backend cleanly via CORS.
