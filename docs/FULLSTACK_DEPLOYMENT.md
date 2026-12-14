# OcuLens AI — Full-Stack Local & Cloud Deployment Guide

> **Research Notice:** OcuLens AI is an educational and research retinal analysis prototype. It is not clinically validated or regulator-cleared and must not be used for patient diagnosis.

## 1. Local Development on Windows (RTX 4050 6 GB VRAM)

No Docker required for fast local iteration; SQLite is used automatically if `OCULENS_DATABASE_URL` is not set to PostgreSQL.

### Start FastAPI Backend (CUDA auto-detected, CPU fallback)
```powershell
.\.venv\Scripts\python.exe -m pip install fastapi uvicorn[standard] python-multipart pydantic psycopg2-binary
$env:OCULENS_CLASSIFIER_CHECKPOINT="artifacts\checkpoints\exp003_justraigs_to_chaksu_convnext_tiny_384_best.pt"
$env:OCULENS_SEG_CHECKPOINT="artifacts\checkpoints\od_oc_unet_chaksu_best.pt"
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```
Verify: open `http://localhost:8000/docs` or `http://localhost:8000/health`.

### Start React + TypeScript Frontend
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` (Vite proxies `/api` and `/health` to `http://localhost:8000`).

## 2. Containerized Stack with PostgreSQL (Docker Compose)

Copy `.env.example` to `.env` and customize `POSTGRES_PASSWORD`:

### CPU-only (works on any laptop or cloud VM without GPU)
```powershell
docker compose up --build
```
- Frontend UI: `http://localhost:3000`
- FastAPI Swagger docs: `http://localhost:8000/docs`
- PostgreSQL: `localhost:5432`

### Optional NVIDIA GPU Acceleration (RTX 4050 via WSL2 + NVIDIA Container Toolkit)
```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

## 3. Modest Cloud Deployment Path & Honest Hardware Requirements

- **CPU-only inference (e.g., 2–4 vCPU, 4 GB RAM VM such as Render/Railway/AWS EC2 t3.medium):**
  - ConvNeXt-Tiny (384 px) + OD/OC U-Net (256 px) require ~1.8 GB RAM loaded in memory.
  - Set `OCULENS_DEVICE=cpu` and `OCULENS_MC_PASSES=4` for practical ~1.2–2.5s single-pass latency.
- **GPU-accelerated inference (e.g., NVIDIA L4 / T4 / RTX 4050 6 GB VRAM):**
  - Both models together consume ~1.4 GB VRAM at inference time (`OCULENS_MC_PASSES=8`), achieving <150 ms single-pass latency.
- **Privacy defaults:** `OCULENS_STORE_IMAGES=false` ensures uploaded fundus images are decoded strictly in RAM and never written to disk or PostgreSQL. Only anonymous SHA-256 metadata is stored for `OCULENS_RETENTION_DAYS=30` days with per-record `DELETE /api/v1/history/{request_id}` support.
