# Multi-stage Dockerfile for Hugging Face Spaces (serves React UI + FastAPI CUDA/CPU Backend on port 7860)

# --- Stage 1: Build React Production Bundle ---
FROM node:20-slim AS frontend-builder
WORKDIR /build/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN echo '/// <reference types="vite/client" />' > src/vite-env.d.ts
RUN npm run build

# --- Stage 2: Python ML Runtime (FastAPI + PyTorch + Ensemble + Gatekeeper) ---
FROM python:3.11-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/tmp/hf_cache \
    OCULENS_ENV=production \
    OCULENS_DATABASE_URL=sqlite:////tmp/oculens_app.db \
    OCULENS_MC_PASSES=4 \
    OCULENS_CORS_ORIGINS=*

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
      torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir \
      fastapi uvicorn[standard] python-multipart pydantic \
      timm opencv-python-headless pillow numpy pandas pyyaml \
      huggingface_hub scipy scikit-learn

COPY backend/ ./backend/
COPY src/ ./src/
COPY experiments/__init__.py ./experiments/__init__.py
COPY experiments/exp005/__init__.py ./experiments/exp005/__init__.py
COPY experiments/exp005/dg_augmentations.py ./experiments/exp005/dg_augmentations.py
COPY experiments/exp005/train_exp005.py ./experiments/exp005/train_exp005.py
COPY scripts/hf_bootstrap_checkpoints.py ./scripts/hf_bootstrap_checkpoints.py
COPY --from=frontend-builder /build/frontend/dist ./frontend/dist

RUN mkdir -p /app/artifacts/checkpoints /tmp/hf_cache && chmod -R 777 /app/artifacts /tmp/hf_cache

EXPOSE 7860

CMD ["sh", "-c", "python scripts/hf_bootstrap_checkpoints.py && exec uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
