"""
OcuLens AI — Serverless 24/7 FastAPI Backend on Modal (Free Starter: $30/mo credits, scale-to-zero).

Deploy:
  1. pip install modal
  2. modal setup
  3. Create the `oculens-hf` Modal secret with HF_TOKEN, OCULENS_API_KEY, and
     OCULENS_DATABASE_URL (a managed PostgreSQL connection string).
  4. modal deploy modal_app.py

Production startup intentionally fails when durable PostgreSQL or an API key is
not configured. See docs/PRODUCTION_HARDENING.md for the full configuration.
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

APP_NAME = "oculens-ai-backend"
HF_WEIGHTS_REPO = os.environ.get("OCULENS_HF_MODEL_REPO", "Sujal0912/oculens-ai-weights")

IGNORE_PATTERNS = ["**/__pycache__", "**/*.pyc", "**/*.pt", "**/*.pth", "artifacts/**"]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0", "libgomp1")
    .pip_install(
        "torch",
        "torchvision",
        extra_index_url="https://download.pytorch.org/whl/cpu",
    )
    .pip_install(
        "fastapi",
        "uvicorn[standard]",
        "python-multipart",
        "pydantic",
        "timm",
        "opencv-python-headless",
        "pillow",
        "numpy",
        "pandas",
        "pyyaml",
        "huggingface_hub",
        "scipy",
        "scikit-learn",
        "psycopg2-binary>=2.9.9",
    )
    .env(
        {
            "OCULENS_ENV": "production",
            "OCULENS_CORS_ORIGINS": "https://oculens-ai.vercel.app",
            "OCULENS_REQUIRE_API_KEY": "true",
            "OCULENS_ALLOW_PUBLIC_DEMO": "true",
            "OCULENS_ALLOW_EPHEMERAL_DB": "true",
            "OCULENS_DATABASE_URL": "sqlite:////tmp/oculens_app.db",
            "OCULENS_MC_PASSES": "4",
            "OCULENS_HF_MODEL_REPO": HF_WEIGHTS_REPO,
            "HF_HOME": "/tmp/hf_cache",
        }
    )
    .add_local_dir("backend", remote_path="/app/backend", ignore=IGNORE_PATTERNS)
    .add_local_dir("src", remote_path="/app/src", ignore=IGNORE_PATTERNS)
    .add_local_file("experiments/__init__.py", remote_path="/app/experiments/__init__.py")
    .add_local_file("experiments/exp005/__init__.py", remote_path="/app/experiments/exp005/__init__.py")
    .add_local_file(
        "experiments/exp005/dg_augmentations.py",
        remote_path="/app/experiments/exp005/dg_augmentations.py",
    )
    .add_local_file(
        "experiments/exp005/train_exp005.py",
        remote_path="/app/experiments/exp005/train_exp005.py",
    )
    .add_local_file("experiments/exp006/__init__.py", remote_path="/app/experiments/exp006/__init__.py")
    .add_local_file("experiments/exp006/train_exp006_dr_convnext.py", remote_path="/app/experiments/exp006/train_exp006_dr_convnext.py")
    .add_local_file("experiments/exp006/od_oc_postprocess.py", remote_path="/app/experiments/exp006/od_oc_postprocess.py")
    .add_local_file(
        "scripts/hf_bootstrap_checkpoints.py",
        remote_path="/app/scripts/hf_bootstrap_checkpoints.py",
    )
)

weights_volume = modal.Volume.from_name("oculens-weights-cache", create_if_missing=True)
app = modal.App(APP_NAME, image=image)


@app.function(
    cpu=4.0,
    memory=8192,
    scaledown_window=120,
    secrets=[modal.Secret.from_name("oculens-hf")],
    volumes={"/weights": weights_volume},
)
@modal.asgi_app()
def fastapi_app():
    import shutil
    import sys

    os.chdir("/app")
    if "/app" not in sys.path:
        sys.path.insert(0, "/app")

    from scripts.hf_bootstrap_checkpoints import CHECKPOINT_MAP

    token = os.environ.get("HF_TOKEN", "").strip() or None
    repo_id = os.environ.get("OCULENS_HF_MODEL_REPO", HF_WEIGHTS_REPO).strip()

    # Cache checkpoints in persistent Modal Volume so cold starts don't re-download 580 MB
    vol_dir = Path("/weights")
    vol_dir.mkdir(parents=True, exist_ok=True)
    updated_vol = False

    from huggingface_hub import hf_hub_download

    for remote_name, local_rel in CHECKPOINT_MAP.items():
        local_path = Path("/app") / local_rel
        if local_path.is_file():
            continue
        local_path.parent.mkdir(parents=True, exist_ok=True)
        vol_cached = vol_dir / remote_name
        if not vol_cached.is_file():
            downloaded = hf_hub_download(repo_id=repo_id, filename=remote_name, token=token)
            shutil.copy2(downloaded, vol_cached)
            updated_vol = True
        shutil.copy2(vol_cached, local_path)

    if updated_vol:
        weights_volume.commit()

    from backend.app.main import create_app

    return create_app(load_models_on_startup=True)

