"""
OcuLens AI v3 — Stateless FastAPI Backend with /predict & /report (Issue I).

Privacy: Uploaded retinal images are decoded strictly in-memory and NEVER written to disk.
"""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image

from api.schemas import HealthResponse, PredictionResponse
from src.inference.predictor import OcuLensPredictor, RESEARCH_DISCLAIMER
from src.reporting.report_generator import build_research_report


MAX_UPLOAD_BYTES = 15 * 1024 * 1024
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/tiff", "image/bmp", "image/webp"}

app = FastAPI(
    title="OcuLens AI Research Screening API",
    version="0.3.0",
    description="Educational and research ophthalmic AI screening prototype. Not a clinical diagnostic device.",
)

_PREDICTOR: Optional[Any] = None


def set_predictor(predictor: Any) -> None:
    global _PREDICTOR
    _PREDICTOR = predictor


def get_predictor() -> Any:
    global _PREDICTOR
    if _PREDICTOR is None:
        ckpt_env = os.environ.get("OCULENS_CHECKPOINT_PATH")
        iqa_env = os.environ.get("OCULENS_IQA_CHECKPOINT_PATH")
        seg_env = os.environ.get("OCULENS_SEG_CHECKPOINT_PATH")
        if ckpt_env and Path(ckpt_env).exists():
            _PREDICTOR = OcuLensPredictor(
                checkpoint_path=Path(ckpt_env),
                iqa_checkpoint_path=Path(iqa_env) if iqa_env else None,
                seg_checkpoint_path=Path(seg_env) if seg_env else None,
            )
    return _PREDICTOR


async def _decode_upload(file: UploadFile) -> np.ndarray:
    if file.content_type and file.content_type.lower() not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=400, detail=f"Unsupported media type: {file.content_type}")
    raw_bytes = await file.read()
    if len(raw_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded image exceeds 15 MB limit.")
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            return np.array(im.convert("RGB"))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image payload: {exc}")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    pred = get_predictor()
    meta = getattr(pred, "metadata", {}) if pred is not None else {}
    return HealthResponse(
        status="ok",
        model_loaded=pred is not None,
        iqa_model_loaded=bool(meta.get("iqa_model_loaded", False)),
        segmentation_model_loaded=bool(meta.get("segmentation_model_loaded", False)),
        disclaimer=RESEARCH_DISCLAIMER,
    )


@app.get("/model-info")
def model_info() -> dict:
    pred = get_predictor()
    if pred is None:
        return {
            "model_loaded": False,
            "message": "Set OCULENS_CHECKPOINT_PATH to a trained OcuLens checkpoint (.pt) to enable inference.",
            "disclaimer": RESEARCH_DISCLAIMER,
        }
    return {"model_loaded": True, "metadata": getattr(pred, "metadata", {}), "disclaimer": RESEARCH_DISCLAIMER}


@app.post("/predict", response_model=PredictionResponse)
async def predict(
    file: UploadFile = File(...),
    threshold: float = Query(0.5, ge=0.01, le=0.99),
    include_gradcam: bool = Query(True),
) -> PredictionResponse:
    pred = get_predictor()
    if pred is None:
        raise HTTPException(status_code=503, detail="No trained checkpoint loaded. Set OCULENS_CHECKPOINT_PATH.")
    rgb = await _decode_upload(file)
    result = pred.predict_rgb(rgb, threshold=threshold, include_gradcam=include_gradcam)
    return PredictionResponse(**result)


@app.post("/report")
async def research_report(
    file: UploadFile = File(...),
    threshold: float = Query(0.5, ge=0.01, le=0.99),
    include_gradcam: bool = Query(True),
) -> dict:
    """Return a structured research report integrating validated modules only."""
    pred = get_predictor()
    if pred is None:
        raise HTTPException(status_code=503, detail="No trained checkpoint loaded. Set OCULENS_CHECKPOINT_PATH.")
    rgb = await _decode_upload(file)
    result = pred.predict_rgb(rgb, threshold=threshold, include_gradcam=include_gradcam)
    seg_validated = bool(result.get("model_metadata", {}).get("segmentation_model_loaded", False))
    return build_research_report(
        image_id=file.filename or "uploaded_fundus",
        screening_result=result,
        anatomical_result=result.get("anatomical_analysis"),
        segmentation_validated=seg_validated,
    )
