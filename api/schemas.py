"""
OcuLens AI v3 — Backward-Compatible Pydantic Schemas (Issue I).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class UncertaintyMetrics(BaseModel):
    predictive_entropy: float = Field(..., ge=0.0)
    mc_dropout_std: float = Field(..., ge=0.0)
    mc_passes: int = Field(..., ge=1)


class QualityDiagnostics(BaseModel):
    laplacian_var: float
    fg_mean_luma: float
    fg_fraction: float
    riqa_source: str = "heuristic_diagnostics_only"
    riqa_class: Optional[str] = None
    riqa_probabilities: Optional[Dict[str, float]] = None


class PredictionResponse(BaseModel):
    category: str
    calibrated_probability: float = Field(..., ge=0.0, le=1.0)
    uncertainty: UncertaintyMetrics
    abstain: bool
    abstention_reasons: List[str]
    quality_diagnostics: QualityDiagnostics
    anatomical_analysis: Optional[Dict[str, Any]] = None
    gradcam_overlay_png_base64: Optional[str] = None
    gradcam_border_audit: Optional[Dict[str, Any]] = None
    model_metadata: Dict[str, Any]
    disclaimer: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    iqa_model_loaded: bool = False
    segmentation_model_loaded: bool = False
    disclaimer: str
