"""
OcuLens AI — Pre-Inference Retinal Image Quality Assessment (IQA).

Evaluates uploaded retinal fundus images strictly before clinical screening inference:
  - Sharpness / focus (Laplacian variance inside retinal foreground)
  - Illumination & exposure (foreground luminance, dark/underexposed & clipped/overexposed fractions)
  - Contrast (foreground RMS contrast and P95-P05 dynamic range)
  - Field-of-view completeness (retinal foreground fraction & aspect ratio)
  - Resolution adequacy (minimum screening dimension)
  - Optional Stage-0 neural fundus gatekeeper probability

Produces a structured, actionable assessment so unusable images are never forced
through a definitive glaucoma or DR screening decision.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import cv2
import numpy as np


@dataclass(frozen=True)
class QualityThresholds:
    min_laplacian_var: float = 12.0
    borderline_laplacian_var: float = 25.0
    min_fg_fraction: float = 0.25
    min_fg_luma: float = 28.0
    max_fg_luma: float = 225.0
    max_dark_fraction: float = 0.65
    max_overexposed_fraction: float = 0.35
    min_rms_contrast: float = 16.0
    min_dynamic_range: float = 45.0
    max_aspect_ratio: float = 2.2
    min_recommended_dim: int = 224


@dataclass(frozen=True)
class QualityIssue:
    code: str
    severity: str  # "blocking" | "warning"
    metric: str
    value: float
    threshold: float
    message: str


@dataclass
class QualityAssessment:
    suitable: bool
    grade: str  # "good" | "borderline" | "unusable"
    laplacian_var: float
    fg_mean_luma: float
    fg_fraction: float
    rms_contrast: float
    dynamic_range: float
    dark_pixel_fraction: float
    overexposed_fraction: float
    aspect_ratio: float
    min_dimension: int
    stage0_gatekeeper: Optional[Dict[str, Any]] = None
    issues: List[QualityIssue] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        return payload

    @property
    def blocking_codes(self) -> List[str]:
        return [i.code for i in self.issues if i.severity == "blocking"]

    @property
    def warning_codes(self) -> List[str]:
        return [i.code for i in self.issues if i.severity == "warning"]


def assess_retinal_image_quality(
    rgb_uint8: np.ndarray,
    gatekeeper_result: Optional[Dict[str, Any]] = None,
    thresholds: QualityThresholds = QualityThresholds(),
) -> QualityAssessment:
    """Compute objective, deterministic retinal image quality diagnostics."""
    if rgb_uint8.ndim != 3 or rgb_uint8.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB uint8 array, got shape {rgb_uint8.shape}")

    h, w = int(rgb_uint8.shape[0]), int(rgb_uint8.shape[1])
    min_dim = min(h, w)
    aspect_ratio = float(max(h, w) / max(1, min_dim))

    gray = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2GRAY)
    fg_mask = gray > 10
    fg_fraction = float(fg_mask.mean())

    # Evaluate metrics inside the retinal foreground when present; otherwise full frame
    eval_pixels = gray[fg_mask] if fg_mask.any() else gray.reshape(-1)
    fg_mean_luma = float(eval_pixels.mean()) if eval_pixels.size > 0 else 0.0
    rms_contrast = float(eval_pixels.std()) if eval_pixels.size > 0 else 0.0
    if eval_pixels.size > 0:
        p05, p95 = np.percentile(eval_pixels, [5, 95])
        dynamic_range = float(p95 - p05)
        dark_fraction = float((eval_pixels < 18).mean())
        overexposed_fraction = float((eval_pixels > 245).mean())
    else:
        dynamic_range = 0.0
        dark_fraction = 1.0
        overexposed_fraction = 0.0

    # Compute sharpness on resized 384px copy so Laplacian variance is resolution-invariant
    gray_384 = cv2.resize(gray, (384, 384), interpolation=cv2.INTER_AREA)
    lap = cv2.Laplacian(gray_384, cv2.CV_64F)
    fg_384 = gray_384 > 10
    lap_vals = lap[fg_384] if fg_384.any() else lap.reshape(-1)
    laplacian_var = float(lap_vals.var()) if lap_vals.size > 0 else 0.0

    issues: List[QualityIssue] = []

    if gatekeeper_result is not None and not gatekeeper_result.get("passed", True):
        prob = float(gatekeeper_result.get("valid_fundus_probability", 0.0))
        thr = float(gatekeeper_result.get("threshold", 0.5))
        issues.append(
            QualityIssue(
                code="stage0_non_fundus_or_ungradable",
                severity="blocking",
                metric="valid_fundus_probability",
                value=round(prob, 4),
                threshold=round(thr, 4),
                message=(
                    f"Stage-0 gatekeeper flagged this upload as non-fundus or ungradable "
                    f"(fundus confidence {prob:.1%} < {thr:.0%}). Upload a centered retinal fundus photograph."
                ),
            )
        )

    if fg_fraction < thresholds.min_fg_fraction:
        issues.append(
            QualityIssue(
                code="insufficient_retinal_foreground",
                severity="blocking",
                metric="fg_fraction",
                value=round(fg_fraction, 4),
                threshold=thresholds.min_fg_fraction,
                message=(
                    f"Incomplete retinal field of view (visible fundus area {fg_fraction:.0%} "
                    f"< {thresholds.min_fg_fraction:.0%}). Recapture with full retinal illumination."
                ),
            )
        )

    if aspect_ratio > thresholds.max_aspect_ratio:
        issues.append(
            QualityIssue(
                code="incomplete_fov_aspect_ratio",
                severity="blocking",
                metric="aspect_ratio",
                value=round(aspect_ratio, 3),
                threshold=thresholds.max_aspect_ratio,
                message=(
                    f"Extreme aspect ratio ({aspect_ratio:.2f}:1) indicates a cropped strip or non-retinal image. "
                    "Provide an uncropped retinal fundus frame."
                ),
            )
        )

    if fg_mean_luma < thresholds.min_fg_luma or dark_fraction > thresholds.max_dark_fraction:
        issues.append(
            QualityIssue(
                code="poor_illumination_dark",
                severity="blocking",
                metric="fg_mean_luma",
                value=round(fg_mean_luma, 2),
                threshold=thresholds.min_fg_luma,
                message=(
                    f"Image is severely underexposed (mean luminance {fg_mean_luma:.1f}, "
                    f"{dark_fraction:.0%} dark pixels). Increase fundus camera flash/illumination."
                ),
            )
        )

    if fg_mean_luma > thresholds.max_fg_luma or overexposed_fraction > thresholds.max_overexposed_fraction:
        issues.append(
            QualityIssue(
                code="poor_illumination_overexposed",
                severity="blocking",
                metric="overexposed_fraction",
                value=round(overexposed_fraction, 4),
                threshold=thresholds.max_overexposed_fraction,
                message=(
                    f"Image is severely overexposed ({overexposed_fraction:.0%} clipped pixels, "
                    f"mean luminance {fg_mean_luma:.1f}). Reduce flash intensity to preserve optic disc detail."
                ),
            )
        )

    if rms_contrast < thresholds.min_rms_contrast or dynamic_range < thresholds.min_dynamic_range:
        issues.append(
            QualityIssue(
                code="low_contrast",
                severity="blocking",
                metric="rms_contrast",
                value=round(rms_contrast, 2),
                threshold=thresholds.min_rms_contrast,
                message=(
                    f"Low retinal contrast (RMS contrast {rms_contrast:.1f}, dynamic range {dynamic_range:.1f}). "
                    "Media opacity, haze, or poor exposure may obscure retinal vessels and optic disc margins."
                ),
            )
        )

    if laplacian_var < thresholds.min_laplacian_var:
        issues.append(
            QualityIssue(
                code="low_image_sharpness",
                severity="blocking",
                metric="laplacian_var",
                value=round(laplacian_var, 2),
                threshold=thresholds.min_laplacian_var,
                message=(
                    f"Image is too blurry for reliable screening (sharpness score {laplacian_var:.1f} "
                    f"< {thresholds.min_laplacian_var:.1f}). Refocus on the optic disc and macula."
                ),
            )
        )
    elif laplacian_var < thresholds.borderline_laplacian_var:
        issues.append(
            QualityIssue(
                code="borderline_sharpness",
                severity="warning",
                metric="laplacian_var",
                value=round(laplacian_var, 2),
                threshold=thresholds.borderline_laplacian_var,
                message=(
                    f"Mild focus softness detected (sharpness score {laplacian_var:.1f}). "
                    "Interpret fine retinal structures with caution."
                ),
            )
        )

    if min_dim < thresholds.min_recommended_dim:
        issues.append(
            QualityIssue(
                code="low_resolution",
                severity="warning",
                metric="min_dimension",
                value=float(min_dim),
                threshold=float(thresholds.min_recommended_dim),
                message=(
                    f"Low image resolution ({w}x{h}px; recommended >= {thresholds.min_recommended_dim}px). "
                    "Fine microaneurysms or cup margins may be lost."
                ),
            )
        )

    has_blocking = any(i.severity == "blocking" for i in issues)
    has_warning = any(i.severity == "warning" for i in issues)
    grade = "unusable" if has_blocking else ("borderline" if has_warning else "good")

    return QualityAssessment(
        suitable=not has_blocking,
        grade=grade,
        laplacian_var=round(laplacian_var, 3),
        fg_mean_luma=round(fg_mean_luma, 3),
        fg_fraction=round(fg_fraction, 4),
        rms_contrast=round(rms_contrast, 3),
        dynamic_range=round(dynamic_range, 3),
        dark_pixel_fraction=round(dark_fraction, 4),
        overexposed_fraction=round(overexposed_fraction, 4),
        aspect_ratio=round(aspect_ratio, 3),
        min_dimension=min_dim,
        stage0_gatekeeper=gatekeeper_result,
        issues=issues,
    )
