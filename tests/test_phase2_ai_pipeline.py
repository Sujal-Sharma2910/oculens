"""Automated tests for Phase 2 AI Pipeline Hardening (IQA, Checkpoint Audit, Uncertainty, Validation)."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from backend.app.ml.checkpoint_audit import (
    CheckpointIntegrityError,
    audit_checkpoint_state_dict,
    infer_architecture_family_from_keys,
)
from backend.app.ml.image_quality import assess_retinal_image_quality
from backend.app.ml.uncertainty import evaluate_screening_uncertainty
from backend.app.utils.image_validation import ImageValidationError, validate_and_decode_image


def _make_synthetic_fundus(size: int = 512) -> np.ndarray:
    """Create a sharp, well-illuminated synthetic circular fundus-like RGB image for deterministic tests."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    yy, xx = np.ogrid[:size, :size]
    cy, cx = size // 2, size // 2
    r = int(size * 0.44)
    mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2

    # Warm retinal background gradient
    grad = np.clip(140 - 0.15 * np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2), 60, 180)
    img[mask, 0] = np.clip(grad[mask] + 35, 0, 255).astype(np.uint8)
    img[mask, 1] = np.clip(grad[mask] - 20, 0, 255).astype(np.uint8)
    img[mask, 2] = np.clip(grad[mask] - 55, 0, 255).astype(np.uint8)

    # Optic disc bright circle + dark vessel lines for realistic contrast & sharpness
    cv2.circle(img, (int(size * 0.62), int(size * 0.48)), int(size * 0.08), (235, 200, 130), -1)
    for angle in range(0, 360, 25):
        rad = np.deg2rad(angle)
        x2 = int(size * 0.62 + np.cos(rad) * size * 0.34)
        y2 = int(size * 0.48 + np.sin(rad) * size * 0.34)
        cv2.line(img, (int(size * 0.62), int(size * 0.48)), (x2, y2), (75, 25, 20), 3)
    img[~mask] = 0
    return img


def test_iqa_accepts_good_retinal_image() -> None:
    rgb = _make_synthetic_fundus(512)
    qa = assess_retinal_image_quality(rgb, gatekeeper_result={"valid_fundus_probability": 0.98, "threshold": 0.5, "passed": True})
    assert qa.suitable is True
    assert qa.grade == "good"
    assert qa.blocking_codes == []


def test_iqa_rejects_blurry_image() -> None:
    rgb = _make_synthetic_fundus(512)
    blurry = cv2.GaussianBlur(rgb, (41, 41), 15.0)
    qa = assess_retinal_image_quality(blurry)
    assert qa.suitable is False
    assert qa.grade == "unusable"
    assert "low_image_sharpness" in qa.blocking_codes


def test_iqa_rejects_dark_underexposed_image() -> None:
    rgb = np.full((512, 512, 3), 12, dtype=np.uint8)
    qa = assess_retinal_image_quality(rgb)
    assert qa.suitable is False
    assert "poor_illumination_dark" in qa.blocking_codes


def test_iqa_rejects_overexposed_image() -> None:
    rgb = np.full((512, 512, 3), 252, dtype=np.uint8)
    qa = assess_retinal_image_quality(rgb)
    assert qa.suitable is False
    assert "poor_illumination_overexposed" in qa.blocking_codes


def test_iqa_rejects_low_contrast_flat_image() -> None:
    rgb = np.full((512, 512, 3), 120, dtype=np.uint8)
    qa = assess_retinal_image_quality(rgb)
    assert qa.suitable is False
    assert "low_contrast" in qa.blocking_codes


def test_iqa_rejects_extreme_aspect_ratio_and_small_fov() -> None:
    strip = np.zeros((100, 400, 3), dtype=np.uint8)
    strip[:, :40] = 150
    qa = assess_retinal_image_quality(strip)
    assert qa.suitable is False
    assert "incomplete_fov_aspect_ratio" in qa.blocking_codes
    assert "insufficient_retinal_foreground" in qa.blocking_codes


def test_iqa_rejects_stage0_non_fundus() -> None:
    rgb = _make_synthetic_fundus(512)
    qa = assess_retinal_image_quality(rgb, gatekeeper_result={"valid_fundus_probability": 0.04, "threshold": 0.5, "passed": False})
    assert qa.suitable is False
    assert "stage0_non_fundus_or_ungradable" in qa.blocking_codes


def test_image_validation_rejects_corrupted_and_unsupported_inputs() -> None:
    with pytest.raises(ImageValidationError) as exc_empty:
        validate_and_decode_image(b"", content_type="image/png")
    assert exc_empty.value.status_code == 400

    with pytest.raises(ImageValidationError) as exc_corrupt:
        validate_and_decode_image(b"not-a-real-image-payload", content_type="image/jpeg")
    assert exc_corrupt.value.status_code == 400

    with pytest.raises(ImageValidationError) as exc_mime:
        validate_and_decode_image(b"1234", content_type="application/pdf")
    assert exc_mime.value.status_code == 415

    # Valid PNG bytes round-trip
    buf = io.BytesIO()
    Image.fromarray(_make_synthetic_fundus(256)).save(buf, format="PNG")
    out = validate_and_decode_image(buf.getvalue(), content_type="image/png")
    assert out.width == 256 and out.height == 256 and out.image_format == "PNG"


def test_checkpoint_audit_detects_resnet_vs_convnext_mismatch() -> None:
    convnext_sd = {
        "backbone.stem.0.weight": None,
        "backbone.stages.0.blocks.0.conv_dw.weight": None,
        "backbone.stages.3.blocks.2.mlp.fc1.weight": None,
    }
    assert infer_architecture_family_from_keys(convnext_sd.keys()) == "convnext"

    # Correct declaration passes
    ok = audit_checkpoint_state_dict(
        ckpt_path=Path("exp004_convnext_tiny_384_best.pt"),
        declared_architecture="convnext_tiny",
        state_dict=convnext_sd,
        experiment_id="exp004_convnext_tiny",
        input_resolution=384,
        strict=True,
    )
    assert ok.status == "verified"
    assert ok.inferred_family == "convnext"

    # Hard mismatch (declared resnet50, actual convnext) raises CheckpointIntegrityError
    with pytest.raises(CheckpointIntegrityError):
        audit_checkpoint_state_dict(
            ckpt_path=Path("exp001_resnet50_best.pt"),
            declared_architecture="resnet50",
            state_dict=convnext_sd,
            experiment_id="exp001_resnet50",
            input_resolution=384,
            strict=True,
        )

    # Misleading experiment name with correct declared architecture produces explicit warning
    warn = audit_checkpoint_state_dict(
        ckpt_path=Path("exp001_resnet50_best.pt"),
        declared_architecture="convnext_tiny",
        state_dict=convnext_sd,
        experiment_id="exp001_resnet50",
        input_resolution=384,
        strict=True,
    )
    assert warn.status == "warning"
    assert any("Naming mismatch" in w for w in warn.warnings)


def test_uncertainty_referral_triggers_on_borderline_and_disagreement() -> None:
    # Confident low-risk case
    u_ok = evaluate_screening_uncertainty(
        mean_prob=0.06,
        mc_probs=[0.05, 0.06, 0.07, 0.06],
        member_probs=[0.05, 0.06, 0.07],
        threshold=0.50,
        predictive_entropy=0.22,
    )
    assert u_ok.confidence_tier == "high"
    assert u_ok.requires_human_review is False

    # Borderline probability + high ensemble disagreement triggers human review
    u_rev = evaluate_screening_uncertainty(
        mean_prob=0.47,
        mc_probs=[0.44, 0.48, 0.50, 0.46],
        member_probs=[0.22, 0.51, 0.68],
        threshold=0.50,
        predictive_entropy=0.49,
    )
    assert u_rev.confidence_tier in {"moderate", "low"}
    assert u_rev.requires_human_review is True
    assert any("Ensemble model disagreement" in r for r in u_rev.review_reasons)
    assert any("Borderline screening score" in r for r in u_rev.review_reasons)
