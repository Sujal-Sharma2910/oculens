"""Service layer orchestrating image validation, ML inference, telemetry, and privacy-safe DB logging."""

from __future__ import annotations

import time
import uuid
from typing import Any, Dict, Optional

from backend.app.core.config import RESEARCH_DISCLAIMER, Settings
from backend.app.core.logging_config import get_logger
from backend.app.database.repository import DatabaseRepository
from backend.app.ml.model_manager import ModelManager
from backend.app.utils.image_validation import encode_rgb_png_base64, validate_and_decode_image
from src.data.preprocessing import PreprocessConfig, preprocess_fundus_rgb

logger = get_logger("oculens.service")


class InferenceService:
    def __init__(self, settings: Settings, repo: DatabaseRepository, model_manager: ModelManager) -> None:
        self.settings = settings
        self.repo = repo
        self.models = model_manager

    def run_analysis(
        self,
        raw_bytes: bytes,
        content_type: Optional[str],
        run_screening: bool = True,
        run_segmentation: bool = True,
        threshold: Optional[float] = None,
        use_tta: bool = False,
        include_gradcam: bool = True,
        case_id: Optional[str] = None,
        eye_laterality: Optional[str] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        validated = validate_and_decode_image(
            raw_bytes=raw_bytes,
            content_type=content_type,
            max_bytes=self.settings.max_upload_bytes,
            min_dim=self.settings.min_image_dim,
            max_dim=self.settings.max_image_dim,
            max_pixels=self.settings.max_image_pixels,
        )

        if run_screening and not self.models.classifier_loaded:
            self.models.record_telemetry(0.0, is_error=True)
            raise RuntimeError("Glaucoma screening checkpoint is not loaded on this server.")
        if run_segmentation and not run_screening and not self.models.segmentation_loaded:
            self.models.record_telemetry(0.0, is_error=True)
            raise RuntimeError("OD/OC segmentation checkpoint is not loaded on this server.")

        request_id = str(uuid.uuid4())
        screening_out: Optional[Dict[str, Any]] = None
        seg_out: Optional[Dict[str, Any]] = None
        dr_out: Optional[Dict[str, Any]] = None

        try:
            if run_screening:
                screening_out = self.models.predict_glaucoma(
                    validated.rgb,
                    threshold=threshold,
                    use_tta=use_tta,
                    include_gradcam=include_gradcam,
                )
            quality_suitable = True
            if screening_out and isinstance(screening_out.get("quality_diagnostics"), dict):
                quality_suitable = bool(screening_out["quality_diagnostics"].get("suitable", True))
            if quality_suitable and run_segmentation and self.models.segmentation_loaded:
                seg_out = self.models.segment_od_oc(validated.rgb)
            if run_screening and self.models.dr_loaded and not (screening_out and screening_out.get('abstained')):
                dr_out = self.models.predict_dr(validated.rgb, use_tta=use_tta, include_gradcam=include_gradcam)
        except Exception as exc:
            self.models.record_telemetry(0.0, is_error=True)
            self.repo.log_event("ERROR", "inference_error", str(exc), {"request_id": request_id})
            raise

        preview_rgb = preprocess_fundus_rgb(validated.rgb, PreprocessConfig(image_size=384, crop_fov=True))
        total_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.models.record_telemetry(total_latency_ms, is_error=False)

        task_name = (
            "combined"
            if (screening_out and seg_out)
            else ("glaucoma_screening" if screening_out else "od_oc_segmentation")
        )
        model_ver = (
            screening_out["model_version"]
            if screening_out
            else (seg_out["model_version"] if seg_out else "unknown")
        )
        vcdr = None
        if seg_out and isinstance(seg_out.get("morphology"), dict):
            vcdr = seg_out["morphology"].get("vertical_cdr")

        # Persist ONLY privacy-safe metadata (NEVER raw retinal images or patient PII)
        self.repo.record_inference(
            {
                "request_id": request_id,
                "image_sha256": validated.sha256,
                "image_width": validated.width,
                "image_height": validated.height,
                "task": task_name,
                "model_version": model_ver,
                "device": self.models.device,
                "used_tta": bool(use_tta),
                "include_gradcam": bool(include_gradcam and screening_out is not None),
                "include_segmentation": bool(seg_out is not None),
                "calibrated_probability": screening_out["calibrated_probability"] if screening_out else None,
                "threshold_used": screening_out["threshold_used"] if screening_out else None,
                "screening_category": screening_out["screening_category"] if screening_out else None,
                "abstained": screening_out["abstained"] if screening_out else False,
                "abstention_reasons": screening_out["abstention_reasons"] if screening_out else [],
                "od_cup_to_disc_ratio": float(vcdr) if vcdr is not None else None,
                "latency_ms": total_latency_ms,
            }
        )

        logger.info(
            "Completed inference request",
            extra={
                "extra_data": {
                    "request_id": request_id,
                    "task": task_name,
                    "latency_ms": total_latency_ms,
                    "used_tta": use_tta,
                }
            },
        )

        privacy_notice = (
            f"Uploaded image was processed strictly in-memory and discarded immediately. "
            f"Only anonymous SHA-256 metadata is retained for {self.settings.retention_days} days and can be deleted via DELETE /api/v1/history/{request_id}."
        )

        response_payload = {
            "request_id": request_id,
            "case_id": case_id,
            "image_sha256": validated.sha256,
            "image_width": validated.width,
            "image_height": validated.height,
            "image_format": validated.image_format,
            "device": self.models.device,
            "total_latency_ms": total_latency_ms,
            "original_preview_png_base64": encode_rgb_png_base64(preview_rgb),
            "screening": screening_out,
            "segmentation": seg_out,
            "diabetic_retinopathy": dr_out,
            "privacy_notice": privacy_notice,
            "disclaimer": RESEARCH_DISCLAIMER,
        }
        if case_id:
            updated_case = self.repo.update_case_from_analysis(
                case_id, response_payload, eye_laterality=eye_laterality
            )
            response_payload["case_id"] = updated_case["case_id"]
        return response_payload
