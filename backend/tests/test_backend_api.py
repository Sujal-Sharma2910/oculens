"""Comprehensive unit & integration tests for the OcuLens AI FastAPI backend."""

from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.core.config import GRADCAM_DISCLAIMER, RESEARCH_DISCLAIMER, Settings
from backend.app.database.repository import DatabaseRepository
from backend.app.main import create_app
from backend.app.ml.model_manager import ModelManager, render_segmentation_visuals
from backend.app.utils.image_validation import (
    ImageValidationError,
    encode_rgb_png_base64,
    validate_and_decode_image,
)
from src.data.preprocessing import PreprocessConfig, preprocess_fundus_rgb


def _make_synthetic_fundus_bytes(size: int = 256, fmt: str = "PNG") -> bytes:
    yy, xx = np.ogrid[:size, :size]
    cy, cx = size / 2.0, size / 2.0
    r = size * 0.44
    mask = ((yy - cy) ** 2 + (xx - cx) ** 2) <= r ** 2
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[mask] = (185, 85, 45)
    # Bright optic disc region
    disc = ((yy - cy) ** 2 + (xx - cx * 1.15) ** 2) <= (size * 0.11) ** 2
    img[disc] = (235, 195, 120)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format=fmt)
    return buf.getvalue()


class StubModelManager(ModelManager):
    """Deterministic lightweight ModelManager for API/DB integration tests without GPU/PyTorch."""

    def __init__(self, settings: Settings, with_classifier: bool = True, with_seg: bool = True) -> None:
        super().__init__(settings)
        self.device = "cpu"
        if with_classifier:
            self.classifier_model = object()
            self.classifier_meta = {
                "version_tag": "exp003-convnext-tiny-384-v1",
                "architecture": "convnext_tiny",
                "checkpoint_name": "exp003_justraigs_to_chaksu_convnext_tiny_384_best.pt",
                "input_resolution": 384,
                "temperature": 0.75625,
                "recommended_threshold": 0.56,
                "best_epoch": 2,
                "device": "cpu",
            }
        if with_seg:
            self.seg_model = object()
            self.seg_meta = {
                "version_tag": "od-oc-unet-256-chaksu-v1",
                "architecture": "od_oc_unet",
                "checkpoint_name": "od_oc_unet_chaksu_best.pt",
                "input_resolution": 256,
                "best_epoch": 24,
                "device": "cpu",
            }

    def predict_glaucoma(
        self,
        rgb_uint8: np.ndarray,
        threshold: Optional[float] = None,
        use_tta: bool = False,
        include_gradcam: bool = True,
    ) -> Dict[str, Any]:
        thr = float(threshold if threshold is not None else 0.56)
        prob = 0.7421 if use_tta else 0.7185
        proc = preprocess_fundus_rgb(rgb_uint8, PreprocessConfig(image_size=384, crop_fov=True))
        return {
            "model_version": "exp003-convnext-tiny-384-v1",
            "architecture": "convnext_tiny",
            "checkpoint_name": "exp003_justraigs_to_chaksu_convnext_tiny_384_best.pt",
            "input_resolution": 384,
            "calibrated_probability": prob,
            "temperature": 0.75625,
            "threshold_used": thr,
            "screening_category": "elevated_screening_score" if prob >= thr else "below_threshold_screening_score",
            "used_tta": bool(use_tta),
            "tta_views": 4 if use_tta else 1,
            "uncertainty": {"predictive_entropy": 0.31, "mc_dropout_std": 0.03, "mc_passes": 8},
            "abstained": False,
            "abstention_reasons": [],
            "quality_diagnostics": {"laplacian_var": 85.0, "fg_mean_luma": 110.0, "fg_fraction": 0.72},
            "gradcam": (
                {
                    "overlay_png_base64": encode_rgb_png_base64(proc),
                    "border_attention_fraction": 0.06,
                    "border_shortcut_warning": False,
                    "disclaimer": GRADCAM_DISCLAIMER,
                }
                if include_gradcam
                else None
            ),
            "latency_ms": 12.4,
        }

    def segment_od_oc(self, rgb_uint8: np.ndarray) -> Dict[str, Any]:
        proc = preprocess_fundus_rgb(rgb_uint8, PreprocessConfig(image_size=256, crop_fov=False))
        od = np.zeros((256, 256), dtype=np.uint8)
        oc = np.zeros((256, 256), dtype=np.uint8)
        od[90:166, 90:166] = 1
        oc[110:146, 110:146] = 1
        mask_rgb, overlay_rgb = render_segmentation_visuals(proc, od, oc)
        return {
            "model_version": "od-oc-unet-256-chaksu-v1",
            "input_resolution": 256,
            "mask_png_base64": encode_rgb_png_base64(mask_rgb),
            "overlay_png_base64": encode_rgb_png_base64(overlay_rgb),
            "original_resized_png_base64": encode_rgb_png_base64(proc),
            "morphology": {
                "vertical_cdr": 0.4737,
                "horizontal_cdr": 0.4737,
                "area_cdr": 0.2244,
                "od_area_px": 5776,
                "oc_area_px": 1296,
            },
            "latency_ms": 8.1,
            "disclaimer": RESEARCH_DISCLAIMER,
        }


class TestOcuLensBackendAPI(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="oculens_backend_test_")
        self.db_url = f"sqlite:///{Path(self._tmp.name) / 'test.db'}"
        self.settings = Settings(database_url=self.db_url, retention_days=30, store_uploaded_images=False)
        self.repo = DatabaseRepository(self.db_url, retention_days=30)
        self.mgr = StubModelManager(self.settings)
        self.app = create_app(
            settings=self.settings,
            repo=self.repo,
            model_manager=self.mgr,
            load_models_on_startup=False,
        )
        self.client = TestClient(self.app)
        self.fundus_png = _make_synthetic_fundus_bytes(256, "PNG")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_image_validation_rejects_bad_payloads(self) -> None:
        with self.assertRaises(ImageValidationError) as ctx:
            validate_and_decode_image(b"", content_type="image/png")
        self.assertEqual(ctx.exception.status_code, 400)

        with self.assertRaises(ImageValidationError) as ctx:
            validate_and_decode_image(b"not-an-image", content_type="text/plain")
        self.assertEqual(ctx.exception.status_code, 415)

        with self.assertRaises(ImageValidationError) as ctx:
            validate_and_decode_image(b"corrupt-bytes", content_type="image/png")
        self.assertEqual(ctx.exception.status_code, 400)

        tiny = _make_synthetic_fundus_bytes(32, "PNG")
        with self.assertRaises(ImageValidationError) as ctx:
            validate_and_decode_image(tiny, content_type="image/png", min_dim=64)
        self.assertEqual(ctx.exception.status_code, 400)

        valid = validate_and_decode_image(self.fundus_png, content_type="image/png")
        self.assertEqual((valid.width, valid.height), (256, 256))
        self.assertEqual(len(valid.sha256), 64)

    def test_preprocessing_determinism(self) -> None:
        v = validate_and_decode_image(self.fundus_png, content_type="image/png")
        cfg = PreprocessConfig(image_size=384, crop_fov=True)
        p1 = preprocess_fundus_rgb(v.rgb, cfg)
        p2 = preprocess_fundus_rgb(v.rgb, cfg)
        self.assertEqual(p1.shape, (384, 384, 3))
        self.assertTrue(np.array_equal(p1, p2))

    def test_health_and_model_metadata_and_evaluations(self) -> None:
        with self.client as c:
            h = c.get("/health")
            self.assertEqual(h.status_code, 200)
            hd = h.json()
            self.assertEqual(hd["status"], "ok")
            self.assertTrue(hd["database_connected"])
            self.assertTrue(hd["classifier_loaded"])
            self.assertTrue(hd["segmentation_loaded"])
            self.assertFalse(hd["store_uploaded_images"])

            m = c.get("/api/v1/models")
            self.assertEqual(m.status_code, 200)
            md = m.json()
            self.assertGreaterEqual(len(md["registered_models"]), 3)
            self.assertTrue(any(x["active_in_memory"] for x in md["registered_models"]))

            ev = c.get("/api/v1/evaluations")
            self.assertEqual(ev.status_code, 200)
            splits = {r["split_type"] for r in ev.json()["runs"]}
            self.assertEqual(splits, {"validation", "calibration", "official_test"})

            ev_csv = c.get("/api/v1/evaluations/export?format=csv&split_type=official_test")
            self.assertEqual(ev_csv.status_code, 200)
            self.assertIn("exp003_chaksu_official_test_single_pass", ev_csv.text)

    def test_analyze_predict_segment_and_privacy_history_controls(self) -> None:
        with self.client as c:
            res = c.post(
                "/api/v1/analyze?use_tta=true&include_gradcam=true&include_segmentation=true",
                files={"file": ("fundus.png", self.fundus_png, "image/png")},
            )
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertTrue(body["screening"]["used_tta"])
            self.assertEqual(body["screening"]["tta_views"], 4)
            self.assertIn("MODEL-ATTRIBUTION AID ONLY", body["screening"]["gradcam"]["disclaimer"])
            self.assertIn("mask_png_base64", body["segmentation"])
            self.assertIn("overlay_png_base64", body["segmentation"])
            req_id = body["request_id"]

            # Dedicated /predict and /segment endpoints
            r_pred = c.post("/api/v1/predict", files={"file": ("f.png", self.fundus_png, "image/png")})
            self.assertEqual(r_pred.status_code, 200)
            self.assertIsNotNone(r_pred.json()["screening"])
            self.assertIsNone(r_pred.json()["segmentation"])

            r_seg = c.post("/api/v1/segment", files={"file": ("f.png", self.fundus_png, "image/png")})
            self.assertEqual(r_seg.status_code, 200)
            self.assertIsNone(r_seg.json()["screening"])
            self.assertIsNotNone(r_seg.json()["segmentation"])

            # History lists 3 metadata records (zero raw images stored)
            hist = c.get("/api/v1/history").json()
            self.assertEqual(hist["total"], 3)
            self.assertFalse(hist["store_uploaded_images"])

            # Delete single record + clear remaining
            d1 = c.delete(f"/api/v1/history/{req_id}")
            self.assertEqual(d1.status_code, 200)
            self.assertEqual(c.get("/api/v1/history").json()["total"], 2)

            d_all = c.delete("/api/v1/history")
            self.assertEqual(d_all.status_code, 200)
            self.assertEqual(d_all.json()["deleted_count"], 2)
            self.assertEqual(c.get("/api/v1/history").json()["total"], 0)

    def test_error_handling_unloaded_models_and_bad_upload(self) -> None:
        empty_mgr = StubModelManager(self.settings, with_classifier=False, with_seg=False)
        app2 = create_app(
            settings=self.settings,
            repo=self.repo,
            model_manager=empty_mgr,
            load_models_on_startup=False,
        )
        with TestClient(app2) as c:
            r503 = c.post("/api/v1/predict", files={"file": ("f.png", self.fundus_png, "image/png")})
            self.assertEqual(r503.status_code, 503)

            r415 = c.post("/api/v1/predict", files={"file": ("doc.txt", b"hello", "text/plain")})
            self.assertEqual(r415.status_code, 415)


if __name__ == "__main__":
    unittest.main()
