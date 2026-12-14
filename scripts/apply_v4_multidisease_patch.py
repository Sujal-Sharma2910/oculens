#!/usr/bin/env python3
"""
OcuLens AI v4.0 Multi-Disease Patcher.

Safely upgrades an existing OcuLens AI repo in-place (creating .v3.bak backups) to:
  - Load & serve EXP006b (512px) or EXP006 (384px) Diabetic Retinopathy alongside Glaucoma + OD/OC U-Net
  - Expose calibrated 5-stage ICDR + Referable DR + VT-DR on POST /api/v1/analyze
  - Include experiments/exp006/ and DR checkpoint in Modal & Hugging Face Hub scripts
  - Enable Multi-Disease DR card, Bilateral OD/OS Comparison tab, and 1-Click Clinical PDF Export in React UI
"""

from __future__ import annotations

import shutil
from pathlib import Path


def patch_file(path: Path, marker: str, replacements: list[tuple[str, str]]) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Expected file missing: {path}")
    text = path.read_text(encoding="utf-8")
    if marker in text:
        print(f"[SKIP] {path} already patched ({marker}).")
        return
    backup = path.with_suffix(path.suffix + ".v3.bak")
    if not backup.exists():
        shutil.copy2(path, backup)
    updated = text
    for old, new in replacements:
        if old not in updated:
            raise RuntimeError(f"Patch anchor not found in {path}:\n{old[:120]}")
        updated = updated.replace(old, new, 1)
    path.write_text(updated, encoding="utf-8")
    print(f"[PATCHED] {path}")


def main() -> None:
    root = Path(".").resolve()

    # 1. backend/app/core/config.py
    patch_file(
        root / "backend/app/core/config.py",
        "dr_checkpoint:",
        [
            ('    app_version: str = "2.0.0"', '    app_version: str = "4.0.0"'),
            (
                '    segmentation_checkpoint: Optional[Path] = field(\n'
                '        default_factory=lambda: (\n'
                '            Path(os.environ["OCULENS_SEG_CHECKPOINT"])\n'
                '            if os.environ.get("OCULENS_SEG_CHECKPOINT")\n'
                '            else Path("artifacts/checkpoints/od_oc_unet_chaksu_best.pt")\n'
                '        )\n'
                '    )',
                '    segmentation_checkpoint: Optional[Path] = field(\n'
                '        default_factory=lambda: (\n'
                '            Path(os.environ["OCULENS_SEG_CHECKPOINT"])\n'
                '            if os.environ.get("OCULENS_SEG_CHECKPOINT")\n'
                '            else Path("artifacts/checkpoints/od_oc_unet_chaksu_best.pt")\n'
                '        )\n'
                '    )\n'
                '    dr_checkpoint: Optional[Path] = field(\n'
                '        default_factory=lambda: (\n'
                '            Path(os.environ["OCULENS_DR_CHECKPOINT"])\n'
                '            if os.environ.get("OCULENS_DR_CHECKPOINT")\n'
                '            else (\n'
                '                Path("experiments/exp006/artifacts/exp006b_dr_multicenter_convnext_tiny_512_best.pt")\n'
                '                if Path("experiments/exp006/artifacts/exp006b_dr_multicenter_convnext_tiny_512_best.pt").is_file()\n'
                '                else Path("experiments/exp006/artifacts/exp006_dr_convnext_tiny_384_best.pt")\n'
                '            )\n'
                '        )\n'
                '    )',
            ),
        ],
    )

    # 2. backend/app/schemas/api_schemas.py
    patch_file(
        root / "backend/app/schemas/api_schemas.py",
        "class DiabeticRetinopathySchema",
        [
            (
                "    classifier_loaded: bool\n    segmentation_loaded: bool",
                "    classifier_loaded: bool\n    segmentation_loaded: bool\n    dr_loaded: bool = False",
            ),
            (
                "class AnalyzeResponse(BaseModel):",
                "class DiabeticRetinopathySchema(BaseModel):\n"
                "    model_version: str\n"
                "    input_resolution: int\n"
                "    icdr_grade: int = Field(..., ge=0, le=4)\n"
                "    icdr_grade_label: str\n"
                "    expected_grade: float\n"
                "    referable_dr_probability: float = Field(..., ge=0.0, le=1.0)\n"
                "    vt_dr_probability: float = Field(..., ge=0.0, le=1.0)\n"
                "    icdr_probabilities: List[float]\n"
                "    temperature_icdr: float\n"
                "    temperature_referable: float\n"
                "    used_tta: bool\n"
                "    latency_ms: float\n\n\n"
                "class AnalyzeResponse(BaseModel):",
            ),
            (
                "    screening: Optional[ScreeningSchema] = None\n    segmentation: Optional[SegmentationSchema] = None",
                "    screening: Optional[ScreeningSchema] = None\n"
                "    segmentation: Optional[SegmentationSchema] = None\n"
                "    diabetic_retinopathy: Optional[DiabeticRetinopathySchema] = None",
            ),
        ],
    )

    # 3. backend/app/ml/model_manager.py
    dr_loader_block = """
        # 4. Load Diabetic Retinopathy (EXP006b / EXP006) checkpoint
        dr_path = self.settings.dr_checkpoint
        if dr_path and dr_path.exists():
            try:
                from experiments.exp006.train_exp006_dr_convnext import DualHeadDRModel
                from src.training.recovery import safe_torch_load

                dckpt = safe_torch_load(dr_path, map_location=self.device)
                dr_backbone = str(dckpt.get("backbone", "convnext_tiny.fb_in22k_ft_in1k_384"))
                self.dr_size = int(dckpt.get("image_size", 512))
                dr_model = DualHeadDRModel(backbone_name=dr_backbone, pretrained=False).to(self.device)
                dr_model.load_state_dict(dckpt["state_dict"])
                dr_model.eval()
                self.dr_model = dr_model
                self.dr_temp_icdr = float(dckpt.get("temperature_icdr", 1.0))
                self.dr_temp_ref = float(dckpt.get("temperature_referable", 1.0))
                self.dr_ordinal_thresholds = list(dckpt.get("ordinal_thresholds", [0.5, 1.5, 2.5, 3.5]))
                self.dr_meta = {
                    "version_tag": str(dckpt.get("model_version", "exp006b_dr_multicenter_convnext_tiny_512_v1")),
                    "backbone": dr_backbone,
                    "checkpoint_name": dr_path.name,
                    "input_resolution": self.dr_size,
                    "temperature_icdr": self.dr_temp_icdr,
                    "temperature_referable": self.dr_temp_ref,
                    "device": self.device,
                }
                status["dr_loaded"] = True
                logger.info("Loaded Diabetic Retinopathy checkpoint", extra={"extra_data": self.dr_meta})
            except Exception as exc:
                msg = f"Failed to load DR checkpoint '{dr_path}': {exc}"
                status["warnings"].append(msg)
                logger.error(msg)

        return status"""

    dr_predict_method = """
    def predict_dr(self, rgb_uint8: np.ndarray, use_tta: bool = False) -> Dict[str, Any]:
        if not self.dr_loaded or self.dr_meta is None:
            raise RuntimeError("Diabetic Retinopathy model is not loaded.")

        t0 = time.perf_counter()
        proc_rgb = preprocess_fundus_rgb(rgb_uint8, PreprocessConfig(image_size=self.dr_size, crop_fov=True))
        tensor = self.torch.from_numpy(to_model_tensor_np(proc_rgb)).unsqueeze(0).to(self.device)

        with self._infer_lock:
            self.dr_model.eval()
            with self.torch.no_grad():
                icdr_1, ref_1 = self.dr_model(tensor)
                if use_tta:
                    icdr_2, ref_2 = self.dr_model(self.torch.flip(tensor, dims=[3]))
                    icdr_logits = 0.5 * (icdr_1 + icdr_2)
                    ref_logit = 0.5 * (ref_1 + ref_2)
                else:
                    icdr_logits, ref_logit = icdr_1, ref_1

        icdr_np = icdr_logits.float().cpu().numpy()[0]
        ref_val = float(ref_logit.float().cpu().numpy()[0])

        probs_5 = self.torch.softmax(self.torch.from_numpy(icdr_np / self.dr_temp_icdr), dim=-1).numpy()
        ref_head = float(sigmoid_np(np.array([ref_val / self.dr_temp_ref]))[0])
        ref_icdr = float(probs_5[2:].sum())
        ref_prob = float(np.clip(0.5 * ref_head + 0.5 * ref_icdr, 0.0, 1.0))
        vt_prob = float(np.clip(probs_5[3:].sum(), 0.0, 1.0))
        exp_grade = float((probs_5 * np.arange(5, dtype=np.float32)).sum())

        t0_c, t1_c, t2_c, t3_c = sorted(self.dr_ordinal_thresholds)
        grade = 0
        if exp_grade >= t0_c:
            grade = 1
        if exp_grade >= t1_c:
            grade = 2
        if exp_grade >= t2_c:
            grade = 3
        if exp_grade >= t3_c:
            grade = 4

        labels = ["No DR", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "Proliferative DR"]
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "model_version": self.dr_meta["version_tag"],
            "input_resolution": self.dr_size,
            "icdr_grade": grade,
            "icdr_grade_label": labels[grade],
            "expected_grade": round(exp_grade, 4),
            "referable_dr_probability": round(ref_prob, 5),
            "vt_dr_probability": round(vt_prob, 5),
            "icdr_probabilities": [round(float(p), 5) for p in probs_5.tolist()],
            "temperature_icdr": round(self.dr_temp_icdr, 4),
            "temperature_referable": round(self.dr_temp_ref, 4),
            "used_tta": bool(use_tta),
            "latency_ms": latency_ms,
        }
"""

    patch_file(
        root / "backend/app/ml/model_manager.py",
        "def predict_dr(",
        [
            (
                "        self.seg_model: Any = None\n"
                "        self.seg_meta: Optional[Dict[str, Any]] = None\n"
                "        self.seg_size: int = 256",
                "        self.seg_model: Any = None\n"
                "        self.seg_meta: Optional[Dict[str, Any]] = None\n"
                "        self.seg_size: int = 256\n\n"
                "        self.dr_model: Any = None\n"
                "        self.dr_meta: Optional[Dict[str, Any]] = None\n"
                "        self.dr_size: int = 512\n"
                "        self.dr_temp_icdr: float = 1.0\n"
                "        self.dr_temp_ref: float = 1.0\n"
                "        self.dr_ordinal_thresholds: List[float] = [0.5, 1.5, 2.5, 3.5]",
            ),
            (
                "    @property\n    def segmentation_loaded(self) -> bool:\n        return self.seg_model is not None",
                "    @property\n    def segmentation_loaded(self) -> bool:\n        return self.seg_model is not None\n\n"
                "    @property\n    def dr_loaded(self) -> bool:\n        return self.dr_model is not None",
            ),
            (
                '            "segmentation_loaded": False,\n            "warnings": [],',
                '            "segmentation_loaded": False,\n            "dr_loaded": False,\n            "warnings": [],',
            ),
            (
                "        return status\n\n    def record_telemetry",
                dr_loader_block + "\n\n    def record_telemetry",
            ),
            (
                '            "disclaimer": RESEARCH_DISCLAIMER,\n        }',
                '            "disclaimer": RESEARCH_DISCLAIMER,\n        }\n' + dr_predict_method,
            ),
        ],
    )

    # 4. backend/app/services/inference_service.py
    patch_file(
        root / "backend/app/services/inference_service.py",
        "diabetic_retinopathy",
        [
            (
                "        screening_out: Optional[Dict[str, Any]] = None\n        seg_out: Optional[Dict[str, Any]] = None",
                "        screening_out: Optional[Dict[str, Any]] = None\n"
                "        seg_out: Optional[Dict[str, Any]] = None\n"
                "        dr_out: Optional[Dict[str, Any]] = None",
            ),
            (
                "            if run_segmentation and self.models.segmentation_loaded:\n"
                "                seg_out = self.models.segment_od_oc(validated.rgb)",
                "            if run_segmentation and self.models.segmentation_loaded:\n"
                "                seg_out = self.models.segment_od_oc(validated.rgb)\n"
                "            if run_screening and self.models.dr_loaded and not (screening_out and screening_out.get('abstained')):\n"
                "                dr_out = self.models.predict_dr(validated.rgb, use_tta=use_tta)",
            ),
            (
                '            "screening": screening_out,\n            "segmentation": seg_out,',
                '            "screening": screening_out,\n'
                '            "segmentation": seg_out,\n'
                '            "diabetic_retinopathy": dr_out,',
            ),
        ],
    )

    # 5. backend/app/api/routes.py
    patch_file(
        root / "backend/app/api/routes.py",
        "dr_loaded=",
        [
            (
                "        classifier_loaded=state.models.classifier_loaded,\n"
                "        segmentation_loaded=state.models.segmentation_loaded,",
                "        classifier_loaded=state.models.classifier_loaded,\n"
                "        segmentation_loaded=state.models.segmentation_loaded,\n"
                "        dr_loaded=state.models.dr_loaded,",
            )
        ],
    )

    # 6. scripts/hf_bootstrap_checkpoints.py & scripts/upload_checkpoints_to_hf.py
    patch_file(
        root / "scripts/hf_bootstrap_checkpoints.py",
        "exp006b_dr_multicenter_convnext_tiny_512_best.pt",
        [
            (
                '    "od_oc_unet_chaksu_best.pt": Path(\n'
                '        "artifacts/checkpoints/od_oc_unet_chaksu_best.pt"\n'
                '    ),',
                '    "od_oc_unet_chaksu_best.pt": Path(\n'
                '        "artifacts/checkpoints/od_oc_unet_chaksu_best.pt"\n'
                '    ),\n'
                '    "exp006b_dr_multicenter_convnext_tiny_512_best.pt": Path(\n'
                '        "experiments/exp006/artifacts/exp006b_dr_multicenter_convnext_tiny_512_best.pt"\n'
                '    ),',
            )
        ],
    )

    patch_file(
        root / "scripts/upload_checkpoints_to_hf.py",
        "exp006b_dr_multicenter_convnext_tiny_512_best.pt",
        [
            (
                '    Path("artifacts/checkpoints/od_oc_unet_chaksu_best.pt"),',
                '    Path("artifacts/checkpoints/od_oc_unet_chaksu_best.pt"),\n'
                '    Path("experiments/exp006/artifacts/exp006b_dr_multicenter_convnext_tiny_512_best.pt"),',
            )
        ],
    )

    # 7. modal_app.py
    patch_file(
        root / "modal_app.py",
        "experiments/exp006/od_oc_postprocess.py",
        [
            (
                '    .add_local_file(\n'
                '        "scripts/hf_bootstrap_checkpoints.py",\n'
                '        remote_path="/app/scripts/hf_bootstrap_checkpoints.py",\n'
                '    )',
                '    .add_local_file("experiments/exp006/__init__.py", remote_path="/app/experiments/exp006/__init__.py")\n'
                '    .add_local_file("experiments/exp006/train_exp006_dr_convnext.py", remote_path="/app/experiments/exp006/train_exp006_dr_convnext.py")\n'
                '    .add_local_file("experiments/exp006/od_oc_postprocess.py", remote_path="/app/experiments/exp006/od_oc_postprocess.py")\n'
                '    .add_local_file(\n'
                '        "scripts/hf_bootstrap_checkpoints.py",\n'
                '        remote_path="/app/scripts/hf_bootstrap_checkpoints.py",\n'
                '    )',
            )
        ],
    )

    # 8. frontend/src/types/api.ts
    patch_file(
        root / "frontend/src/types/api.ts",
        "export interface DiabeticRetinopathyData",
        [
            (
                "  classifier_loaded: boolean;\n  segmentation_loaded: boolean;",
                "  classifier_loaded: boolean;\n  segmentation_loaded: boolean;\n  dr_loaded?: boolean;",
            ),
            (
                "export interface AnalyzeResponse {",
                "export interface DiabeticRetinopathyData {\n"
                "  model_version: string;\n"
                "  input_resolution: number;\n"
                "  icdr_grade: number;\n"
                "  icdr_grade_label: string;\n"
                "  expected_grade: number;\n"
                "  referable_dr_probability: number;\n"
                "  vt_dr_probability: number;\n"
                "  icdr_probabilities: number[];\n"
                "  temperature_icdr: number;\n"
                "  temperature_referable: number;\n"
                "  used_tta: boolean;\n"
                "  latency_ms: number;\n"
                "}\n\n"
                "export interface AnalyzeResponse {",
            ),
            (
                "  screening: ScreeningData | null;\n  segmentation: SegmentationData | null;",
                "  screening: ScreeningData | null;\n"
                "  segmentation: SegmentationData | null;\n"
                "  diabetic_retinopathy?: DiabeticRetinopathyData | null;",
            ),
        ],
    )

    # 9. frontend/src/App.tsx
    patch_file(
        root / "frontend/src/App.tsx",
        "DiabeticRetinopathyCard",
        [
            (
                'import { apiClient, getApiBaseUrl, setApiBaseUrl } from "./api/client";',
                'import { apiClient, getApiBaseUrl, setApiBaseUrl } from "./api/client";\n'
                'import { BilateralWorkspace } from "./components/BilateralWorkspace";\n'
                'import { DiabeticRetinopathyCard } from "./components/DiabeticRetinopathyCard";\n'
                'import { openClinicalPdfReport } from "./utils/clinicalPdfReport";',
            ),
            (
                'type TabKey = "analyze" | "overview" | "evaluations" | "models";',
                'type TabKey = "analyze" | "bilateral" | "overview" | "evaluations" | "models";',
            ),
            (
                '              className={`nav-pill ${tab === "analyze" ? "active" : ""}`}\n'
                '              onClick={() => setTab("analyze")}\n'
                '            >\n'
                '              Workstation\n'
                '            </button>',
                '              className={`nav-pill ${tab === "analyze" ? "active" : ""}`}\n'
                '              onClick={() => setTab("analyze")}\n'
                '            >\n'
                '              Workstation\n'
                '            </button>\n'
                '            <button\n'
                '              type="button"\n'
                '              className={`nav-pill ${tab === "bilateral" ? "active" : ""}`}\n'
                '              onClick={() => setTab("bilateral")}\n'
                '            >\n'
                '              Bilateral OD/OS\n'
                '            </button>',
            ),
            (
                "                    {segmentation && (",
                "                    <DiabeticRetinopathyCard dr={analysis.diabetic_retinopathy} />\n\n                    {segmentation && (",
            ),
            (
                '                      <button type="button" className="btn-secondary" onClick={() => window.print()}>\n'
                '                        Print / Save PDF Report\n'
                '                      </button>',
                '                      <button\n'
                '                        type="button"\n'
                '                        className="btn-secondary"\n'
                '                        onClick={() => openClinicalPdfReport({ caseId, laterality, single: analysis })}\n'
                '                      >\n'
                '                        Export Clinical PDF Report\n'
                '                      </button>',
            ),
            (
                '        {tab === "overview" && (',
                '        {tab === "bilateral" && (\n'
                '          <BilateralWorkspace\n'
                '            caseId={caseId}\n'
                '            threshold={threshold}\n'
                '            useTta={useTta}\n'
                '            includeGradcam={includeGradcam}\n'
                '            includeSegmentation={includeSegmentation}\n'
                '          />\n'
                '        )}\n\n'
                '        {tab === "overview" && (',
            ),
        ],
    )

    print("\n[SUCCESS] OcuLens AI v4.0 Multi-Disease patch applied cleanly!")


if __name__ == "__main__":
    main()
