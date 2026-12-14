#!/usr/bin/env python3
"""
OcuLens AI v5.2 Final Flagship Polish Patcher.

Adds:
  1. Backend DR Lesion Grad-CAM (api_schemas.py, model_manager.py, inference_service.py)
  2. Frontend DR Lesion Focus layer tab + Combined Clinical Impression Banner (api.ts, App.tsx)
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def patch_api_schemas() -> None:
    p = ROOT / "backend/app/schemas/api_schemas.py"
    src = p.read_text(encoding="utf-8")
    if "gradcam_overlay_png_base64" in src:
        print("[SKIP] backend/app/schemas/api_schemas.py already has DR gradcam field.")
        return
    anchor = "    used_tta: bool\n    latency_ms: float"
    repl = "    used_tta: bool\n    latency_ms: float\n    gradcam_overlay_png_base64: Optional[str] = None"
    assert anchor in src, "Could not find DiabeticRetinopathyResult anchor in api_schemas.py"
    p.write_text(src.replace(anchor, repl, 1), encoding="utf-8")
    print("[PATCHED] backend/app/schemas/api_schemas.py")


def patch_model_manager() -> None:
    p = ROOT / "backend/app/ml/model_manager.py"
    src = p.read_text(encoding="utf-8")
    if "_compute_dr_gradcam_b64" in src:
        print("[SKIP] backend/app/ml/model_manager.py already has DR Grad-CAM.")
        return

    helper = """    def _compute_dr_gradcam_b64(self, tensor: Any, proc_rgb: np.ndarray) -> Optional[str]:
        try:
            import base64
            import cv2

            backbone = getattr(self.dr_model, "backbone", self.dr_model)
            target_layer = None
            for m in backbone.modules():
                if isinstance(m, self.torch.nn.Conv2d):
                    target_layer = m
            if target_layer is None:
                return None

            acts: list = []
            grads: list = []

            def fwd_hook(_m, _inp, out):
                acts.append(out.detach())

            def bwd_hook(_m, _gin, gout):
                grads.append(gout[0].detach())

            h1 = target_layer.register_forward_hook(fwd_hook)
            h2 = target_layer.register_full_backward_hook(bwd_hook)
            try:
                self.dr_model.zero_grad(set_to_none=True)
                with self.torch.enable_grad():
                    x = tensor.detach().clone().requires_grad_(True)
                    _icdr_l, ref_l = self.dr_model(x)
                    ref_l.sum().backward()
            finally:
                h1.remove()
                h2.remove()

            if not acts or not grads:
                return None
            a = acts[0][0]
            g = grads[0][0]
            weights = g.mean(dim=(1, 2), keepdim=True)
            cam = self.torch.relu((weights * a).sum(dim=0)).float().cpu().numpy()
            cam_max = float(cam.max())
            if cam_max <= 1e-8:
                return None
            cam = cam / cam_max
            h, w = proc_rgb.shape[:2]
            cam_resized = cv2.resize(cam, (w, h), interpolation=cv2.INTER_CUBIC)
            cam_u8 = np.clip(cam_resized * 255.0, 0, 255).astype(np.uint8)
            heat_bgr = cv2.applyColorMap(cam_u8, cv2.COLORMAP_TURBO)
            heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
            fov = (proc_rgb.mean(axis=2) > 8).astype(np.float32)[:, :, None]
            blended = (proc_rgb.astype(np.float32) * (1.0 - 0.42 * fov) + heat_rgb.astype(np.float32) * (0.42 * fov))
            blended_u8 = np.clip(blended, 0, 255).astype(np.uint8)
            ok, buf = cv2.imencode(".png", cv2.cvtColor(blended_u8, cv2.COLOR_RGB2BGR))
            if not ok:
                return None
            return base64.b64encode(buf.tobytes()).decode("ascii")
        except Exception:
            return None

    def predict_dr(self, rgb_uint8: np.ndarray, use_tta: bool = False, include_gradcam: bool = False) -> Dict[str, Any]:"""

    old_sig = "    def predict_dr(self, rgb_uint8: np.ndarray, use_tta: bool = False) -> Dict[str, Any]:"
    assert old_sig in src, "Could not locate predict_dr signature in model_manager.py"
    src = src.replace(old_sig, helper, 1)

    old_tail = """        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "model_version": self.dr_meta["version_tag"],"""
    new_tail = """        dr_gradcam_b64 = None
        if include_gradcam:
            with self._infer_lock:
                dr_gradcam_b64 = self._compute_dr_gradcam_b64(tensor, proc_rgb)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "model_version": self.dr_meta["version_tag"],
            "gradcam_overlay_png_base64": dr_gradcam_b64,"""
    assert old_tail in src, "Could not locate predict_dr return block in model_manager.py"
    src = src.replace(old_tail, new_tail, 1)

    p.write_text(src, encoding="utf-8")
    print("[PATCHED] backend/app/ml/model_manager.py (added DR Lesion Grad-CAM)")


def patch_inference_service() -> None:
    p = ROOT / "backend/app/services/inference_service.py"
    src = p.read_text(encoding="utf-8")
    old_call = "dr_out = self.models.predict_dr(validated.rgb, use_tta=use_tta)"
    new_call = "dr_out = self.models.predict_dr(validated.rgb, use_tta=use_tta, include_gradcam=include_gradcam)"
    if new_call in src:
        print("[SKIP] backend/app/services/inference_service.py already passes include_gradcam to predict_dr.")
        return
    if old_call in src:
        p.write_text(src.replace(old_call, new_call, 1), encoding="utf-8")
        print("[PATCHED] backend/app/services/inference_service.py")
    else:
        # fallback pattern check
        alt = "self.models.predict_dr(rgb_uint8, use_tta=use_tta)"
        assert alt in src, "Could not locate predict_dr call in inference_service.py"
        p.write_text(src.replace(alt, "self.models.predict_dr(rgb_uint8, use_tta=use_tta, include_gradcam=include_gradcam)", 1), encoding="utf-8")
        print("[PATCHED] backend/app/services/inference_service.py")


def patch_api_ts() -> None:
    p = ROOT / "frontend/src/types/api.ts"
    src = p.read_text(encoding="utf-8")
    if "gradcam_overlay_png_base64" in src:
        print("[SKIP] frontend/src/types/api.ts already has DR gradcam field.")
        return
    anchor = "  used_tta: boolean;\n  latency_ms: number;"
    repl = "  used_tta: boolean;\n  latency_ms: number;\n  gradcam_overlay_png_base64?: string | null;"
    assert anchor in src, "Could not locate DiabeticRetinopathyData in api.ts"
    p.write_text(src.replace(anchor, repl, 1), encoding="utf-8")
    print("[PATCHED] frontend/src/types/api.ts")


def patch_app_tsx() -> None:
    p = ROOT / "frontend/src/App.tsx"
    src = p.read_text(encoding="utf-8")
    changed = False

    if "buildClinicalImpression" not in src:
        imp_anchor = 'import { RiskRing } from "./components/RiskRing";'
        assert imp_anchor in src, "Missing RiskRing import in App.tsx"
        src = src.replace(
            imp_anchor,
            imp_anchor + '\nimport { buildClinicalImpression } from "./utils/clinicalImpression";',
            1,
        )
        changed = True

    # 1. Add dr_gradcam to ViewLayer + layerLabel + image resolver + tab bar
    if '"dr_gradcam"' not in src:
        src = src.replace(
            'type ViewLayer = "original" | "gradcam" | "od_oc_overlay" | "od_oc_mask";',
            'type ViewLayer = "original" | "gradcam" | "dr_gradcam" | "od_oc_overlay" | "od_oc_mask";',
            1,
        )
        src = src.replace(
            'if (layer === "gradcam") return "Grad-CAM Attribution";',
            'if (layer === "gradcam") return "Glaucoma AI Focus";\n  if (layer === "dr_gradcam") return "DR Lesion Focus";',
            1,
        )
        src = src.replace(
            '    if (activeLayer === "gradcam" && analysis.screening?.gradcam?.overlay_png_base64) {\n      return `data:image/png;base64,${analysis.screening.gradcam.overlay_png_base64}`;',
            '    if (activeLayer === "gradcam" && analysis.screening?.gradcam?.overlay_png_base64) {\n      return `data:image/png;base64,${analysis.screening.gradcam.overlay_png_base64}`;\n    }\n    if (activeLayer === "dr_gradcam" && analysis.diabetic_retinopathy?.gradcam_overlay_png_base64) {\n      return `data:image/png;base64,${analysis.diabetic_retinopathy.gradcam_overlay_png_base64}`;',
            1,
        )
        # Add DR Lesion Focus tab right after Glaucoma Grad-CAM tab
        tab_anchor = """                        <button
                          type="button"
                          className={`viewer-tab ${activeLayer === "gradcam" ? "active" : ""}`}
                          disabled={!analysis?.screening?.gradcam?.overlay_png_base64}
                          onClick={() => setActiveLayer("gradcam")}
                        >
                          Grad-CAM
                        </button>"""
        tab_repl = """                        <button
                          type="button"
                          className={`viewer-tab ${activeLayer === "gradcam" ? "active" : ""}`}
                          disabled={!analysis?.screening?.gradcam?.overlay_png_base64}
                          onClick={() => setActiveLayer("gradcam")}
                        >
                          Glaucoma Focus
                        </button>
                        <button
                          type="button"
                          className={`viewer-tab ${activeLayer === "dr_gradcam" ? "active" : ""}`}
                          disabled={!analysis?.diabetic_retinopathy?.gradcam_overlay_png_base64}
                          onClick={() => setActiveLayer("dr_gradcam")}
                        >
                          DR Lesion Focus
                        </button>"""
        if tab_anchor in src:
            src = src.replace(tab_anchor, tab_repl, 1)
        changed = True

    # 2. Render Combined Clinical Impression Banner right at the top of Workstation readout
    if "clinical-impression-banner" not in src:
        readout_anchor = "                    {screening?.abstained && ("
        impression_block = """                    {analysis && (() => {
                      const imp = buildClinicalImpression(analysis);
                      const bgMap = {
                        routine: "rgba(16, 185, 129, 0.1)",
                        review: "rgba(245, 158, 11, 0.12)",
                        urgent: "rgba(244, 63, 94, 0.12)",
                        quality: "rgba(148, 163, 184, 0.14)",
                      };
                      const bdMap = {
                        routine: "#10b981",
                        review: "#f59e0b",
                        urgent: "#f43f5e",
                        quality: "#64748b",
                      };
                      return (
                        <div
                          className="clinical-impression-banner"
                          style={{
                            borderRadius: 14,
                            padding: "13px 16px",
                            marginBottom: 14,
                            background: bgMap[imp.level],
                            borderLeft: `4px solid ${bdMap[imp.level]}`,
                          }}
                        >
                          <div style={{ fontSize: "0.88rem", fontWeight: 800, color: "var(--text)" }}>
                            {imp.headline}
                          </div>
                          <div style={{ fontSize: "0.79rem", color: "var(--text-secondary)", marginTop: 3, lineHeight: 1.45 }}>
                            {imp.summary}
                          </div>
                        </div>
                      );
                    })()}

                    {screening?.abstained && ("""
        assert readout_anchor in src, "Could not locate readout anchor in App.tsx"
        src = src.replace(readout_anchor, impression_block, 1)
        changed = True

    if changed:
        p.write_text(src, encoding="utf-8")
        print("[PATCHED] frontend/src/App.tsx (DR Lesion Focus layer + Clinical Impression Banner)")
    else:
        print("[SKIP] frontend/src/App.tsx already has v5.2 updates.")


def main() -> None:
    patch_api_schemas()
    patch_model_manager()
    patch_inference_service()
    patch_api_ts()
    patch_app_tsx()
    print("\n[OK] OcuLens AI v5.2 (DR Grad-CAM + Clinical Impression) applied cleanly.")


if __name__ == "__main__":
    main()
