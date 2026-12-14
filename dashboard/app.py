"""
OcuLens AI v3 — Streamlit Research Dashboard (Issue I).

Displays only genuinely loaded & validated modules (glaucoma screening, optional
trained RIQA, optional validated OD/OC vCDR, Grad-CAM, uncertainty/abstention,
and downloadable JSON research report).
"""

from __future__ import annotations

import base64
import io
import json
import os

import httpx
import streamlit as st
from PIL import Image


API_URL = os.environ.get("OCULENS_API_URL", "http://127.0.0.1:8000")
st.set_page_config(page_title="OcuLens AI v3 — Research Prototype", layout="wide")

st.title("OcuLens AI — Global Ophthalmic Intelligence Research Prototype")
st.warning(
    "**Research & Educational Prototype Only:** OcuLens AI is NOT a clinical diagnostic system. "
    "Predictions, Grad-CAM overlays, and vCDR estimates do not constitute a medical diagnosis."
)

with st.sidebar:
    st.header("Inference Controls")
    threshold = st.slider("Screening Operating Threshold", 0.05, 0.95, 0.50, 0.01)
    include_gradcam = st.checkbox("Generate Grad-CAM Overlay", value=True)
    st.caption(f"Backend: `{API_URL}`")
    st.markdown("**Privacy:** Uploaded images are decoded in-memory and never stored to disk.")

uploaded = st.file_uploader("Upload a retinal fundus photograph (JPEG / PNG)", type=["jpg", "jpeg", "png", "webp"])

if uploaded is not None:
    col1, col2 = st.columns(2)
    img_bytes = uploaded.getvalue()
    with col1:
        st.subheader("Uploaded Fundus Image")
        st.image(Image.open(io.BytesIO(img_bytes)), use_container_width=True)

    if st.button("Run Calibrated Research Analysis", type="primary"):
        with st.spinner("Running preprocessing, RIQA, MC-Dropout uncertainty, and Grad-CAM..."):
            try:
                resp = httpx.post(
                    f"{API_URL}/predict",
                    params={"threshold": threshold, "include_gradcam": include_gradcam},
                    files={"file": (uploaded.name, img_bytes, uploaded.type or "image/jpeg")},
                    timeout=60.0,
                )
                resp.raise_for_status()
                data = resp.json()

                rep_resp = httpx.post(
                    f"{API_URL}/report",
                    params={"threshold": threshold, "include_gradcam": False},
                    files={"file": (uploaded.name, img_bytes, uploaded.type or "image/jpeg")},
                    timeout=60.0,
                )
                report_json = rep_resp.json() if rep_resp.status_code == 200 else None
            except Exception as exc:
                st.error(f"Inference request failed: {exc}")
                st.stop()

        if data["abstain"]:
            st.error(f"MODEL ABSTAINED — Reasons: {', '.join(data['abstention_reasons'])}")
        else:
            st.info(f"Research Screening Category: **{data['category']}**")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Calibrated RG Probability", f"{data['calibrated_probability']:.3f}")
        m2.metric("Predictive Entropy", f"{data['uncertainty']['predictive_entropy']:.3f}")
        m3.metric("MC-Dropout Std", f"{data['uncertainty']['mc_dropout_std']:.4f}")
        riqa_lbl = data["quality_diagnostics"].get("riqa_class") or "Heuristic Only"
        m4.metric("Image Quality (RIQA)", riqa_lbl)

        if data.get("anatomical_analysis") and data["anatomical_analysis"].get("valid"):
            st.subheader("Validated Anatomical Measurements (OD/OC Segmentation)")
            a1, a2, a3 = st.columns(3)
            a1.metric("Vertical CDR (vCDR)", f"{data['anatomical_analysis']['vcdr']:.3f}")
            a2.metric("Horizontal CDR (hCDR)", f"{data['anatomical_analysis']['hcdr']:.3f}")
            a3.metric("Area CDR (aCDR)", f"{data['anatomical_analysis']['acdr']:.3f}")
        else:
            st.caption("Anatomical OD/OC & vCDR measurements withheld (no validated segmentation checkpoint loaded).")

        if data.get("gradcam_overlay_png_base64"):
            with col2:
                st.subheader("Grad-CAM Saliency Overlay")
                cam_bytes = base64.b64decode(data["gradcam_overlay_png_base64"])
                st.image(Image.open(io.BytesIO(cam_bytes)), use_container_width=True)
                st.caption("Grad-CAM highlights regions influencing model logits; it does not prove a biological lesion.")

        if report_json:
            st.download_button(
                "Download Structured Research Report (JSON)",
                data=json.dumps(report_json, indent=2),
                file_name=f"oculens_report_{uploaded.name}.json",
                mime="application/json",
            )
