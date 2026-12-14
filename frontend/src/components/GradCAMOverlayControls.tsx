import React, { useState } from "react";
import type { GradCAMData } from "../types/api";

interface GradCAMOverlayControlsProps {
  originalPreviewBase64: string;
  gradcam: GradCAMData;
}

export const GradCAMOverlayControls: React.FC<GradCAMOverlayControlsProps> = ({
  originalPreviewBase64,
  gradcam,
}) => {
  const [opacity, setOpacity] = useState<number>(0.45);
  const hasRawHeatmap = Boolean(gradcam.heatmap_png_base64);

  return (
    <div style={{ marginTop: 12, padding: 12, borderRadius: 10, border: "1px solid var(--border, #e2e8f0)", background: "var(--surface-alt, #f8fafc)" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
        <div style={{ fontSize: "0.78rem", fontWeight: 700 }}>
          Explainability Overlay ({gradcam.method || "Grad-CAM"} · {gradcam.target_layer || "ConvNeXt final stage"})
        </div>
        {hasRawHeatmap && (
          <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: "0.78rem" }}>
            <span>Heatmap Opacity: <strong>{Math.round(opacity * 100)}%</strong></span>
            <input
              type="range"
              min={0}
              max={100}
              value={Math.round(opacity * 100)}
              onChange={(e) => setOpacity(Number(e.target.value) / 100)}
            />
          </label>
        )}
      </div>

      {hasRawHeatmap && (
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10, marginTop: 10 }}>
          <div>
            <div className="muted" style={{ fontSize: "0.72rem", marginBottom: 4 }}>Original Preprocessed Fundus</div>
            <img
              src={`data:image/png;base64,${originalPreviewBase64}`}
              alt="Original preprocessed retinal fundus"
              style={{ width: "100%", borderRadius: 8, display: "block" }}
            />
          </div>
          <div>
            <div className="muted" style={{ fontSize: "0.72rem", marginBottom: 4 }}>Adjustable Heatmap Overlay ({Math.round(opacity * 100)}%)</div>
            <div style={{ position: "relative", width: "100%", borderRadius: 8, overflow: "hidden" }}>
              <img
                src={`data:image/png;base64,${originalPreviewBase64}`}
                alt="Base fundus"
                style={{ width: "100%", display: "block" }}
              />
              <img
                src={`data:image/png;base64,${gradcam.heatmap_png_base64}`}
                alt="Grad-CAM heatmap"
                style={{ position: "absolute", inset: 0, width: "100%", height: "100%", opacity, mixBlendMode: "screen", pointerEvents: "none" }}
              />
            </div>
          </div>
        </div>
      )}

      {gradcam.limitations && gradcam.limitations.length > 0 && (
        <ul className="muted" style={{ margin: "10px 0 0", paddingLeft: 18, fontSize: "0.74rem", lineHeight: 1.45 }}>
          {gradcam.limitations.map((lim, i) => (
            <li key={i}>{lim}</li>
          ))}
        </ul>
      )}
    </div>
  );
};
