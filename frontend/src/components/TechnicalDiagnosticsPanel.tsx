import React from "react";
import type { AnalyzeResponse } from "../types/api";

interface Props {
  analysis: AnalyzeResponse | null;
  onDownloadJson: () => void;
}

function fmt(v: number | null | undefined, digits = 3): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return v.toFixed(digits);
}

function fmtPct(v: number | null | undefined, digits = 1): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return `${(v * 100).toFixed(digits)}%`;
}

export const TechnicalDiagnosticsPanel: React.FC<Props> = ({ analysis, onDownloadJson }) => {
  if (!analysis) {
    return (
      <section className="panel" style={{ marginBottom: 18 }}>
        <div className="panel-header">
          <div>
            <h2 className="panel-title">Live Scan Technical Diagnostics</h2>
            <p className="panel-subtitle">
              Run a retinal scan on the Workstation tab to inspect calibration temperatures, entropy, Laplacian
              sharpness, Grad-CAM border-shortcut telemetry, per-stage latencies, and raw JSON output here.
            </p>
          </div>
          <span className="badge badge-teal">Engineering View</span>
        </div>
      </section>
    );
  }

  const s = analysis.screening;
  const dr = analysis.diabetic_retinopathy;
  const seg = analysis.segmentation;

  return (
    <section className="panel" style={{ marginBottom: 18 }}>
      <div className="panel-header">
        <div>
          <h2 className="panel-title">Live Scan Technical Diagnostics</h2>
          <p className="panel-subtitle mono">
            Req {analysis.request_id.slice(0, 12)} · {analysis.image_width}×{analysis.image_height}{" "}
            {analysis.image_format} · SHA-256 {analysis.image_sha256.slice(0, 14)} · {analysis.device.toUpperCase()}
          </p>
        </div>
        <button type="button" className="btn-secondary" onClick={onDownloadJson}>
          Export Raw JSON
        </button>
      </div>

      <div className="grid-2" style={{ gap: 14 }}>
        <div>
          <div className="divider-label" style={{ marginTop: 0 }}>
            Calibration, Uncertainty &amp; Latency
          </div>
          <div className="mini-stats" style={{ gridTemplateColumns: "repeat(3, 1fr)" }}>
            <div className="mini-stat">
              <div className="mini-stat-label">Glaucoma Temp (T)</div>
              <div className="mini-stat-val">{fmt(s?.temperature, 3)}</div>
            </div>
            <div className="mini-stat">
              <div className="mini-stat-label">Pred. Entropy</div>
              <div className="mini-stat-val">{fmt(s?.uncertainty?.predictive_entropy, 4)}</div>
            </div>
            <div className="mini-stat">
              <div className="mini-stat-label">MC-Dropout Std</div>
              <div className="mini-stat-val">{fmt(s?.uncertainty?.mc_dropout_std, 4)}</div>
            </div>
            <div className="mini-stat">
              <div className="mini-stat-label">DR T_ICDR / T_Ref</div>
              <div className="mini-stat-val">
                {dr ? `${fmt(dr.temperature_icdr, 2)} / ${fmt(dr.temperature_referable, 2)}` : "—"}
              </div>
            </div>
            <div className="mini-stat">
              <div className="mini-stat-label">Expected ICDR</div>
              <div className="mini-stat-val">{dr ? fmt(dr.expected_grade, 2) : "—"}</div>
            </div>
            <div className="mini-stat">
              <div className="mini-stat-label">Operating Cutoff</div>
              <div className="mini-stat-val">{s ? `${fmt(s.threshold_used, 2)} (${s.used_tta ? `${s.tta_views}× TTA` : "1×"})` : "—"}</div>
            </div>
          </div>

          <div className="mini-stats" style={{ marginTop: 10, gridTemplateColumns: "repeat(4, 1fr)" }}>
            <div className="mini-stat">
              <div className="mini-stat-label">Total Latency</div>
              <div className="mini-stat-val">{analysis.total_latency_ms.toFixed(0)} ms</div>
            </div>
            <div className="mini-stat">
              <div className="mini-stat-label">Glaucoma</div>
              <div className="mini-stat-val">{s ? `${s.latency_ms.toFixed(0)} ms` : "—"}</div>
            </div>
            <div className="mini-stat">
              <div className="mini-stat-label">OD/OC U-Net</div>
              <div className="mini-stat-val">{seg ? `${seg.latency_ms.toFixed(0)} ms` : "—"}</div>
            </div>
            <div className="mini-stat">
              <div className="mini-stat-label">DR 512px</div>
              <div className="mini-stat-val">{dr ? `${dr.latency_ms.toFixed(0)} ms` : "—"}</div>
            </div>
          </div>
        </div>

        <div>
          <div className="divider-label" style={{ marginTop: 0 }}>
            Optical Signal &amp; Attribution Telemetry
          </div>
          <div className="quality-list">
            <div className="quality-item">
              <div>
                <div className="quality-item-label">Sharpness (Laplacian Var)</div>
                <div className="quality-item-val">{fmt(s?.quality_diagnostics?.laplacian_var, 1)}</div>
              </div>
              <span className="badge badge-teal">Stage-0</span>
            </div>
            <div className="quality-item">
              <div>
                <div className="quality-item-label">Fundus Illumination (Luma)</div>
                <div className="quality-item-val">{fmt(s?.quality_diagnostics?.fg_mean_luma, 1)}</div>
              </div>
              <span className="badge badge-teal">FOV</span>
            </div>
            <div className="quality-item">
              <div>
                <div className="quality-item-label">Field Coverage (FG Frac)</div>
                <div className="quality-item-val">{fmtPct(s?.quality_diagnostics?.fg_fraction, 1)}</div>
              </div>
              <span className="badge badge-teal">Mask</span>
            </div>
            <div className="quality-item">
              <div>
                <div className="quality-item-label">Grad-CAM Border Attention</div>
                <div className="quality-item-val">{fmtPct(s?.gradcam?.border_attention_fraction, 1)}</div>
              </div>
              <span className={s?.gradcam?.border_shortcut_warning ? "badge badge-warn" : "badge badge-low"}>
                {s?.gradcam?.border_shortcut_warning ? "Border Warn" : "Optic Focus"}
              </span>
            </div>
          </div>
          <div className="optical-meta" style={{ marginTop: 10 }}>
            <span>Glaucoma: {s?.model_version || "—"}</span>
            <span>DR: {dr?.model_version || "—"}</span>
          </div>
        </div>
      </div>
    </section>
  );
};
