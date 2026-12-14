import React from "react";
import type { HealthResponse, ModelsInfoResponse, OverviewStatsResponse } from "../types/api";

interface OverviewDashboardProps {
  health: HealthResponse | null;
  models: ModelsInfoResponse | null;
  overview: OverviewStatsResponse | null;
  onNavigate: (tab: "analyze" | "cases" | "models" | "evaluations" | "settings") => void;
}

export const OverviewDashboard: React.FC<OverviewDashboardProps> = ({
  health,
  models,
  overview,
  onNavigate,
}) => {
  const activeCls = (models?.active_classifier || {}) as Record<string, unknown>;
  const activeDr = (models?.active_dr || {}) as Record<string, unknown>;
  const activeSeg = (models?.active_segmentation || {}) as Record<string, unknown>;

  return (
    <section className="stack-lg">
      <div className="panel" style={{ padding: "22px 24px" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 12 }}>
          <div>
            <div className="eyebrow" style={{ fontSize: "0.72rem", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.08em", color: "var(--accent, #0f766e)" }}>
              Ophthalmic AI Platform Overview
            </div>
            <h2 style={{ margin: "4px 0 6px", fontSize: "1.35rem" }}>
              Screening Activity &amp; System Telemetry
            </h2>
            <p className="muted" style={{ margin: 0, fontSize: "0.86rem" }}>
              Live metrics sourced directly from the FastAPI inference engine and relational database.
            </p>
          </div>
          <div style={{ display: "flex", gap: 10 }}>
            <button type="button" className="btn btn-primary" onClick={() => onNavigate("analyze")}>
              + New Screening
            </button>
            <button type="button" className="btn btn-ghost" onClick={() => onNavigate("cases")}>
              Screening History
            </button>
          </div>
        </div>
      </div>

      <div className="kpi-grid" style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(190px, 1fr))", gap: 14 }}>
        <div className="panel" style={{ padding: 18 }}>
          <div className="muted" style={{ fontSize: "0.76rem", fontWeight: 600 }}>Total Screenings</div>
          <div style={{ fontSize: "1.65rem", fontWeight: 800, marginTop: 4 }}>
            {overview ? overview.total_screenings : health?.total_inferences ?? "—"}
          </div>
          <div className="muted" style={{ fontSize: "0.74rem", marginTop: 4 }}>
            Abstained / Quality Flagged: {overview ? overview.abstained_count : "—"}
          </div>
        </div>

        <div className="panel" style={{ padding: 18 }}>
          <div className="muted" style={{ fontSize: "0.76rem", fontWeight: 600 }}>Pseudonymous Cases</div>
          <div style={{ fontSize: "1.65rem", fontWeight: 800, marginTop: 4 }}>
            {overview ? overview.total_cases : "—"}
          </div>
          <div className="muted" style={{ fontSize: "0.74rem", marginTop: 4 }}>
            Human Review Flagged: {overview ? overview.review_required_cases : "—"}
          </div>
        </div>

        <div className="panel" style={{ padding: 18 }}>
          <div className="muted" style={{ fontSize: "0.76rem", fontWeight: 600 }}>Avg Inference Latency</div>
          <div style={{ fontSize: "1.65rem", fontWeight: 800, marginTop: 4 }}>
            {health ? `${health.avg_latency_ms.toFixed(0)} ms` : "—"}
          </div>
          <div className="muted" style={{ fontSize: "0.74rem", marginTop: 4 }}>
            Device: {(health?.device || "cpu").toUpperCase()} · Errors: {health?.total_errors ?? 0}
          </div>
        </div>

        <div className="panel" style={{ padding: 18 }}>
          <div className="muted" style={{ fontSize: "0.76rem", fontWeight: 600 }}>System &amp; Privacy</div>
          <div style={{ fontSize: "1.15rem", fontWeight: 800, marginTop: 6, color: health?.status === "ok" ? "#059669" : "#d97706" }}>
            {health?.status === "ok" ? "Operational" : "Connecting..."}
          </div>
          <div className="muted" style={{ fontSize: "0.74rem", marginTop: 6 }}>
            In-Memory Images: {health?.store_uploaded_images ? "Enabled" : "Discarded"} · Auth: {overview?.auth_enabled ? "Protected" : "Open"}
          </div>
        </div>
      </div>

      <div className="panel" style={{ padding: 20 }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 12 }}>
          <h3 style={{ margin: 0, fontSize: "1.02rem" }}>Active Production Models</h3>
          <button type="button" className="btn btn-ghost" onClick={() => onNavigate("models")}>
            Inspect Model Intelligence &amp; Audit
          </button>
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(240px, 1fr))", gap: 12 }}>
          <div style={{ border: "1px solid var(--border, #e2e8f0)", borderRadius: 10, padding: 14 }}>
            <div style={{ fontSize: "0.75rem", fontWeight: 700, color: "var(--accent, #0f766e)" }}>GLAUCOMA ENSEMBLE</div>
            <div style={{ fontWeight: 700, marginTop: 4 }}>{String(activeCls.version_tag || "ens_004_005d_005e")}</div>
            <div className="muted" style={{ fontSize: "0.78rem", marginTop: 4 }}>
              Status: {models?.classifier_loaded ? "Loaded" : "Unavailable"} · Resolution: {String(activeCls.input_resolution || 384)}px
            </div>
          </div>

          <div style={{ border: "1px solid var(--border, #e2e8f0)", borderRadius: 10, padding: 14 }}>
            <div style={{ fontSize: "0.75rem", fontWeight: 700, color: "#0284c7" }}>DIABETIC RETINOPATHY</div>
            <div style={{ fontWeight: 700, marginTop: 4 }}>{String(activeDr.version_tag || "exp006b_dr_multicenter_convnext_tiny_512_v1")}</div>
            <div className="muted" style={{ fontSize: "0.78rem", marginTop: 4 }}>
              Status: {models?.dr_loaded ? "Loaded" : "Standby"} · Resolution: {String(activeDr.input_resolution || 512)}px
            </div>
          </div>

          <div style={{ border: "1px solid var(--border, #e2e8f0)", borderRadius: 10, padding: 14 }}>
            <div style={{ fontSize: "0.75rem", fontWeight: 700, color: "#7c3aed" }}>OD / OC SEGMENTATION</div>
            <div style={{ fontWeight: 700, marginTop: 4 }}>{String(activeSeg.version_tag || "od-oc-unet-256-chaksu-v1")}</div>
            <div className="muted" style={{ fontSize: "0.78rem", marginTop: 4 }}>
              Status: {models?.segmentation_loaded ? "Loaded" : "Unavailable"} · Resolution: {String(activeSeg.input_resolution || 256)}px
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
