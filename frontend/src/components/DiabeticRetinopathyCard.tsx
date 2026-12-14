import React from "react";
import type { DiabeticRetinopathyData } from "../types/api";
import { RiskRing } from "./RiskRing";

interface Props {
  dr: DiabeticRetinopathyData | null | undefined;
}

const ICDR_LABELS = ["No DR", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "Proliferative DR"];

export const DiabeticRetinopathyCard: React.FC<Props> = ({ dr }) => {
  if (!dr) return null;

  const refPct = Math.max(0, Math.min(100, dr.referable_dr_probability * 100));
  const vtPct = Math.max(0, Math.min(100, dr.vt_dr_probability * 100));
  const tone: "low" | "warn" | "high" =
    dr.icdr_grade >= 3 ? "high" : dr.icdr_grade === 2 || refPct >= 50 ? "warn" : "low";
  const referralLabel =
    dr.icdr_grade >= 3
      ? "Higher-Priority AI Signal"
      : dr.icdr_grade === 2 || refPct >= 50
        ? "AI Screening Signal"
        : "No Configured AI Flag";

  return (
    <div className="risk-hero" style={{ marginTop: 14 }}>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 16 }}>
        <div style={{ minWidth: 0 }}>
          <div className="kpi-label">Diabetic Retinopathy · Model-Estimated ICDR Category</div>
          <div className={`risk-score ${tone}`} style={{ fontSize: "1.45rem", marginTop: 2 }}>
            {dr.icdr_grade_label}
          </div>
          <div style={{ display: "flex", flexWrap: "wrap", gap: 8, marginTop: 8 }}>
            <span className={`badge ${tone === "high" ? "badge-high" : tone === "warn" ? "badge-warn" : "badge-low"}`}>
              {referralLabel}
            </span>
            <span className="badge badge-teal">Grade {dr.icdr_grade} / 4</span>
          </div>
        </div>
        <RiskRing valuePct={refPct} tone={tone} label="Model score" size={86} />
      </div>

      <div className="mini-stats" style={{ marginTop: 14, gridTemplateColumns: "1fr 1fr" }}>
        <div className="mini-stat">
          <div className="mini-stat-label">Model score for referable DR</div>
          <div className="mini-stat-val">{refPct.toFixed(1)}%</div>
        </div>
        <div className="mini-stat">
          <div className="mini-stat-label">Model score for higher-grade DR</div>
          <div className="mini-stat-val">{vtPct.toFixed(1)}%</div>
        </div>
      </div>

      <div style={{ marginTop: 12, display: "grid", gap: 6 }}>
        {ICDR_LABELS.map((lbl, idx) => {
          const p = (dr.icdr_probabilities?.[idx] ?? 0) * 100;
          const isPred = idx === dr.icdr_grade;
          return (
            <div
              key={lbl}
              style={{
                display: "grid",
                gridTemplateColumns: "118px 1fr 42px",
                alignItems: "center",
                gap: 10,
                fontSize: "0.78rem",
              }}
            >
              <span style={{ opacity: isPred ? 1 : 0.72, fontWeight: isPred ? 700 : 500 }}>{lbl}</span>
              <div
                style={{
                  height: 7,
                  borderRadius: 999,
                  background: "var(--ring-track, rgba(148,163,184,0.2))",
                  overflow: "hidden",
                }}
              >
                <div
                  style={{
                    height: "100%",
                    width: `${Math.min(100, p)}%`,
                    background: isPred
                      ? "linear-gradient(90deg, #0d9488 0%, #0ea5e9 100%)"
                      : "rgba(148,163,184,0.45)",
                    borderRadius: 999,
                    transition: "width 0.55s cubic-bezier(0.22, 1, 0.36, 1)",
                  }}
                />
              </div>
              <span className="mono" style={{ textAlign: "right", opacity: isPred ? 1 : 0.72, fontWeight: isPred ? 700 : 400 }}>
                {p.toFixed(0)}%
              </span>
            </div>
          );
        })}
      </div>
      <div style={{ marginTop: 10, fontSize: "0.72rem", color: "var(--text-muted, #64748b)" }}>
        Model-generated screening estimates only. These scores and categories are not a diagnosis and require professional interpretation.
      </div>
    </div>
  );
};
