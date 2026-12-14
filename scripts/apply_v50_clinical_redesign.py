#!/usr/bin/env python3
"""
OcuLens AI v5.0 Daylight Clinical Studio & Sidebar Redesign Patcher.

Transforms the layout from a dark top-bar developer form into a modern
Daylight Clinical Studio with:
  - Fixed left sidebar (Clinical vs Research & Lab sections)
  - Light-first medical porcelain theme (with 1-click Dark Mode toggle)
  - Editorial clinical hero strip on Workstation
  - Circular SVG RiskRing gauges for Glaucoma & Diabetic Retinopathy
  - Clean bottom research compliance footer
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def patch_main_tsx() -> None:
    p = ROOT / "frontend/src/main.tsx"
    src = p.read_text(encoding="utf-8")
    imp = 'import "./styles/studio_polish.css";'
    if imp not in src:
        anchor = 'import "./styles/app.css";'
        src = src.replace(anchor, anchor + "\n" + imp, 1) if anchor in src else imp + "\n" + src
        p.write_text(src, encoding="utf-8")
        print("[PATCHED] frontend/src/main.tsx")


def patch_app_tsx() -> None:
    p = ROOT / "frontend/src/App.tsx"
    src = p.read_text(encoding="utf-8")

    if "clinical-sidebar" in src:
        print("[SKIP] frontend/src/App.tsx already upgraded to v5.0 Clinical Redesign.")
        return

    # 1. Import RiskRing
    imp_anchor = 'import { DiabeticRetinopathyCard } from "./components/DiabeticRetinopathyCard";'
    assert imp_anchor in src, "Missing DiabeticRetinopathyCard import"
    src = src.replace(imp_anchor, imp_anchor + '\nimport { RiskRing } from "./components/RiskRing";', 1)

    # 2. Default to Daylight Clinical Studio ("light")
    src = src.replace('useState<ThemeMode>("dark")', 'useState<ThemeMode>("light")', 1)

    # 3. Replace old topbar + top disclaimer-ribbon with Left Sidebar + Main Stage wrapper
    shell_start = '    <div className="app-shell">'
    main_tag = '      <main className="container">'
    i0 = src.index(shell_start)
    i1 = src.index(main_tag, i0)
    old_chrome = src[i0:i1]

    new_chrome = """    <div className="app-shell">
      <aside className="clinical-sidebar no-print" aria-label="Primary navigation">
        <div>
          <div className="sidebar-brand">
            <div className="sidebar-logo" aria-hidden="true">
              <svg width="22" height="22" viewBox="0 0 24 24" fill="none">
                <path
                  d="M2.2 12C4.6 7.5 8 5.2 12 5.2C16 5.2 19.4 7.5 21.8 12C19.4 16.5 16 18.8 12 18.8C8 18.8 4.6 16.5 2.2 12Z"
                  stroke="#ffffff"
                  strokeWidth="1.9"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
                <circle cx="12" cy="12" r="3.4" stroke="#ffffff" strokeWidth="1.9" />
                <circle cx="12" cy="12" r="1.2" fill="#ffffff" />
              </svg>
            </div>
            <div>
              <div className="brand-title">
                OcuLens AI
                <span className="brand-version">{health?.app_version || "4.0"}</span>
              </div>
              <div className="brand-sub">Retinal AI Studio</div>
            </div>
          </div>

          <div className="sidebar-section-label">Clinical</div>
          <nav className="sidebar-nav">
            <button
              type="button"
              className={`sidebar-item ${tab === "analyze" ? "active" : ""}`}
              onClick={() => setTab("analyze")}
            >
              <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7-10-7-10-7Z" />
                <circle cx="12" cy="12" r="3" />
              </svg>
              Screening Workstation
            </button>
            <button
              type="button"
              className={`sidebar-item ${tab === "bilateral" ? "active" : ""}`}
              onClick={() => setTab("bilateral")}
            >
              <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <rect x="3" y="4" width="7" height="16" rx="2" />
                <rect x="14" y="4" width="7" height="16" rx="2" />
              </svg>
              Bilateral OD / OS
            </button>
          </nav>

          <div className="sidebar-section-label">Research &amp; Lab</div>
          <nav className="sidebar-nav">
            <button
              type="button"
              className={`sidebar-item ${tab === "overview" ? "active" : ""}`}
              onClick={() => setTab("overview")}
            >
              <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M12 2v4M12 18v4M4.93 4.93l2.83 2.83M16.24 16.24l2.83 2.83M2 12h4M18 12h4M4.93 19.07l2.83-2.83M16.24 7.76l2.83-2.83" />
              </svg>
              Technical Lab
            </button>
            <button
              type="button"
              className={`sidebar-item ${tab === "evaluations" ? "active" : ""}`}
              onClick={() => setTab("evaluations")}
            >
              <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M3 3v18h18" />
                <path d="m19 9-5 5-4-4-3 3" />
              </svg>
              Benchmarks
            </button>
            <button
              type="button"
              className={`sidebar-item ${tab === "models" ? "active" : ""}`}
              onClick={() => setTab("models")}
            >
              <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <polygon points="12 2 2 7 12 12 22 7 12 2" />
                <polyline points="2 17 12 22 22 17" />
                <polyline points="2 12 12 17 22 12" />
              </svg>
              Model Registry
            </button>
          </nav>
        </div>

        <div className="sidebar-footer">
          <button
            type="button"
            className="sidebar-status"
            onClick={() => setShowBackendBar((v) => !v)}
            title="Click to configure Backend API URL"
          >
            <span className="sidebar-status-left">
              <span className={`status-dot ${health ? "" : "offline"}`} />
              <span>{health ? "Screening Ready" : "Connect Backend"}</span>
            </span>
          </button>

          <button
            type="button"
            className="sidebar-theme-btn"
            onClick={() => setTheme((prev) => (prev === "dark" ? "light" : "dark"))}
          >
            <span>{theme === "light" ? "Dark Mode" : "Daylight Mode"}</span>
            <span>{theme === "light" ? "☾" : "☀"}</span>
          </button>
        </div>
      </aside>

      <div className="clinical-main">
        {showBackendBar && (
          <div style={{ padding: "12px 30px 0" }}>
            <div className="panel" style={{ padding: "12px 16px" }}>
              <div style={{ display: "flex", gap: 10, alignItems: "center", flexWrap: "wrap" }}>
                <span className="case-label">Backend API</span>
                <input
                  type="text"
                  className="case-input"
                  style={{ flex: 1, minWidth: 240 }}
                  value={backendUrlInput}
                  onChange={(e) => setBackendUrlInput(e.target.value)}
                  placeholder="https://your-backend-url"
                />
                <button type="button" className="btn-secondary" onClick={handleSaveBackendUrl}>
                  Connect
                </button>
              </div>
            </div>
          </div>
        )}
"""
    src = src.replace(old_chrome, new_chrome, 1)

    # 4. Add Editorial Clinical Hero Banner at the top of Workstation tab
    ws_anchor = '        {tab === "analyze" && (\n          <>\n            <div className="workbench-grid">'
    ws_hero = """        {tab === "analyze" && (
          <>
            <div className="clinical-hero no-print">
              <div>
                <h1>Multi-Disease Retinal Screening</h1>
                <p>
                  Upload a color fundus photograph for calibrated glaucoma risk, 5-stage ICDR diabetic retinopathy
                  grading, and automated optic disc &amp; cup measurements.
                </p>
              </div>
              <div className="hero-pills">
                <span className="hero-pill">Glaucoma Risk</span>
                <span className="hero-pill">Diabetic Retinopathy (ICDR 0–4)</span>
                <span className="hero-pill">Optic Disc &amp; Cup CDR</span>
              </div>
            </div>
            <div className="workbench-grid">"""
    if ws_anchor in src:
        src = src.replace(ws_anchor, ws_hero, 1)

    # 5. Upgrade Glaucoma Risk Card with Circular SVG RiskRing
    old_gl_card_top = """                      <div className="risk-hero">
                        <div className="risk-top">
                          <div>
                            <div className="kpi-label">
                              Calibrated Glaucoma Probability
                              {laterality !== "UNASSIGNED" ? ` · ${laterality}` : ""}
                            </div>
                            <div className={`risk-score ${riskTone}`}>{probPct.toFixed(1)}%</div>
                          </div>
                          <div style={{ textAlign: "right" }}>
                            <span
                              className={`badge ${
                                screening.abstained
                                  ? "badge-warn"
                                  : screening.screening_category === "elevated_screening_score"
                                    ? "badge-high"
                                    : "badge-low"
                              }`}
                            >
                              {screening.abstained
                                ? "Quality Review Needed"
                                : screening.screening_category === "elevated_screening_score"
                                  ? "Elevated Risk"
                                  : "Low Risk"}
                            </span>
                          </div>
                        </div>

                        <div className="gauge-track" aria-label="Probability gauge">
                          <div className={`gauge-fill ${riskTone}`} style={{ width: `${probPct}%` }} />
                          <div
                            className="gauge-threshold"
                            style={{ left: `${thrPct}%` }}
                            title={`Operating threshold: ${screening.threshold_used.toFixed(2)}`}
                          />
                        </div>
                        <div className="gauge-labels">
                          <span>0% Low Risk</span>
                          <span>Cutoff {(screening.threshold_used * 100).toFixed(0)}%</span>
                          <span>100% Referable</span>
                        </div>"""
    new_gl_card_top = """                      <div className="risk-hero">
                        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 16 }}>
                          <div>
                            <div className="kpi-label">
                              Glaucoma Risk Assessment
                              {laterality !== "UNASSIGNED" ? ` · ${laterality}` : ""}
                            </div>
                            <div className={`risk-score ${riskTone}`} style={{ fontSize: "1.55rem", marginTop: 2 }}>
                              {screening.abstained
                                ? "Quality Review"
                                : screening.screening_category === "elevated_screening_score"
                                  ? "Elevated Risk"
                                  : "Low Risk"}
                            </div>
                            <div style={{ marginTop: 8 }}>
                              <span
                                className={`badge ${
                                  screening.abstained
                                    ? "badge-warn"
                                    : screening.screening_category === "elevated_screening_score"
                                      ? "badge-high"
                                      : "badge-low"
                                }`}
                              >
                                {screening.abstained
                                  ? "Retake / Manual Review"
                                  : screening.screening_category === "elevated_screening_score"
                                    ? "Ophthalmology Review Advised"
                                    : "Routine Follow-Up"}
                              </span>
                            </div>
                          </div>
                          <RiskRing
                            valuePct={probPct}
                            tone={riskTone === "high" ? "high" : riskTone === "warn" ? "warn" : "low"}
                            label="Glaucoma"
                            size={86}
                          />
                        </div>"""
    if old_gl_card_top in src:
        src = src.replace(old_gl_card_top, new_gl_card_top, 1)

    # 6. Close clinical-main wrapper + add sleek compliance footer notice right after </main>
    main_close = "      </main>"
    footer_close = """      </main>
        <footer className="clinical-footer-notice no-print">
          <span className="clinical-footer-tag">Research Use Only</span>
          <span>
            {health?.disclaimer ||
              "Non-diagnostic ophthalmic AI research prototype. Outputs are not clinically cleared and must not replace examination by a qualified ophthalmologist."}
          </span>
        </footer>
      </div>"""
    assert main_close in src, "Missing </main> tag in App.tsx"
    src = src.replace(main_close, footer_close, 1)

    p.write_text(src, encoding="utf-8")
    print("[PATCHED] frontend/src/App.tsx (v5.0 Daylight Clinical Studio + Sidebar + RiskRing)")


def main() -> None:
    patch_main_tsx()
    patch_app_tsx()
    print("\n[OK] OcuLens AI v5.0 Daylight Clinical Studio redesign applied cleanly.")


if __name__ == "__main__":
    main()
