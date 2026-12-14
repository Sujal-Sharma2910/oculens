#!/usr/bin/env python3
"""
OcuLens AI v4.1 Doctor-Friendly Clinical UI + Technical Lab Patcher.

Separates clinical screening views (Workstation, Bilateral OD/OS, Clinical PDF)
from ML engineering diagnostics (Technical Lab, Benchmarks, Models).
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def patch_app_tsx() -> None:
    p = ROOT / "frontend/src/App.tsx"
    src = p.read_text(encoding="utf-8")

    if "TechnicalDiagnosticsPanel" in src:
        print("[SKIP] frontend/src/App.tsx already upgraded to v4.1 Clinical UI.")
        return

    # 1. Import TechnicalDiagnosticsPanel
    anchor_imp = 'import { DiabeticRetinopathyCard } from "./components/DiabeticRetinopathyCard";'
    assert anchor_imp in src, "Missing DiabeticRetinopathyCard import in App.tsx"
    src = src.replace(
        anchor_imp,
        anchor_imp + '\nimport { TechnicalDiagnosticsPanel } from "./components/TechnicalDiagnosticsPanel";',
        1,
    )

    # 2. Rename "Clinical Overview" tab button to "Technical Lab"
    src = src.replace(">\n              Clinical Overview\n            </button>", ">\n              Technical Lab\n            </button>")
    src = src.replace("Clinical Overview", "Technical Lab")

    # 3. Clean up header subtitle & status pill for clinicians
    src = src.replace(
        "Ophthalmic Retinal Screening &amp; ONH Morphology Workstation",
        "Retinal Screening Workstation · Glaucoma &amp; Diabetic Retinopathy",
    )
    old_chip = (
        '                {health\n'
        '                  ? `${health.device.toUpperCase()} · ${ensembleSize}-Model Ensemble${gatekeeperActive ? " · Gatekeeper" : ""}${health.dr_loaded ? " · DR 512px" : ""}`\n'
        '                  : "Connect Backend"}'
    )
    old_chip_v40 = (
        '                {health\n'
        '                  ? `${health.device.toUpperCase()} · ${ensembleSize}-Model Ensemble${gatekeeperActive ? " · Gatekeeper" : ""}`\n'
        '                  : "Connect Backend"}'
    )
    new_chip = '                {health ? "Screening Ready" : "Connect Backend"}'
    if old_chip in src:
        src = src.replace(old_chip, new_chip, 1)
    elif old_chip_v40 in src:
        src = src.replace(old_chip_v40, new_chip, 1)

    # 4. Tuck ML controls (TTA, Grad-CAM, U-Net toggles, Threshold slider) inside a collapsed <details>
    #    and place the primary "Run Retinal Analysis" button right below the dropzone.
    controls_start = '                <div className="controls-stack no-print">'
    controls_end = '                {analyzeError && ('
    i0 = src.index(controls_start)
    i1 = src.index(controls_end, i0)
    old_controls = src[i0:i1]
    new_controls = """                <div className="controls-stack no-print">
                  <button
                    type="button"
                    className="btn-primary"
                    disabled={!selectedFile || analyzing}
                    onClick={runAnalysis}
                  >
                    {analyzing ? (
                      <>
                        <span className="spinner" />
                        Analyzing Retinal Scan...
                      </>
                    ) : (
                      "Run Retinal Analysis"
                    )}
                  </button>

                  <details className="threshold-box" style={{ padding: "10px 12px" }}>
                    <summary
                      style={{
                        cursor: "pointer",
                        fontSize: "0.8rem",
                        fontWeight: 600,
                        color: "var(--text-secondary)",
                        userSelect: "none",
                      }}
                    >
                      Advanced Screening Controls (Threshold {threshold.toFixed(2)} ·{" "}
                      {useTta ? "2× TTA" : "Standard"} · {includeSegmentation ? "OD/OC On" : "OD/OC Off"})
                    </summary>

                    <div className="toggle-grid" style={{ marginTop: 12 }}>
                      <div
                        className={`toggle-card ${useTta ? "checked" : ""}`}
                        role="switch"
                        aria-checked={useTta}
                        tabIndex={0}
                        onClick={() => setUseTta((v) => !v)}
                        onKeyDown={(e) => e.key === "Enter" && setUseTta((v) => !v)}
                      >
                        <div>
                          <div className="toggle-label">2-View Horiz. TTA</div>
                          <div className="toggle-hint">Higher stability</div>
                        </div>
                        <span className="switch" />
                      </div>

                      <div
                        className={`toggle-card ${includeGradcam ? "checked" : ""}`}
                        role="switch"
                        aria-checked={includeGradcam}
                        tabIndex={0}
                        onClick={() => setIncludeGradcam((v) => !v)}
                        onKeyDown={(e) => e.key === "Enter" && setIncludeGradcam((v) => !v)}
                      >
                        <div>
                          <div className="toggle-label">AI Focus Map</div>
                          <div className="toggle-hint">Attention overlay</div>
                        </div>
                        <span className="switch" />
                      </div>

                      <div
                        className={`toggle-card ${includeSegmentation ? "checked" : ""}`}
                        role="switch"
                        aria-checked={includeSegmentation}
                        tabIndex={0}
                        onClick={() => setIncludeSegmentation((v) => !v)}
                        onKeyDown={(e) => e.key === "Enter" && setIncludeSegmentation((v) => !v)}
                      >
                        <div>
                          <div className="toggle-label">Optic Disc / Cup</div>
                          <div className="toggle-hint">vCDR &amp; contours</div>
                        </div>
                        <span className="switch" />
                      </div>
                    </div>

                    <div style={{ marginTop: 12 }}>
                      <div className="threshold-top">
                        <div>
                          <span style={{ fontSize: "0.78rem", fontWeight: 600 }}>Glaucoma Cutoff: </span>
                          <span className="threshold-val">{threshold.toFixed(2)}</span>
                        </div>
                        <div className="preset-row">
                          {[
                            { label: "0.25 High Sens", val: 0.25 },
                            { label: "0.50 Balanced", val: 0.5 },
                            { label: "0.65 High Spec", val: 0.65 },
                          ].map((preset) => (
                            <button
                              key={preset.val}
                              type="button"
                              className={`preset-btn ${Math.abs(threshold - preset.val) < 0.005 ? "active" : ""}`}
                              onClick={() => setThreshold(preset.val)}
                            >
                              {preset.label}
                            </button>
                          ))}
                        </div>
                      </div>
                      <input
                        type="range"
                        className="range-slider"
                        min={0.05}
                        max={0.95}
                        step={0.01}
                        value={threshold}
                        onChange={(e) => setThreshold(parseFloat(e.target.value))}
                      />
                    </div>
                  </details>
                </div>

"""
    src = src.replace(old_controls, new_controls, 1)

    # 5. Doctor-friendly welcome state on Workstation (no ML jargon)
    empty_start = '                {!analysis ? ('
    empty_end = '                ) : ('
    e0 = src.index(empty_start)
    e1 = src.index(empty_end, e0)
    old_empty = src[e0:e1]
    new_empty = """                {!analysis ? (
                  <div className="empty-state">
                    <p className="panel-subtitle" style={{ marginTop: 0 }}>
                      Upload a color retinal fundus photograph on the left and click <strong>Run Retinal Analysis</strong>{" "}
                      for an automated multi-disease screening summary:
                    </p>
                    <div className="pipeline-steps">
                      <div className="pipeline-step">
                        <div className="step-num">01</div>
                        <div>
                          <div className="step-title">Image Quality &amp; Gradability Check</div>
                          <div className="step-desc">
                            Automatically verifies that the uploaded image is a gradable retinal fundus photograph before
                            generating screening scores.
                          </div>
                        </div>
                      </div>
                      <div className="pipeline-step">
                        <div className="step-num">02</div>
                        <div>
                          <div className="step-title">Glaucoma Risk &amp; Optic Nerve Head Assessment</div>
                          <div className="step-desc">
                            Estimates glaucoma risk alongside automated Optic Disc &amp; Cup contours and vertical,
                            horizontal, and area Cup-to-Disc Ratios (CDR).
                          </div>
                        </div>
                      </div>
                      <div className="pipeline-step">
                        <div className="step-num">03</div>
                        <div>
                          <div className="step-title">Diabetic Retinopathy Grading (ICDR 0–4)</div>
                          <div className="step-desc">
                            Grades diabetic retinopathy from No DR to Proliferative DR, highlighting Referable (&ge;
                            Moderate) and Vision-Threatening (&ge; Severe) risk with 1-click PDF export.
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>
"""
    src = src.replace(old_empty, new_empty, 1)

    # 6. Replace technical Glaucoma card mini-stats (Temp/Entropy/TTA) with clean clinical label + Image Quality
    old_gl_top = """                          <div style={{ textAlign: "right" }}>
                            <div className="kpi-label">Operating Cutoff</div>
                            <div className="mono" style={{ fontSize: "0.94rem", fontWeight: 600, marginTop: 4 }}>
                              thr = {screening.threshold_used.toFixed(2)}
                            </div>
                          </div>"""
    new_gl_top = """                          <div style={{ textAlign: "right" }}>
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
                          </div>"""
    if old_gl_top in src:
        src = src.replace(old_gl_top, new_gl_top, 1)

    old_gl_stats = """                        <div className="mini-stats">
                          <div className="mini-stat">
                            <div className="mini-stat-label">Temp. Scaling (T)</div>
                            <div className="mini-stat-val">{fmt(screening.temperature, 3)}</div>
                          </div>
                          <div className="mini-stat">
                            <div className="mini-stat-label">Pred. Entropy</div>
                            <div className="mini-stat-val">{fmt(screening.uncertainty.predictive_entropy, 4)}</div>
                          </div>
                          <div className="mini-stat">
                            <div className="mini-stat-label">Inference Mode</div>
                            <div className="mini-stat-val">
                              {screening.used_tta ? `${screening.tta_views}× Horiz TTA` : "1× Direct"}
                            </div>
                          </div>
                        </div>"""
    new_gl_stats = """                        <div className="mini-stats" style={{ gridTemplateColumns: "1fr 1fr" }}>
                          <div className="mini-stat">
                            <div className="mini-stat-label">Image Quality</div>
                            <div className="mini-stat-val">
                              {sharpnessStatus(screening.quality_diagnostics.laplacian_var).label}
                            </div>
                          </div>
                          <div className="mini-stat">
                            <div className="mini-stat-label">Illumination</div>
                            <div className="mini-stat-val">
                              {lumaStatus(screening.quality_diagnostics.fg_mean_luma).label}
                            </div>
                          </div>
                        </div>"""
    if old_gl_stats in src:
        src = src.replace(old_gl_stats, new_gl_stats, 1)

    # 7. Fix Horizontal & Area CDR keys in Workstation UI + simplify heading
    src = src.replace(
        "Optic Nerve Head Morphology (OD/OC U-Net · 256px)",
        "Optic Nerve Head Measurements",
    )
    src = src.replace(
        "{fmt(segmentation.morphology.horizontal_cdr, 3)}",
        "{fmt((segmentation.morphology as Record<string, number | undefined>).hcdr ?? segmentation.morphology.horizontal_cdr, 3)}",
    )
    src = src.replace(
        "{fmt(segmentation.morphology.area_cdr, 3)}",
        "{fmt((segmentation.morphology as Record<string, number | undefined>).acdr ?? segmentation.morphology.area_cdr, 3)}",
    )

    # 8. Remove Optical Quality & Attribution Scorecard, Export JSON, and Model/Req footer from Workstation
    #    (all moved into Technical Lab!) and add a clean "Technical Diagnostics ->" button
    qual_start = '                    {screening && (\n                      <>\n                        <div className="divider-label">Optical Quality &amp; Attribution Scorecard</div>'
    act_start = '                    <div className="action-strip no-print">'
    if qual_start in src and act_start in src:
        q0 = src.index(qual_start)
        q1 = src.index(act_start, q0)
        src = src[:q0] + src[q1:]

    # Clean up action strip on Workstation: PDF + Copy Clinical Note + Technical Lab link (move JSON to Technical Lab)
    old_json_btn = """                      <button type="button" className="btn-secondary" onClick={handleDownloadJson}>
                        Export JSON
                      </button>"""
    new_tech_btn = """                      <button type="button" className="btn-secondary" onClick={() => setTab("overview")}>
                        Technical Diagnostics &rarr;
                      </button>"""
    if old_json_btn in src:
        src = src.replace(old_json_btn, new_tech_btn, 1)

    # Remove bottom Model/Req line from doctor Workstation
    old_meta = """                    <div className="optical-meta" style={{ marginTop: 12 }}>
                      <span>Model: {screening?.model_version || "—"}</span>
                      <span>Req: {analysis.request_id.slice(0, 10)}</span>
                    </div>"""
    if old_meta in src:
        src = src.replace(old_meta, "", 1)

    # 9. Move Session Audit Log from Workstation tab into Technical Lab (tab === "overview")
    audit_marker = "            {/* Session Audit Log */}"
    overview_marker = '        {tab === "overview" && ('
    if audit_marker in src and overview_marker in src:
        a0 = src.index(audit_marker)
        a1 = src.index("          </>\n        )}", a0)
        audit_block = src[a0:a1]
        # Remove from Workstation
        src = src[:a0] + src[a1:]
        # Insert TechnicalDiagnosticsPanel at top of Technical Lab AND Session Audit Log at bottom of Technical Lab
        ov0 = src.index(overview_marker)
        ov_body_start = src.index("<>", ov0) + 2
        src = (
            src[:ov_body_start]
            + '\n            <TechnicalDiagnosticsPanel analysis={analysis} onDownloadJson={handleDownloadJson} />'
            + src[ov_body_start:]
        )
        # Insert audit_block right before closing </> of overview tab
        eval_marker = '        {tab === "evaluations" && ('
        ev0 = src.index(eval_marker)
        ov_close = src.rindex("          </>", 0, ev0)
        src = src[:ov_close] + "\n" + audit_block + src[ov_close:]

    # 10. Clean up raw category badge text in the Workstation header if present
    src = src.replace(
        '{screening.abstained ? "Abstained" : screening.screening_category}',
        '{screening.abstained ? "Quality Review Needed" : screening.screening_category === "elevated_screening_score" ? "Elevated Risk" : "Low Risk"}',
    )

    p.write_text(src, encoding="utf-8")
    print("[PATCHED] frontend/src/App.tsx (v4.1 Doctor-Friendly Clinical UI + Technical Lab)")


if __name__ == "__main__":
    patch_app_tsx()
    print("\n[OK] OcuLens AI v4.1 Clinical UI patch applied cleanly.")
