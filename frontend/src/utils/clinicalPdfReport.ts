import type { AnalyzeResponse } from "../types/api";
import { buildClinicalImpression } from "./clinicalImpression";

function esc(str: string): string {
  return str
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function pct(v: number | null | undefined, digits = 1): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return `${(v * 100).toFixed(digits)}%`;
}

function num(v: number | null | undefined, digits = 3): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return v.toFixed(digits);
}

function clinicalGlaucomaLabel(cat: string | undefined, abstained: boolean): string {
  if (abstained) return "Quality Review Needed";
  if (cat === "elevated_screening_score") return "Elevated AI Score";
  return "No Elevated AI Flag";
}

function imageQualityLabel(lap: number | undefined, fg: number | undefined): string {
  if (lap === undefined || fg === undefined) return "—";
  if (lap >= 15 && fg >= 0.45) return "Good";
  if (lap >= 8 && fg >= 0.3) return "Fair";
  return "Low — Consider Retake";
}

function renderEyeSection(label: string, res: AnalyzeResponse): string {
  const s = res.screening;
  const dr = res.diabetic_retinopathy;
  const seg = res.segmentation;
  const morph = (seg?.morphology ?? {}) as Record<string, unknown>;
  const impression = buildClinicalImpression(res);

  const vcdr = (morph.vcdr ?? morph.vertical_cdr) as number | undefined;
  const hcdr = (morph.hcdr ?? morph.horizontal_cdr) as number | undefined;
  const acdr = (morph.acdr ?? morph.area_cdr) as number | undefined;

  const origImg = `data:image/png;base64,${res.original_preview_png_base64}`;
  const segImg = seg?.overlay_png_base64 ? `data:image/png;base64,${seg.overlay_png_base64}` : "";
  const camImg = s?.gradcam?.overlay_png_base64 ? `data:image/png;base64,${s.gradcam.overlay_png_base64}` : "";
  const drCamImg = dr?.gradcam_overlay_png_base64 ? `data:image/png;base64,${dr.gradcam_overlay_png_base64}` : "";

  const figs = [
    `<figure><img src="${origImg}" alt="Fundus"/><figcaption>Retinal Fundus</figcaption></figure>`,
    segImg ? `<figure><img src="${segImg}" alt="Optic Disc & Cup"/><figcaption>Optic Disc &amp; Cup</figcaption></figure>` : "",
    camImg ? `<figure><img src="${camImg}" alt="Glaucoma Focus"/><figcaption>Glaucoma AI Focus</figcaption></figure>` : "",
    drCamImg ? `<figure><img src="${drCamImg}" alt="DR Lesion Focus"/><figcaption>DR Lesion Focus</figcaption></figure>` : "",
  ].filter(Boolean);

  const glLabel = clinicalGlaucomaLabel(s?.screening_category, Boolean(s?.abstained));
  const qualLabel = imageQualityLabel(s?.quality_diagnostics?.laplacian_var, s?.quality_diagnostics?.fg_fraction);

  const drReferral =
    dr &&
    (dr.icdr_grade >= 3
      ? "Higher-Priority AI Signal"
      : dr.icdr_grade === 2 || dr.referable_dr_probability >= 0.5
        ? "AI Screening Signal"
        : "No Configured AI Flag");

  const drHtml = dr
    ? `
      <div class="card">
        <div class="card-title">Diabetic Retinopathy — Model-Estimated ICDR Category</div>
        <div class="metric-big">${esc(dr.icdr_grade_label)} <span class="badge">Grade ${dr.icdr_grade}/4 · ${esc(drReferral || "")}</span></div>
        <div class="meta-row">
          <span><strong>Model score for referable DR:</strong> ${pct(dr.referable_dr_probability)}</span>
          <span><strong>Model score for higher-grade DR:</strong> ${pct(dr.vt_dr_probability)}</span>
        </div>
      </div>`
    : `<div class="card"><div class="card-title">Diabetic Retinopathy</div><div class="muted">${s?.abstained ? "Deferred due to image quality." : "Not available."}</div></div>`;

  const glHtml = s
    ? `
      <div class="card">
        <div class="card-title">Glaucoma — Model Screening Output</div>
        <div class="metric-big">${s.abstained ? "REVIEW" : pct(s.calibrated_probability)} <span class="badge">${esc(glLabel)}</span></div>
        <div class="meta-row">
          <span><strong>Image Quality Gate:</strong> ${esc(qualLabel)}</span>
          <span><strong>Screening Cutoff:</strong> ${pct(s.threshold_used, 0)}</span>
        </div>
      </div>`
    : "";

  const vcdrNote =
    vcdr === undefined || vcdr === null
      ? ""
      : `Research measurement: ${num(vcdr, 3)} (not a clinical interpretation)`;

  const morphHtml = seg
    ? `
      <div class="card">
        <div class="card-title">Optic Nerve Head Segmentation Measurements (Research)</div>
        <div class="meta-row">
          <span><strong>Vertical CDR (segmentation estimate):</strong> ${num(vcdr, 3)}</span>
          <span><strong>Horizontal CDR (segmentation estimate):</strong> ${num(hcdr, 3)}</span>
          <span><strong>Area CDR (segmentation estimate):</strong> ${num(acdr, 3)}</span>
          ${vcdrNote ? `<span><strong>vCDR (research measurement):</strong> ${vcdrNote}</span>` : ""}
        </div>
      </div>`
    : "";

  const auditFooter = `Audit: Req ${esc(res.request_id.slice(0, 10))} · ${res.image_width}×${res.image_height} ${esc(res.image_format)} · SHA-256 ${esc(res.image_sha256.slice(0, 12))} · Glaucoma ${esc(s?.model_version || "—")} · DR ${esc(dr?.model_version || "—")}`;

  return `
    <div class="eye-block">
      <h2>${esc(label)}</h2>
      <div class="impression impression-${impression.level}">
        <div class="impression-title">${esc(impression.headline)}</div>
        <div class="impression-body">${esc(impression.summary)}</div>
      </div>
      <div class="img-grid" style="grid-template-columns: repeat(${figs.length}, 1fr);">${figs.join("")}</div>
      <div class="cards-2">${glHtml}${drHtml}</div>
      ${morphHtml}
      <div class="audit-line">${auditFooter}</div>
    </div>
  `;
}

export function openClinicalPdfReport(opts: {
  caseId?: string;
  laterality?: string;
  single?: AnalyzeResponse;
  od?: AnalyzeResponse;
  os?: AnalyzeResponse;
}): void {
  const win = window.open("", "_blank", "width=980,height=1100");
  if (!win) {
    window.print();
    return;
  }

  const now = new Date().toLocaleString();
  const isBilateral = Boolean(opts.od && opts.os);
  let bodyHtml = "";

  if (isBilateral && opts.od && opts.os) {
    const mOd = (opts.od.segmentation?.morphology ?? {}) as Record<string, unknown>;
    const mOs = (opts.os.segmentation?.morphology ?? {}) as Record<string, unknown>;
    const vOd = (mOd.vcdr ?? mOd.vertical_cdr) as number | undefined;
    const vOs = (mOs.vcdr ?? mOs.vertical_cdr) as number | undefined;
    const vDelta = vOd !== undefined && vOs !== undefined ? Math.abs(vOd - vOs) : null;

    const gOd = opts.od.screening?.calibrated_probability;
    const gOs = opts.os.screening?.calibrated_probability;
    const gDelta = gOd !== undefined && gOs !== undefined ? Math.abs(gOd - gOs) : null;

    const dOd = opts.od.diabetic_retinopathy?.icdr_grade;
    const dOs = opts.os.diabetic_retinopathy?.icdr_grade;
    const dDelta = dOd !== undefined && dOs !== undefined ? Math.abs(dOd - dOs) : null;

    bodyHtml += `
      <div class="asym-box">
        <div class="card-title">Bilateral Inter-Eye Symmetry Summary (OD vs. OS)</div>
        <div class="meta-row">
          <span><strong>Difference in glaucoma model scores:</strong> ${gDelta !== null ? pct(gDelta) : "—"}</span>
          <span><strong>Difference in segmentation-derived vCDR estimates:</strong> ${vDelta !== null ? num(vDelta, 3) : "—"} ${vDelta !== null && vDelta >= 0.2 ? '<strong style="color:#b91c1c">(exploratory threshold; not clinically validated)</strong>' : ""}</span>
          <span><strong>Difference in model-estimated ICDR grades:</strong> ${dDelta !== null ? `${dDelta} ICDR grade(s)` : "—"}</span>
        </div>
      </div>
      ${renderEyeSection("Right Eye — OD", opts.od)}
      ${renderEyeSection("Left Eye — OS", opts.os)}
    `;
  } else if (opts.single) {
    bodyHtml += renderEyeSection(`Retinal Screening Summary (${opts.laterality || "Eye Unassigned"})`, opts.single);
  }

  const disclaimer =
    opts.single?.disclaimer ||
    opts.od?.disclaimer ||
    "EXPERIMENTAL RESEARCH PROTOTYPE ONLY: Not a clinical diagnosis or medical advice.";

  win.document.open();
  win.document.write(`<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>OcuLens AI Research Screening Report</title>
  <style>
    @page { size: A4; margin: 12mm; }
    * { box-sizing: border-box; }
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #0f172a; margin: 18px; line-height: 1.42; }
    header { display: flex; justify-content: space-between; align-items: flex-end; border-bottom: 2px solid #0f766e; padding-bottom: 9px; margin-bottom: 14px; }
    h1 { margin: 0; font-size: 19px; color: #0f172a; }
    .subtitle { font-size: 11.5px; color: #475569; margin-top: 2px; }
    .hdr-meta { text-align: right; font-size: 11px; color: #334155; }
    h2 { font-size: 14.5px; margin: 12px 0 8px; color: #0f766e; border-bottom: 1px solid #cbd5e1; padding-bottom: 4px; }
    .impression { border-radius: 8px; padding: 9px 12px; margin-bottom: 11px; border-left: 4px solid #0d9488; background: #f0fdfa; }
    .impression-review { border-left-color: #d97706; background: #fffbeb; }
    .impression-urgent { border-left-color: #dc2626; background: #fef2f2; }
    .impression-quality { border-left-color: #64748b; background: #f8fafc; }
    .impression-title { font-size: 12.5px; font-weight: 700; color: #0f172a; }
    .impression-body { font-size: 11.2px; color: #334155; margin-top: 2px; }
    .img-grid { display: grid; gap: 10px; margin-bottom: 11px; }
    figure { margin: 0; text-align: center; border: 1px solid #e2e8f0; border-radius: 8px; padding: 5px; background: #f8fafc; }
    figure img { width: 100%; max-height: 155px; object-fit: contain; border-radius: 4px; background: #020617; }
    figcaption { font-size: 10px; color: #475569; margin-top: 4px; font-weight: 600; }
    .cards-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 11px; margin-bottom: 9px; }
    .card, .asym-box { border: 1px solid #cbd5e1; border-radius: 8px; padding: 10px 12px; background: #ffffff; margin-bottom: 9px; }
    .asym-box { background: #f0fdfa; border-color: #5eead4; }
    .card-title { font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: #475569; margin-bottom: 4px; }
    .metric-big { font-size: 17px; font-weight: 700; color: #0f172a; margin-bottom: 5px; }
    .badge { font-size: 10.5px; font-weight: 600; background: #e2e8f0; color: #1e293b; padding: 2px 7px; border-radius: 999px; margin-left: 5px; vertical-align: middle; }
    .meta-row { display: flex; flex-wrap: wrap; gap: 13px; font-size: 11px; color: #334155; margin-top: 3px; }
    .audit-line { font-size: 8.8px; color: #64748b; margin-top: 4px; font-family: ui-monospace, monospace; }
    .disclaimer { margin-top: 12px; padding: 9px 11px; border-left: 3px solid #dc2626; background: #fef2f2; font-size: 10px; color: #7f1d1d; }
    .muted { font-size: 11.5px; color: #64748b; }
    @media print {
      body { margin: 0; }
      .eye-block { page-break-inside: avoid; }
    }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>OcuLens AI — AI Research Screening Report</h1>
      <div class="subtitle">Glaucoma Model Score · DR Model-Estimated ICDR Category · Optic Nerve Head Segmentation</div>
    </div>
    <div class="hdr-meta">
      <div><strong>Case ID:</strong> ${esc(opts.caseId || "Unassigned")}</div>
      <div><strong>Date:</strong> ${esc(now)}</div>
    </div>
  </header>
  ${bodyHtml}
  <div class="disclaimer"><strong>Research Prototype Notice:</strong> ${esc(disclaimer)} These outputs are model-generated screening signals, not diagnoses. A score below a configured threshold does not rule out disease. Interpretation by a qualified eye-care professional is required.</div>
  <script>window.onload = function() { setTimeout(function() { window.print(); }, 250); };</script>
</body>
</html>`);
  win.document.close();
}
