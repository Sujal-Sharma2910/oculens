import type { AnalyzeResponse } from "../types/api";

export interface ClinicalImpression {
  level: "routine" | "review" | "urgent" | "quality";
  headline: string;
  summary: string;
}

export function buildClinicalImpression(res: AnalyzeResponse): ClinicalImpression {
  const s = res.screening;
  const dr = res.diabetic_retinopathy;
  const morph = (res.segmentation?.morphology ?? {}) as Record<string, unknown>;
  const vcdr = (morph.vcdr ?? morph.vertical_cdr) as number | undefined;

  if (s?.abstained) {
    return {
      level: "quality",
      headline: "Image Quality Gate — Human Review Needed",
      summary:
        "Automated image-quality checks marked this scan as unsuitable for the current model workflow. The model result is withheld. A suitable image or assessment by a qualified eye-care professional is needed.",
    };
  }

  const glElevated = s?.screening_category === "elevated_screening_score";
  const glPct = s ? (s.calibrated_probability * 100).toFixed(1) : null;
  const drGrade = dr?.icdr_grade ?? 0;
  const drRefPct = dr ? (dr.referable_dr_probability * 100).toFixed(1) : null;
  const drHigherPriority = drGrade >= 3 || (dr !== undefined && dr !== null && dr.vt_dr_probability >= 0.5);
  const drReferable = drGrade >= 2 || (dr !== undefined && dr !== null && dr.referable_dr_probability >= 0.5);

  const vcdrClause =
    vcdr !== undefined && vcdr !== null && !Number.isNaN(vcdr)
      ? `; segmentation-derived vCDR estimate ${vcdr.toFixed(3)} (research measurement, not a clinical interpretation)`
      : "";

  if (drHigherPriority) {
    return {
      level: "review",
      headline: "Higher-Priority AI Signal — Professional Interpretation Recommended",
      summary: `The AI model produced a higher-priority diabetic retinopathy screening signal (${dr?.icdr_grade_label}, model score ${drRefPct}%). This is not a diagnosis; qualified professional review is recommended. Glaucoma model score ${glElevated ? `elevated (${glPct}%)` : `below the configured threshold (${glPct}%)`} ${vcdrClause}.`.replace(/\s+\./g, "."),
    };
  }

  if (drReferable && glElevated) {
    return {
      level: "review",
      headline: "Multiple AI Screening Flags — Professional Interpretation Recommended",
      summary: `The model flagged both diabetic retinopathy (${dr?.icdr_grade_label}, score ${drRefPct}%) and glaucoma model score (${glPct}%). These are research screening outputs, not diagnoses. Professional review is recommended ${vcdrClause}.`.replace(/\s+\./g, "."),
    };
  }

  if (drReferable) {
    return {
      level: "review",
      headline: "DR Screening Signal — Professional Review Recommended",
      summary: `The model produced a diabetic retinopathy screening signal (${dr?.icdr_grade_label}, score ${drRefPct}%). This does not establish a diagnosis. Glaucoma model score is below the configured threshold (${glPct}%) ${vcdrClause}.`.replace(/\s+\./g, "."),
    };
  }

  if (glElevated) {
    return {
      level: "review",
      headline: "Glaucoma Screening Signal — Professional Review Recommended",
      summary: `The glaucoma model score is above the configured screening threshold (${glPct}%) ${vcdrClause}. Diabetic retinopathy model output: ${dr?.icdr_grade_label || "not available"}. This is not a diagnosis; professional interpretation is required.`.replace(/\s+\./g, "."),
    };
  }

  return {
    level: "routine",
    headline: "No Elevated AI Screening Signal",
    summary: `No elevated AI screening signal was observed at the configured threshold (glaucoma model score ${glPct}%; diabetic retinopathy model output ${dr?.icdr_grade_label || "not available"}). This does not rule out disease and does not replace assessment by a qualified eye-care professional ${vcdrClause}.`.replace(/\s+\./g, "."),
  };
}
