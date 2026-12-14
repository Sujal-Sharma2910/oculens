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
      headline: "Image Quality Insufficient — Retake Recommended",
      summary:
        "Automated gradability checks flagged this scan for quality review. Please recapture a centered, well-focused fundus photograph or perform direct slit-lamp/ophthalmoscopy review.",
    };
  }

  const glElevated = s?.screening_category === "elevated_screening_score";
  const glPct = s ? (s.calibrated_probability * 100).toFixed(1) : null;
  const drGrade = dr?.icdr_grade ?? 0;
  const drRefPct = dr ? (dr.referable_dr_probability * 100).toFixed(1) : null;
  const drUrgent = drGrade >= 3 || (dr !== undefined && dr !== null && dr.vt_dr_probability >= 0.5);
  const drReferable = drGrade >= 2 || (dr !== undefined && dr !== null && dr.referable_dr_probability >= 0.5);

  const vcdrClause =
    vcdr !== undefined && vcdr !== null && !Number.isNaN(vcdr)
      ? vcdr >= 0.65
        ? `with elevated vCDR (${vcdr.toFixed(3)})`
        : vcdr >= 0.5
          ? `with borderline vCDR (${vcdr.toFixed(3)})`
          : `with typical vCDR (${vcdr.toFixed(3)})`
      : "";

  if (drUrgent) {
    return {
      level: "urgent",
      headline: "Urgent Ophthalmology Referral Advised",
      summary: `Vision-threatening Diabetic Retinopathy suspected (${dr?.icdr_grade_label}, Referable DR ${drRefPct}%). Glaucoma risk ${glElevated ? `elevated (${glPct}%)` : `low (${glPct}%)`} ${vcdrClause}.`.replace(/\s+\./g, "."),
    };
  }

  if (drReferable && glElevated) {
    return {
      level: "urgent",
      headline: "Multi-Disease Ophthalmology Referral Advised",
      summary: `Both Referable Diabetic Retinopathy (${dr?.icdr_grade_label}, ${drRefPct}%) and elevated Glaucoma risk (${glPct}%) detected ${vcdrClause}.`.replace(/\s+\./g, "."),
    };
  }

  if (drReferable) {
    return {
      level: "review",
      headline: "Ophthalmology Review Advised — Referable DR Detected",
      summary: `${dr?.icdr_grade_label} detected (Referable DR ${drRefPct}%). Glaucoma risk is low (${glPct}%) ${vcdrClause}.`.replace(/\s+\./g, "."),
    };
  }

  if (glElevated) {
    return {
      level: "review",
      headline: "Ophthalmology Review Advised — Elevated Glaucoma Risk",
      summary: `Elevated Glaucoma risk (${glPct}%) ${vcdrClause}. Diabetic Retinopathy screening is non-referable (${dr?.icdr_grade_label || "No DR"}).`.replace(/\s+\./g, "."),
    };
  }

  return {
    level: "routine",
    headline: "Routine Screening Follow-Up",
    summary: `No referable Glaucoma (${glPct}%) or Diabetic Retinopathy (${dr?.icdr_grade_label || "No DR"}) detected ${vcdrClause}.`.replace(/\s+\./g, "."),
  };
}
