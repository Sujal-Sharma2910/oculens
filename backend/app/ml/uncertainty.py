"""
OcuLens AI — Calibrated Uncertainty Estimation & Human-Review Referral Policy.

Combines:
  - Calibrated predictive entropy (Shannon entropy of temperature-scaled probability)
  - Epistemic MC-Dropout standard deviation across stochastic forward passes
  - Ensemble member disagreement (std across individual member probabilities)
  - Operating-threshold proximity (borderline band around clinical threshold)

Explicitly distinguishes calibrated screening probability from clinical diagnostic
certainty and emits structured human-review referral flags when uncertainty is high.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Sequence

import numpy as np


@dataclass(frozen=True)
class UncertaintyThresholds:
    entropy_abstain: float = 0.55
    entropy_review: float = 0.45
    mc_std_abstain: float = 0.14
    mc_std_review: float = 0.08
    member_disagreement_review: float = 0.15
    borderline_margin: float = 0.08


@dataclass
class UncertaintySummary:
    predictive_entropy: float
    mc_dropout_std: float
    mc_passes: int
    member_disagreement_std: float
    margin_from_threshold: float
    confidence_tier: str  # "high" | "moderate" | "low"
    requires_human_review: bool
    review_reasons: List[str] = field(default_factory=list)
    abstain_reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def evaluate_screening_uncertainty(
    mean_prob: float,
    mc_probs: Sequence[float],
    member_probs: Sequence[float],
    threshold: float,
    predictive_entropy: float,
    cfg: UncertaintyThresholds = UncertaintyThresholds(),
) -> UncertaintySummary:
    """Evaluate calibrated epistemic & aleatoric uncertainty and referral triggers."""
    mc_arr = np.asarray(mc_probs, dtype=np.float64)
    mc_std = float(mc_arr.std()) if mc_arr.size > 1 else 0.0
    mc_passes = max(1, int(mc_arr.size))

    mem_arr = np.asarray(member_probs, dtype=np.float64)
    member_disagreement = float(mem_arr.std()) if mem_arr.size > 1 else 0.0

    margin = float(abs(float(mean_prob) - float(threshold)))
    entropy = float(max(0.0, predictive_entropy))

    abstain_reasons: List[str] = []
    review_reasons: List[str] = []

    if entropy >= cfg.entropy_abstain:
        abstain_reasons.append("high_predictive_entropy")
        review_reasons.append(
            f"High predictive entropy ({entropy:.3f} >= {cfg.entropy_abstain:.2f}): "
            "calibrated score is near maximum uncertainty."
        )
    elif entropy >= cfg.entropy_review:
        review_reasons.append(
            f"Moderate predictive entropy ({entropy:.3f}): human specialist review advised."
        )

    if mc_std >= cfg.mc_std_abstain:
        abstain_reasons.append("high_mc_dropout_variance")
        review_reasons.append(
            f"High stochastic MC-Dropout variance (std {mc_std:.3f} >= {cfg.mc_std_abstain:.2f})."
        )
    elif mc_std >= cfg.mc_std_review:
        review_reasons.append(
            f"Elevated MC-Dropout variance (std {mc_std:.3f}): verify findings with ophthalmologist."
        )

    if member_disagreement >= cfg.member_disagreement_review:
        review_reasons.append(
            f"Ensemble model disagreement (std {member_disagreement:.3f} across {mem_arr.size} models): "
            "independent CNN and ViT backbones diverged on this scan."
        )

    if margin < cfg.borderline_margin:
        review_reasons.append(
            f"Borderline screening score ({mean_prob:.1%} is within {cfg.borderline_margin:.0%} of "
            f"operating threshold {threshold:.0%}): clinical correlation required."
        )

    if abstain_reasons or member_disagreement >= 0.22:
        confidence_tier = "low"
    elif review_reasons:
        confidence_tier = "moderate"
    else:
        confidence_tier = "high"

    requires_human_review = bool(abstain_reasons or review_reasons or mean_prob >= threshold)

    return UncertaintySummary(
        predictive_entropy=round(entropy, 5),
        mc_dropout_std=round(mc_std, 5),
        mc_passes=mc_passes,
        member_disagreement_std=round(member_disagreement, 5),
        margin_from_threshold=round(margin, 5),
        confidence_tier=confidence_tier,
        requires_human_review=requires_human_review,
        review_reasons=review_reasons,
        abstain_reasons=abstain_reasons,
    )
