#!/usr/bin/env python3
"""
OcuLens AI v4.0.1 Bugfix & Polish Patcher.

Applies idempotent updates to:
  1. backend/app/database/repository.py — adds verified EXP006b multi-center DR
     model card and zero-shot Messidor-2 (0.9454 AUROC) + IDRiD (0.9719 AUROC)
     benchmark rows so the Benchmarks & Models tabs display DR results.
  2. frontend/src/App.tsx — adds DR 512px to the live status pill, Stage 04
     (5-Stage ICDR DR) to the welcome checklist, and DR Zero-Shot KPI + telemetry
     cards to the Clinical Overview tab.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def patch_repository() -> None:
    p = ROOT / "backend/app/database/repository.py"
    src = p.read_text(encoding="utf-8")
    changed = False

    if "exp006b_dr_multicenter_convnext_tiny_512_v1" not in src:
        model_anchor = """            "official_test_oc_dice": 0.7527,
        },
    },
]"""
        model_insert = """            "official_test_oc_dice": 0.7527,
        },
    },
    {
        "version_tag": "exp006b_dr_multicenter_convnext_tiny_512_v1",
        "task": "diabetic_retinopathy_icdr_grading",
        "architecture": "convnext_tiny_dual_head_512",
        "checkpoint_name": "exp006b_dr_multicenter_convnext_tiny_512_best.pt",
        "input_resolution": 512,
        "dataset_version": "aptos2019_plus_ddr_multicenter_clean_14184",
        "split_version": "sha256_zero_leakage_lockbox_2190_hashes",
        "temperature": 1.0466,
        "recommended_threshold": 0.50,
        "status": "research_champion_dr",
        "limitations": [
            "Zero-shot validated on locked Messidor-2 (n=1,744) and IDRiD (n=455) with 0 SHA-256 overlaps; not clinically cleared for diagnosis.",
            "Trained on APTOS 2019 + DDR (14,184 images) with Ben Graham illumination blend and 2-view horizontal TTA.",
        ],
        "metrics": {
            "messidor2_zero_shot_ref_auroc": 0.9454,
            "messidor2_zero_shot_qwk": 0.7653,
            "messidor2_zero_shot_ece": 0.0476,
            "idrid_zero_shot_ref_auroc": 0.9719,
            "idrid_zero_shot_qwk": 0.8235,
            "idrid_zero_shot_ece": 0.0418,
        },
    },
]"""
        assert model_anchor in src, "Could not locate SEED_MODELS end in repository.py"
        src = src.replace(model_anchor, model_insert, 1)
        changed = True

    if "exp006b_dr_messidor2_zero_shot" not in src:
        eval_anchor = """        "leakage_audit_note": "Official Test.zip strictly held out from segmentation training.",
    },
]"""
        eval_insert = """        "leakage_audit_note": "Official Test.zip strictly held out from segmentation training.",
    },
    {
        "run_name": "exp006b_dr_messidor2_zero_shot",
        "model_version": "exp006b_dr_multicenter_convnext_tiny_512_v1",
        "dataset_name": "Messidor-2 (Zero-Shot DR, French Hospitals)",
        "split_type": "official_test",
        "n_samples": 1744,
        "n_positives": 467,
        "auroc": 0.9454,
        "auprc": 0.8631,
        "sensitivity": None,
        "specificity": None,
        "f1": None,
        "ece": 0.0476,
        "brier": 0.0819,
        "mean_dice": None,
        "od_dice": None,
        "oc_dice": None,
        "operating_point_note": "512x512 Dual-Head ConvNeXt-Tiny (APTOS+DDR, 2-view TTA); QWK=0.7653 (95% CI 0.737-0.789); T_ICDR=0.858, T_Ref=1.047.",
        "leakage_audit_note": "Strictly zero-shot: 0 overlaps against 2,190 SHA-256 lockbox hashes.",
    },
    {
        "run_name": "exp006b_dr_idrid_zero_shot",
        "model_version": "exp006b_dr_multicenter_convnext_tiny_512_v1",
        "dataset_name": "IDRiD (Zero-Shot DR, Indian Clinic)",
        "split_type": "official_test",
        "n_samples": 455,
        "n_positives": 273,
        "auroc": 0.9719,
        "auprc": 0.9866,
        "sensitivity": None,
        "specificity": None,
        "f1": None,
        "ece": 0.0418,
        "brier": 0.0651,
        "mean_dice": None,
        "od_dice": None,
        "oc_dice": None,
        "operating_point_note": "512x512 Dual-Head ConvNeXt-Tiny (APTOS+DDR, 2-view TTA); QWK=0.8235 (95% CI 0.781-0.849); perfect 5-grade monotonicity.",
        "leakage_audit_note": "Strictly zero-shot: 0 overlaps against 2,190 SHA-256 lockbox hashes.",
    },
]"""
        assert eval_anchor in src, "Could not locate SEED_EVALUATION_RUNS end in repository.py"
        src = src.replace(eval_anchor, eval_insert, 1)
        changed = True

    if changed:
        p.write_text(src, encoding="utf-8")
        print("[PATCHED] backend/app/database/repository.py (added EXP006b DR model + Messidor-2 & IDRiD benchmarks)")
    else:
        print("[SKIP] backend/app/database/repository.py already patched.")


def patch_app_tsx() -> None:
    p = ROOT / "frontend/src/App.tsx"
    src = p.read_text(encoding="utf-8")
    changed = False

    # 1. Status pill: add DR 512px indicator
    old_pill = '${gatekeeperActive ? " · Gatekeeper" : ""}`'
    new_pill = '${gatekeeperActive ? " · Gatekeeper" : ""}${health.dr_loaded ? " · DR 512px" : ""}`'
    if "DR 512px" not in src and old_pill in src:
        src = src.replace(old_pill, new_pill, 1)
        changed = True

    # 2. Welcome checklist: 3-stage -> 4-stage multi-disease + add Stage 04 DR
    if "execute the 3-stage ophthalmic inference pipeline:" in src:
        src = src.replace(
            "execute the 3-stage ophthalmic inference pipeline:",
            "execute the 4-stage multi-disease ophthalmic inference pipeline:",
            1,
        )
        changed = True

    step3_end = """                          <div className="step-desc">
                            Extracts vCDR, hCDR, and aCDR alongside border-shortcut-audited Grad-CAM heatmaps, with
                            one-click Print/PDF and JSON export.
                          </div>
                        </div>
                      </div>
                    </div>"""
    step4_block = """                          <div className="step-desc">
                            Extracts vCDR, hCDR, and aCDR alongside border-shortcut-audited Grad-CAM heatmaps, with
                            one-click Print/PDF and JSON export.
                          </div>
                        </div>
                      </div>
                      <div className="pipeline-step">
                        <div className="step-num">04</div>
                        <div>
                          <div className="step-title">5-Stage ICDR Diabetic Retinopathy (EXP006b 512px)</div>
                          <div className="step-desc">
                            Multi-center calibrated ConvNeXt-Tiny (APTOS + DDR) predicts ICDR Grade 0–4, Referable DR
                            (&ge;G2), and Vision-Threatening DR (&ge;G3) — zero-shot validated on Messidor-2 &amp; IDRiD.
                          </div>
                        </div>
                      </div>
                    </div>"""
    if "5-Stage ICDR Diabetic Retinopathy (EXP006b 512px)" not in src and step3_end in src:
        src = src.replace(step3_end, step4_block, 1)
        changed = True

    # 3. Clinical Overview KPI card for EXP006b DR Zero-Shot
    kpi_anchor = """              <div className="kpi-card">
                <div className="kpi-label">OD/OC U-Net Segmentation</div>"""
    kpi_dr = """              <div className="kpi-card">
                <div className="kpi-label">DR Zero-Shot (EXP006b 512px)</div>
                <div className="kpi-value">0.9454 / 0.9719</div>
                <div className="kpi-sub">
                  Ref-DR AUROC on Messidor-2 (ECE <strong>0.0476</strong>) &amp; IDRiD (ECE <strong>0.0418</strong>)
                </div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">OD/OC U-Net Segmentation</div>"""
    if "DR Zero-Shot (EXP006b 512px)" not in src and kpi_anchor in src:
        src = src.replace(kpi_anchor, kpi_dr, 1)
        changed = True

    # 4. Runtime Verification: add DR 512px stat
    rt_anchor = """                  <div className="mini-stat">
                    <div className="mini-stat-label">OD/OC U-Net</div>
                    <div className="mini-stat-val">{health?.segmentation_loaded ? "Loaded" : "Missing"}</div>
                  </div>
                </div>"""
    rt_new = """                  <div className="mini-stat">
                    <div className="mini-stat-label">OD/OC U-Net</div>
                    <div className="mini-stat-val">{health?.segmentation_loaded ? "Loaded" : "Missing"}</div>
                  </div>
                  <div className="mini-stat">
                    <div className="mini-stat-label">DR 512px</div>
                    <div className="mini-stat-val">{health?.dr_loaded ? "Loaded" : "Missing"}</div>
                  </div>
                </div>"""
    if '<div className="mini-stat-label">DR 512px</div>' not in src and rt_anchor in src:
        src = src.replace(rt_anchor, rt_new, 1)
        changed = True

    if changed:
        p.write_text(src, encoding="utf-8")
        print("[PATCHED] frontend/src/App.tsx (status pill, Stage 04 DR card, Clinical Overview DR KPI)")
    else:
        print("[SKIP] frontend/src/App.tsx already patched.")


def main() -> None:
    patch_repository()
    patch_app_tsx()
    # Run OD/OC post-process self-test
    subprocess.run([sys.executable, str(ROOT / "experiments/exp006/od_oc_postprocess.py")], check=True)
    print("\n[OK] OcuLens AI v4.0.1 bugfix & polish applied cleanly.")


if __name__ == "__main__":
    main()
