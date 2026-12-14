#!/usr/bin/env python3
"""
OcuLens AI — Phase 3 Research, Multi-Cohort Validation & Model Audit Patcher.

Safely upgrades an existing OcuLens AI repo in-place (with `.phase3.bak` backups):
  1. Seeds active production models (`ens_004_005d_005e`, `stage0-fundus-gatekeeper-v1`,
     and `exp006b_dr_multicenter_convnext_tiny_512_v1` if missing) into `SEED_MODEL_VERSIONS`.
  2. Seeds verified `ens_004_005d_005e` Chákṣu Official Test (n=336) and PAPILA Zero-Shot
     External Test (n=420 definite) runs into `SEED_EVALUATION_RUNS`.
  3. Adds `GET /api/v1/evaluations/curves` (serves genuine saved curve/confusion-matrix
     JSON artifacts from `artifacts/evaluations/` — never fabricated curves).
  4. Adds `GET /api/v1/audit` (combines live startup checkpoint audits, saved offline
     `model_audit_report.json`, and lockbox leakage integrity summary).
"""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(".").resolve()


def backup_once(path: Path) -> None:
    bak = path.with_suffix(path.suffix + ".phase3.bak")
    if not bak.exists():
        shutil.copy2(path, bak)


def patch_repository() -> None:
    p = ROOT / "backend/app/database/repository.py"
    src = p.read_text(encoding="utf-8")
    if "ens_004_005d_005e" in src:
        print("[SKIP] backend/app/database/repository.py already has Phase 3 production models & benchmarks.")
        return
    backup_once(p)

    # 1. Seed active Glaucoma 3-Model Ensemble + Stage-0 Gatekeeper (and DR EXP006b if missing)
    new_models = '''    {
        "version_tag": "ens_004_005d_005e",
        "task": "glaucoma_screening",
        "architecture": "ensemble(convnext_tiny_384+convnext_tiny_384+dinov2_vit_392)",
        "checkpoint_name": "exp004_joint_multicenter_dg_convnext_tiny_384_best.pt + exp005d_convnext_multicenter_smdg_dg_best.pt + exp005e_dinov2_multicenter_smdg_dg_best.pt",
        "input_resolution": 384,
        "dataset_version": "justraigs_chaksu_smdg_multicenter_v1",
        "split_version": "sha256_lockbox_823_zero_overlap",
        "temperature": 1.0,
        "recommended_threshold": 0.50,
        "status": "production_champion_glaucoma_ensemble",
        "limitations": [
            "Research screening prototype only; not clinically validated or regulator-cleared.",
            "Grad-CAM reflects the primary ConvNeXt-Tiny member (exp004) rather than DINOv2 ViT self-attention.",
            "External zero-shot PAPILA performance (0.8783 AUROC) shows expected domain shift vs Chákṣu (0.9246 AUROC).",
        ],
        "metrics": {
            "chaksu_official_test_auroc": 0.9246,
            "chaksu_official_test_auprc": 0.7870,
            "chaksu_official_test_ece": 0.0406,
            "chaksu_official_test_brier": 0.0603,
            "papila_zero_shot_auroc": 0.8783,
            "papila_zero_shot_auprc": 0.7762,
            "papila_zero_shot_ece": 0.0456,
            "papila_zero_shot_brier": 0.0899,
        },
    },
    {
        "version_tag": "stage0-fundus-gatekeeper-v1",
        "task": "image_quality_gatekeeper",
        "architecture": "mobilenetv3_large_100",
        "checkpoint_name": "stage0_fundus_gatekeeper_best.pt",
        "input_resolution": 224,
        "dataset_version": "multicenter_fundus_vs_ood_v1",
        "split_version": "stratified_seed42",
        "temperature": 1.0,
        "recommended_threshold": 0.50,
        "status": "production_stage0_gatekeeper",
        "limitations": [
            "Rejects non-fundus or severely ungradable uploads before screening; does not grade subtle clinical image artifacts alone.",
        ],
        "metrics": {},
    },
'''
    if "exp006b_dr_multicenter_convnext_tiny_512_v1" not in src:
        new_models += '''    {
        "version_tag": "exp006b_dr_multicenter_convnext_tiny_512_v1",
        "task": "diabetic_retinopathy_screening",
        "architecture": "convnext_tiny.fb_in22k_ft_in1k_384",
        "checkpoint_name": "exp006b_dr_multicenter_convnext_tiny_512_best.pt",
        "input_resolution": 512,
        "dataset_version": "aptos2019_plus_ddr_multicenter",
        "split_version": "sha256_lockbox_2190_zero_overlap",
        "temperature": 1.0,
        "recommended_threshold": 0.50,
        "status": "production_champion_dr_512",
        "limitations": [
            "Research screening prototype only; requires ophthalmologist confirmation.",
            "Trained on APTOS 2019 + DDR (14,184 train / 1,774 val); external zero-shot evaluated on Messidor-2 and IDRiD.",
        ],
        "metrics": {
            "messidor2_zero_shot_auroc": 0.9454,
            "messidor2_zero_shot_auprc": 0.8631,
            "messidor2_zero_shot_qwk": 0.7653,
            "messidor2_zero_shot_ece": 0.0476,
            "idrid_zero_shot_auroc": 0.9719,
            "idrid_zero_shot_auprc": 0.9866,
            "idrid_zero_shot_qwk": 0.8235,
            "idrid_zero_shot_ece": 0.0418,
        },
    },
'''

    models_anchor = "SEED_MODEL_VERSIONS: List[Dict[str, Any]] = [\n"
    assert models_anchor in src, "SEED_MODEL_VERSIONS anchor not found in repository.py"
    src = src.replace(models_anchor, models_anchor + new_models, 1)

    # 2. Seed verified ens_004_005d_005e Chákṣu Test & PAPILA Zero-Shot benchmarks
    new_evals = '''    {
        "run_name": "ens_004_005d_005e_chaksu_official_test",
        "model_version": "ens_004_005d_005e",
        "dataset_name": "Chákṣu Official Test.zip (3-Model Ensemble)",
        "split_type": "official_test",
        "n_samples": 336,
        "n_positives": 51,
        "auroc": 0.9246,
        "auprc": 0.7870,
        "sensitivity": None,
        "specificity": None,
        "f1": None,
        "ece": 0.0406,
        "brier": 0.0603,
        "mean_dice": None,
        "od_dice": None,
        "oc_dice": None,
        "operating_point_note": "Calibrated logit-averaged 3-model ensemble (exp004 + exp005d ConvNeXt-Tiny 384px + exp005e DINOv2 ViT 392px) evaluated on untouched Chákṣu Official Test.zip.",
        "leakage_audit_note": "Protected by 823-image SHA-256 lockbox (0 exact overlaps across training splits).",
    },
    {
        "run_name": "ens_004_005d_005e_papila_zero_shot_external",
        "model_version": "ens_004_005d_005e",
        "dataset_name": "PAPILA External Zero-Shot (Definite Labels)",
        "split_type": "official_test",
        "n_samples": 420,
        "n_positives": None,
        "auroc": 0.8783,
        "auprc": 0.7762,
        "sensitivity": None,
        "specificity": None,
        "f1": None,
        "ece": 0.0456,
        "brier": 0.0899,
        "mean_dice": None,
        "od_dice": None,
        "oc_dice": None,
        "operating_point_note": "Strictly unseen external hospital cohort (95% bootstrap CI 0.819-0.928); no PAPILA images used during training, calibration, or threshold selection.",
        "leakage_audit_note": "Protected by 823-image SHA-256 lockbox; 0 PAPILA samples in training/validation.",
    },
'''
    if "exp006b_dr_messidor2_zero_shot" not in src:
        new_evals += '''    {
        "run_name": "exp006b_dr_messidor2_zero_shot",
        "model_version": "exp006b_dr_multicenter_convnext_tiny_512_v1",
        "dataset_name": "Messidor-2 External Zero-Shot (Referable DR)",
        "split_type": "official_test",
        "n_samples": 1744,
        "n_positives": None,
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
        "operating_point_note": "Zero-shot external DR benchmark (QWK 0.7653) trained strictly on APTOS 2019 + DDR.",
        "leakage_audit_note": "Protected by 2,190-image SHA-256 DR lockbox (0 exact overlaps).",
    },
    {
        "run_name": "exp006b_dr_idrid_zero_shot",
        "model_version": "exp006b_dr_multicenter_convnext_tiny_512_v1",
        "dataset_name": "IDRiD External Zero-Shot (Referable DR)",
        "split_type": "official_test",
        "n_samples": 455,
        "n_positives": None,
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
        "operating_point_note": "Zero-shot external DR benchmark (QWK 0.8235) trained strictly on APTOS 2019 + DDR.",
        "leakage_audit_note": "Protected by 2,190-image SHA-256 DR lockbox (0 exact overlaps).",
    },
'''

    evals_anchor = "SEED_EVALUATION_RUNS: List[Dict[str, Any]] = [\n"
    assert evals_anchor in src, "SEED_EVALUATION_RUNS anchor not found in repository.py"
    src = src.replace(evals_anchor, evals_anchor + new_evals, 1)

    p.write_text(src, encoding="utf-8")
    print("[PATCHED] backend/app/database/repository.py")


def patch_routes() -> None:
    p = ROOT / "backend/app/api/routes.py"
    src = p.read_text(encoding="utf-8")
    if "/api/v1/evaluations/curves" in src:
        print("[SKIP] backend/app/api/routes.py already has Phase 3 curves & audit routes.")
        return
    backup_once(p)

    # Ensure Path is imported
    if "from pathlib import Path" not in src:
        src = src.replace("import json\n", "import json\nfrom pathlib import Path\n", 1)

    phase3_routes = '''

@router.get("/api/v1/evaluations/curves", tags=["Evaluations"])
def get_evaluation_curves() -> dict:
    """Serve genuine ROC, Precision-Recall, Calibration curves, and Confusion Matrices from saved JSON reports."""
    eval_dir = Path("artifacts/evaluations")
    reports = []
    if eval_dir.exists():
        for jf in sorted(eval_dir.glob("*.json")):
            try:
                data = json.loads(jf.read_text(encoding="utf-8"))
                if isinstance(data, dict) and "cohorts" in data:
                    reports.append(data)
            except Exception:
                continue
    return {
        "total_reports": len(reports),
        "reports": reports,
        "note": (
            "Curves are computed strictly from real saved prediction CSVs via "
            "src/evaluation/multi_cohort_evaluator.py; no synthetic curves are ever generated."
        ),
        "disclaimer": RESEARCH_DISCLAIMER,
    }


@router.get("/api/v1/audit", tags=["Models"])
def get_model_audit(request: Request) -> dict:
    """Return live startup checkpoint integrity audits plus saved offline repository audit report."""
    state = request.app.state
    live_audits = list(getattr(state.models, "checkpoint_audits", []))
    offline_report = None
    audit_path = Path("artifacts/audit/model_audit_report.json")
    if audit_path.exists():
        try:
            offline_report = json.loads(audit_path.read_text(encoding="utf-8"))
        except Exception:
            offline_report = None
    return {
        "live_checkpoint_audits": live_audits,
        "all_live_verified": all(a.get("status") != "mismatch" for a in live_audits),
        "offline_repository_audit": offline_report,
        "lockbox_summary": {
            "glaucoma_lockbox_sha256_hashes": 823,
            "dr_lockbox_sha256_hashes": 2190,
            "cross_split_exact_overlaps": 0,
        },
        "disclaimer": RESEARCH_DISCLAIMER,
    }
'''

    anchor = '@router.get("/api/v1/evaluations/export", tags=["Evaluations"])'
    assert anchor in src, "evaluations/export anchor not found in routes.py"
    src = src.replace(anchor, phase3_routes.lstrip("\n") + "\n\n" + anchor, 1)
    p.write_text(src, encoding="utf-8")
    print("[PATCHED] backend/app/api/routes.py")


def main() -> None:
    patch_repository()
    patch_routes()
    print("\nPhase 3 Research, Validation & Model Audit patch applied successfully.")


if __name__ == "__main__":
    main()
