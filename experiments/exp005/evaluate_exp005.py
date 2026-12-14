#!/usr/bin/env python3
"""
OcuLens AI — EXP005 Unified Benchmark & Ensemble Evaluation Suite (Experiment D).

Evaluates existing baselines (exp002, exp003, exp004), new EXP005 checkpoints (A/B/C),
and calibrated logit-space ensembles (Experiment D) strictly zero-shot on:
  1. Chákṣu official Test.zip (n=336)
  2. Unseen Spanish PAPILA (n=420 definite eyes + 68 suspects analyzed separately)

Reports:
  - AUROC, AUPRC, Sensitivity, Specificity, F1, Balanced Accuracy, ECE, Brier, Confusion Matrix
  - Separate reporting of FROZEN calibration threshold vs. oracle ROC operating point
  - Whole-patient clustered bootstrap 95% CIs (B=2000) & paired ΔAUROC / ΔAUPRC p-values on PAPILA
  - Measured GPU inference latency (ms/image) and peak VRAM (MB)
  - Publication-ready ROC, PR, and Calibration Reliability plots (PNG)
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve
from torch.utils.data import DataLoader

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from experiments.exp005.train_exp005 import UnifiedFundusDataset, build_exp005_model
from scripts.prepare_chaksu_classification_manifest import _extract_partition_rows
from src.data.preprocessing import PreprocessConfig, preprocess_fundus_rgb, to_model_tensor_np
from src.evaluation.calibration import expected_calibration_error, sigmoid_np
from src.evaluation.metrics import compute_auroc, compute_binary_metrics, compute_pr_auc, sensitivity_at_specificity
from src.models.backbones import build_model
from src.training.recovery import safe_torch_load


def load_papila_records(papila_dir: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load PAPILA definite (0=healthy, 1=glaucoma) and suspect (2) cases separately."""
    base = papila_dir
    if not (base / "ClinicalData" / "patient_data_od.xlsx").is_file():
        matches = list(papila_dir.rglob("patient_data_od.xlsx"))
        if not matches:
            raise FileNotFoundError(f"Could not find patient_data_od.xlsx under {papila_dir}")
        base = matches[0].parent.parent
    clinical_dir = base / "ClinicalData"
    img_dir = base / "FundusImages"
    od_df = pd.read_excel(clinical_dir / "patient_data_od.xlsx", header=None).iloc[3:]
    os_df = pd.read_excel(clinical_dir / "patient_data_os.xlsx", header=None).iloc[3:]

    definite, suspects = [], []
    for eye_tag, df in (("OD", od_df), ("OS", os_df)):
        for _, row in df.iterrows():
            if pd.isna(row[0]) or pd.isna(row[3]):
                continue
            pid = str(row[0]).strip().lstrip("#").zfill(3)
            try:
                diag = int(float(row[3]))
            except Exception:
                continue
            img_path = img_dir / f"RET{pid}{eye_tag}.jpg"
            if not img_path.is_file():
                continue
            rec = {
                "image_id": f"RET{pid}{eye_tag}",
                "patient_id": f"P{pid}",
                "image_path": str(img_path),
                "source_dataset": "papila",
                "label": 1 if diag == 1 else (0 if diag == 0 else 2),
            }
            if diag in (0, 1):
                definite.append(rec)
            elif diag == 2:
                suspects.append(rec)
    return definite, suspects


def load_any_checkpoint(ckpt_path: Path, device: torch.device) -> Tuple[torch.nn.Module, int, float, float]:
    """Load either a legacy OcuLens checkpoint (exp002/003/004) or an EXP005 checkpoint."""
    ckpt = safe_torch_load(ckpt_path, map_location="cpu")
    cfg = ckpt.get("config", {})
    if cfg and "model" in cfg:
        model_cfg = dict(cfg["model"])
        model_cfg["init_checkpoint"] = ""
        model = build_exp005_model(model_cfg)
        img_size = int(ckpt.get("image_size", model_cfg.get("image_size", 384)))
    else:
        arch = str(ckpt.get("architecture", "convnext_tiny"))
        model = build_model(architecture=arch, pretrained=False, dropout=0.3)
        img_size = int(ckpt.get("image_size", 384))

    state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()
    temp = float(ckpt.get("calibration_temperature", ckpt.get("cal_temperature", ckpt.get("temperature", 1.0))))
    thr = float(ckpt.get("calibration_threshold_youden", ckpt.get("calibration_threshold", 0.50)))
    return model, img_size, temp, thr


def infer_records(
    model: torch.nn.Module,
    records: List[Dict[str, Any]],
    img_size: int,
    device: torch.device,
    zip_path: Optional[Path] = None,
) -> Tuple[np.ndarray, float, float]:
    """Run deterministic single-pass inference and measure real latency (ms/img) & peak VRAM (MB)."""
    pp_cfg = PreprocessConfig(image_size=img_size, crop_fov=True, apply_clahe=False)
    ds = UnifiedFundusDataset(records, pp_cfg, aug_mode="none", zip_path=zip_path)
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    logits_all: List[np.ndarray] = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            x = batch["image"].to(device, non_blocking=True)
            with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
                lg = model(x)
                if lg.ndim > 1:
                    lg = lg.squeeze(-1)
            logits_all.append(lg.float().cpu().numpy())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_img = elapsed_ms / max(1, len(records))
    peak_vram_mb = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
    return np.concatenate(logits_all), ms_per_img, peak_vram_mb


def patient_clustered_bootstrap(
    y_true: np.ndarray,
    probs: np.ndarray,
    patient_ids: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    uniq_p = np.unique(patient_ids)
    p_to_idx = {p: np.where(patient_ids == p)[0] for p in uniq_p}
    aurocs, auprcs = [], []
    for _ in range(n_boot):
        sampled_p = rng.choice(uniq_p, size=len(uniq_p), replace=True)
        idxs = np.concatenate([p_to_idx[p] for p in sampled_p])
        yb = y_true[idxs]
        if len(np.unique(yb)) < 2:
            continue
        pb = probs[idxs]
        aurocs.append(compute_auroc(yb, pb))
        auprcs.append(compute_pr_auc(yb, pb))
    return {
        "auroc_ci95": [round(float(np.percentile(aurocs, 2.5)), 5), round(float(np.percentile(aurocs, 97.5)), 5)],
        "auprc_ci95": [round(float(np.percentile(auprcs, 2.5)), 5), round(float(np.percentile(auprcs, 97.5)), 5)],
    }


def paired_bootstrap_diff(
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    patient_ids: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    uniq_p = np.unique(patient_ids)
    p_to_idx = {p: np.where(patient_ids == p)[0] for p in uniq_p}
    d_auc, d_pr = [], []
    for _ in range(n_boot):
        sampled_p = rng.choice(uniq_p, size=len(uniq_p), replace=True)
        idxs = np.concatenate([p_to_idx[p] for p in sampled_p])
        yb = y_true[idxs]
        if len(np.unique(yb)) < 2:
            continue
        d_auc.append(compute_auroc(yb, probs_a[idxs]) - compute_auroc(yb, probs_b[idxs]))
        d_pr.append(compute_pr_auc(yb, probs_a[idxs]) - compute_pr_auc(yb, probs_b[idxs]))
    d_auc_arr, d_pr_arr = np.asarray(d_auc), np.asarray(d_pr)
    p_auc = float(2.0 * min(np.mean(d_auc_arr <= 0), np.mean(d_auc_arr >= 0)))
    p_pr = float(2.0 * min(np.mean(d_pr_arr <= 0), np.mean(d_pr_arr >= 0)))
    return {
        "delta_auroc": round(float(compute_auroc(y_true, probs_a) - compute_auroc(y_true, probs_b)), 5),
        "delta_auroc_ci95": [round(float(np.percentile(d_auc_arr, 2.5)), 5), round(float(np.percentile(d_auc_arr, 97.5)), 5)],
        "delta_auroc_p": round(min(1.0, p_auc), 5),
        "delta_auprc": round(float(compute_pr_auc(y_true, probs_a) - compute_pr_auc(y_true, probs_b)), 5),
        "delta_auprc_ci95": [round(float(np.percentile(d_pr_arr, 2.5)), 5), round(float(np.percentile(d_pr_arr, 97.5)), 5)],
        "delta_auprc_p": round(min(1.0, p_pr), 5),
    }


def compute_full_metrics(y_true: np.ndarray, probs: np.ndarray, frozen_thr: float) -> Dict[str, Any]:
    m50 = compute_binary_metrics(y_true, probs, threshold=0.50)
    m_frozen = compute_binary_metrics(y_true, probs, threshold=frozen_thr)
    s95, thr95 = sensitivity_at_specificity(y_true, probs, target_spec=0.95)
    tn, fp, fn, tp = confusion_matrix(y_true, (probs >= frozen_thr).astype(int), labels=[0, 1]).ravel()
    return {
        "auroc": round(float(compute_auroc(y_true, probs)), 5),
        "auprc": round(float(compute_pr_auc(y_true, probs)), 5),
        "ece": round(float(expected_calibration_error(y_true, probs)["ece"]), 5),
        "brier": round(float(np.mean((probs - y_true) ** 2)), 5),
        "frozen_calibration_threshold": round(float(frozen_thr), 4),
        "at_frozen_threshold": {
            "sensitivity": round(float(m_frozen["sensitivity"]), 5),
            "specificity": round(float(m_frozen["specificity"]), 5),
            "f1": round(float(m_frozen["f1"]), 5),
            "balanced_accuracy": round(0.5 * (float(m_frozen["sensitivity"]) + float(m_frozen["specificity"])), 5),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        },
        "at_0.50": {
            "sensitivity": round(float(m50["sensitivity"]), 5),
            "specificity": round(float(m50["specificity"]), 5),
            "f1": round(float(m50["f1"]), 5),
            "balanced_accuracy": round(0.5 * (float(m50["sensitivity"]) + float(m50["specificity"])), 5),
        },
        "oracle_roc_sens_at_95_spec": {
            "sensitivity": round(float(s95), 5),
            "oracle_threshold": round(float(thr95), 4),
        },
    }


def save_diagnostic_plots(
    cohort_name: str,
    y_true: np.ndarray,
    model_probs: Dict[str, np.ndarray],
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=140)
    for name, probs in model_probs.items():
        fpr, tpr, _ = roc_curve(y_true, probs)
        prec, rec, _ = precision_recall_curve(y_true, probs)
        auc = compute_auroc(y_true, probs)
        ap = compute_pr_auc(y_true, probs)
        axes[0].plot(fpr, tpr, label=f"{name} ({auc:.3f})", linewidth=1.8)
        axes[1].plot(rec, prec, label=f"{name} ({ap:.3f})", linewidth=1.8)

        bins = np.linspace(0.0, 1.0, 11)
        bin_ids = np.digitize(probs, bins) - 1
        bx, by = [], []
        for b in range(10):
            mask = bin_ids == b
            if mask.sum() > 0:
                bx.append(probs[mask].mean())
                by.append(y_true[mask].mean())
        axes[2].plot(bx, by, marker="o", label=name, linewidth=1.6)

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set(title=f"{cohort_name} — ROC", xlabel="False Positive Rate", ylabel="True Positive Rate")
    axes[0].legend(fontsize=8)
    axes[1].set(title=f"{cohort_name} — Precision-Recall", xlabel="Recall", ylabel="Precision")
    axes[1].legend(fontsize=8)
    axes[2].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[2].set(title=f"{cohort_name} — Calibration", xlabel="Mean Predicted Prob", ylabel="Empirical Positive Rate")
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / f"{cohort_name.lower().replace(' ', '_')}_roc_pr_cal.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="OcuLens AI — EXP005 Benchmark & Experiment D Ensemble Evaluator")
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="List of name=path pairs, e.g. exp004=artifacts/checkpoints/exp004_...pt exp005a=experiments/exp005/artifacts/...",
    )
    parser.add_argument(
        "--ensembles",
        nargs="*",
        default=[],
        help="Optional Experiment D ensembles as ens_name=m1+m2 (equal-weight calibrated logit averaging)",
    )
    parser.add_argument("--baseline-name", type=str, default="exp004", help="Reference model name for paired ΔAUROC/ΔAUPRC tests")
    parser.add_argument("--chaksu-dir", type=Path, default=Path("data/chaksu"))
    parser.add_argument("--papila-dir", type=Path, default=Path("external_unseen_papila"))
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/exp005/artifacts/evaluation"))
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    ch_test_zip = args.chaksu_dir / "Test.zip"
    ch_rows = _extract_partition_rows(ch_test_zip, args.chaksu_dir, "test")
    ch_y = np.asarray([int(r["label"]) for r in ch_rows], dtype=int)

    pap_def, pap_susp = load_papila_records(args.papila_dir)
    pap_y = np.asarray([int(r["label"]) for r in pap_def], dtype=int)
    pap_pids = np.asarray([r["patient_id"] for r in pap_def])

    results: Dict[str, Any] = {"models": {}, "ensembles": {}, "paired_tests_vs_baseline": {}}
    cal_logits_ch: Dict[str, np.ndarray] = {}
    cal_logits_pap: Dict[str, np.ndarray] = {}
    cal_logits_susp: Dict[str, np.ndarray] = {}
    ch_probs_plot: Dict[str, np.ndarray] = {}
    pap_probs_plot: Dict[str, np.ndarray] = {}

    for spec in args.models:
        name, raw_path = spec.split("=", 1)
        ckpt_path = Path(raw_path)
        print(f"[Eval] Loading {name} from {ckpt_path} ...")
        model, img_size, temp, frozen_thr = load_any_checkpoint(ckpt_path, device)

        ch_lg, ch_ms, ch_vram = infer_records(model, ch_rows, img_size, device, zip_path=ch_test_zip)
        pap_lg, pap_ms, pap_vram = infer_records(model, pap_def, img_size, device)
        susp_lg, _, _ = infer_records(model, pap_susp, img_size, device)

        cal_logits_ch[name] = ch_lg / temp
        cal_logits_pap[name] = pap_lg / temp
        cal_logits_susp[name] = susp_lg / temp

        ch_p = sigmoid_np(cal_logits_ch[name])
        pap_p = sigmoid_np(cal_logits_pap[name])
        susp_p = sigmoid_np(cal_logits_susp[name])
        ch_probs_plot[name] = ch_p
        pap_probs_plot[name] = pap_p

        ch_m = compute_full_metrics(ch_y, ch_p, frozen_thr)
        pap_m = compute_full_metrics(pap_y, pap_p, frozen_thr)
        pap_m.update(patient_clustered_bootstrap(pap_y, pap_p, pap_pids, n_boot=args.n_boot))
        pap_m["mean_prob_healthy"] = round(float(pap_p[pap_y == 0].mean()), 4)
        pap_m["mean_prob_suspect_separate_n68"] = round(float(susp_p.mean()), 4)
        pap_m["mean_prob_glaucoma"] = round(float(pap_p[pap_y == 1].mean()), 4)

        results["models"][name] = {
            "checkpoint": str(ckpt_path),
            "image_size": img_size,
            "calibration_temperature": round(temp, 5),
            "measured_inference_ms_per_img": round(0.5 * (ch_ms + pap_ms), 2),
            "measured_peak_vram_mb": round(max(ch_vram, pap_vram), 1),
            "chaksu_official_test": ch_m,
            "papila_unseen_external": pap_m,
        }
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Experiment D: Calibrated Logit-Space Ensembles
    for ens_spec in args.ensembles:
        ens_name, members_str = ens_spec.split("=", 1)
        members = [m.strip() for m in members_str.split("+") if m.strip()]
        ch_p = sigmoid_np(np.mean([cal_logits_ch[m] for m in members], axis=0))
        pap_p = sigmoid_np(np.mean([cal_logits_pap[m] for m in members], axis=0))
        susp_p = sigmoid_np(np.mean([cal_logits_susp[m] for m in members], axis=0))
        ch_probs_plot[ens_name] = ch_p
        pap_probs_plot[ens_name] = pap_p

        ch_m = compute_full_metrics(ch_y, ch_p, 0.50)
        pap_m = compute_full_metrics(pap_y, pap_p, 0.50)
        pap_m.update(patient_clustered_bootstrap(pap_y, pap_p, pap_pids, n_boot=args.n_boot))
        pap_m["mean_prob_healthy"] = round(float(pap_p[pap_y == 0].mean()), 4)
        pap_m["mean_prob_suspect_separate_n68"] = round(float(susp_p.mean()), 4)
        pap_m["mean_prob_glaucoma"] = round(float(pap_p[pap_y == 1].mean()), 4)

        results["ensembles"][ens_name] = {
            "members": members,
            "chaksu_official_test": ch_m,
            "papila_unseen_external": pap_m,
        }

    # Paired significance tests against baseline on PAPILA
    if args.baseline_name in pap_probs_plot:
        base_p = pap_probs_plot[args.baseline_name]
        for name, p in pap_probs_plot.items():
            if name != args.baseline_name:
                results["paired_tests_vs_baseline"][f"{name}_vs_{args.baseline_name}"] = paired_bootstrap_diff(
                    pap_y, p, base_p, pap_pids, n_boot=args.n_boot
                )

    save_diagnostic_plots("Chaksu Official Test", ch_y, ch_probs_plot, args.out_dir)
    save_diagnostic_plots("PAPILA Unseen External", pap_y, pap_probs_plot, args.out_dir)

    out_json = args.out_dir / "exp005_benchmark_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n=== EXP005 Evaluation Saved ===\n" + str(out_json))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
