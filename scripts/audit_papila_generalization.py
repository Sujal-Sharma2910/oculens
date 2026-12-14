#!/usr/bin/env python3
"""
OcuLens AI — Rigorous PAPILA External Generalization Audit & Controlled Experiments.

Implements Phases 1–5 with strict experimental safeguards:
  - Zero training or hyperparameter tuning on PAPILA evaluation labels.
  - Preserves all existing checkpoints (exp002, exp003) read-only.
  - Patient-level clustered bootstrap 95% CIs (resampling whole patients, OD+OS together).
  - Paired patient-level bootstrap significance test (delta AUROC / AUPRC).
  - Quantitative domain-shift profiling (Chákṣu Test.zip vs. PAPILA FundusImages).
  - Controlled zero-shot ablations:
      H1: Anatomically valid 2-view H-flip TTA vs. 4-view H+V flip TTA
      H2: Fixed a-priori 50/50 ensemble (exp002 + exp003) in logit and probability space
      H3: Inference-time LAB-CLAHE normalization ablation
      H4: Patient-grouped 5-fold OOF site recalibration (clearly separated from zero-shot)
  - Saves JSON report + publication-ready plots + Grad-CAM comparison grid to artifacts/papila_audit/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import torch

from src.data.preprocessing import PreprocessConfig, preprocess_fundus_rgb, to_model_tensor_np
from src.evaluation.calibration import expected_calibration_error, fit_temperature_scaling, sigmoid_np
from src.evaluation.metrics import (
    compute_auroc,
    compute_binary_metrics,
    compute_pr_auc,
    compute_roc_curve,
    sensitivity_at_specificity,
)
from src.explainability.gradcam import GradCAM, overlay_gradcam_on_rgb
from src.models.backbones import build_model
from src.training.recovery import safe_torch_load


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_papila_metadata(papila_root: Path) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load PAPILA OD/OS clinical tables and verify strict schema & integrity."""
    candidates = sorted(papila_root.glob("PapilaDB-PAPILA-*"))
    base = candidates[0] if candidates else papila_root
    fundus_dir = base / "FundusImages"
    clin_dir = base / "ClinicalData"
    if not fundus_dir.exists() or not clin_dir.exists():
        raise FileNotFoundError(f"Expected FundusImages/ and ClinicalData/ under {base}")

    records: List[Dict[str, Any]] = []
    seen_hashes: Dict[str, str] = {}
    duplicate_hashes: List[Tuple[str, str]] = []

    for side, fname in [("OD", "patient_data_od.xlsx"), ("OS", "patient_data_os.xlsx")]:
        xlsx = clin_dir / fname
        df = pd.read_excel(xlsx, header=None).iloc[3:]
        for _, row in df.iterrows():
            if pd.isna(row[0]) or pd.isna(row[3]):
                continue
            pid_num = str(row[0]).strip().lstrip("#").zfill(3)
            diag = int(row[3])
            img_path = fundus_dir / f"RET{pid_num}{side}.jpg"
            if not img_path.exists():
                continue
            raw_bytes = img_path.read_bytes()
            h = sha256_bytes(raw_bytes)
            if h in seen_hashes:
                duplicate_hashes.append((seen_hashes[h], img_path.name))
            else:
                seen_hashes[h] = img_path.name

            def _safe_float(val: Any) -> Optional[float]:
                try:
                    return None if pd.isna(val) else float(val)
                except Exception:
                    return None

            records.append(
                {
                    "patient_id": f"PAPILA_{pid_num}",
                    "side": side,
                    "filename": img_path.name,
                    "image_path": str(img_path),
                    "sha256": h,
                    "diagnosis": diag,  # 0=Healthy, 1=Glaucoma, 2=Suspect
                    "age": _safe_float(row[1]),
                    "gender": None if pd.isna(row[2]) else int(row[2]),
                    "phakic": None if pd.isna(row[7]) else int(row[7]),
                    "iop_pneumatic": _safe_float(row[8]),
                    "vf_md": _safe_float(row[12]) if len(row) > 12 else None,
                }
            )

    meta_df = pd.DataFrame(records)
    audit = {
        "base_dir": str(base),
        "total_images_matched": int(len(meta_df)),
        "unique_patients": int(meta_df["patient_id"].nunique()),
        "n_healthy_0": int((meta_df["diagnosis"] == 0).sum()),
        "n_glaucoma_1": int((meta_df["diagnosis"] == 1).sum()),
        "n_suspect_2": int((meta_df["diagnosis"] == 2).sum()),
        "n_definite_binary": int(meta_df["diagnosis"].isin([0, 1]).sum()),
        "definite_prevalence": round(float((meta_df["diagnosis"] == 1).sum() / max(1, meta_df["diagnosis"].isin([0, 1]).sum())), 5),
        "duplicate_sha256_within_papila": len(duplicate_hashes),
        "bilateral_patients_in_definite": int(
            meta_df[meta_df["diagnosis"].isin([0, 1])].groupby("patient_id").size().gt(1).sum()
        ),
    }
    return meta_df, audit


def check_chaksu_overlap_and_domain_stats(
    papila_df: pd.DataFrame,
    chaksu_test_zip: Optional[Path],
    out_dir: Path,
) -> Dict[str, Any]:
    """Compare raw & preprocessed RGB/LAB/FOV statistics between PAPILA and Chákṣu Test.zip."""
    import zipfile, io

    def _image_stats(rgb: np.ndarray) -> Dict[str, float]:
        h, w = rgb.shape[:2]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        fg = gray > 10
        fg_ratio = float(fg.mean())
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        rgb_f = rgb.astype(np.float32) / 255.0
        fg_rgb = rgb_f[fg] if fg.sum() > 100 else rgb_f.reshape(-1, 3)
        fg_l = lab[:, :, 0][fg] if fg.sum() > 100 else lab[:, :, 0].reshape(-1)
        return {
            "width": float(w),
            "height": float(h),
            "aspect_ratio": float(w / max(h, 1)),
            "fg_ratio": fg_ratio,
            "r_mean": float(fg_rgb[:, 0].mean()),
            "g_mean": float(fg_rgb[:, 1].mean()),
            "b_mean": float(fg_rgb[:, 2].mean()),
            "r_std": float(fg_rgb[:, 0].std()),
            "g_std": float(fg_rgb[:, 1].std()),
            "b_std": float(fg_rgb[:, 2].std()),
            "l_mean": float(fg_l.mean()),
            "l_std": float(fg_l.std()),
        }

    papila_stats = []
    for p in papila_df["image_path"]:
        rgb = np.asarray(Image.open(p).convert("RGB"))
        papila_stats.append(_image_stats(rgb))
    papila_stats_df = pd.DataFrame(papila_stats)

    result: Dict[str, Any] = {
        "papila": {k: round(float(papila_stats_df[k].mean()), 4) for k in papila_stats_df.columns},
        "chaksu_exact_sha256_overlap": None,
        "chaksu": None,
    }

    if chaksu_test_zip and chaksu_test_zip.exists():
        papila_hashes = set(papila_df["sha256"].tolist())
        overlap = 0
        chaksu_stats = []
        with zipfile.ZipFile(chaksu_test_zip, "r") as zf:
            members = [
                m for m in zf.namelist()
                if m.lower().endswith((".png", ".jpg", ".jpeg"))
                and "original" in m.lower()
                and not Path(m).name.startswith("._")
            ]
            for m in members:
                raw = zf.read(m)
                if sha256_bytes(raw) in papila_hashes:
                    overlap += 1
                rgb = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
                chaksu_stats.append(_image_stats(rgb))
        chaksu_stats_df = pd.DataFrame(chaksu_stats)
        result["chaksu_exact_sha256_overlap"] = overlap
        result["chaksu_n_sampled"] = len(chaksu_stats_df)
        result["chaksu"] = {k: round(float(chaksu_stats_df[k].mean()), 4) for k in chaksu_stats_df.columns}

        # Plot domain shift comparison
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
        for ax, col, title in [
            (axes[0], "r_mean", "Foreground Red Mean"),
            (axes[1], "g_mean", "Foreground Green Mean"),
            (axes[2], "l_std", "LAB Luminance Contrast (Std)"),
        ]:
            ax.hist(papila_stats_df[col], bins=24, alpha=0.6, density=True, label="PAPILA (Spain)", color="#0f766e")
            ax.hist(chaksu_stats_df[col], bins=24, alpha=0.6, density=True, label="Chákṣu Test (India)", color="#d97706")
            ax.set_title(title)
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.25)
        fig.suptitle("Quantitative Retinal Acquisition Shift: PAPILA vs. Chákṣu", fontweight="bold")
        fig.tight_layout()
        fig.savefig(out_dir / "domain_shift_distributions.png", dpi=150)
        plt.close(fig)

    return result


def patient_clustered_bootstrap(
    y_true: np.ndarray,
    probs: np.ndarray,
    patient_ids: np.ndarray,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Resample whole patients with replacement to produce 95% CIs for all key metrics."""
    rng = np.random.default_rng(seed)
    unique_pids = np.unique(patient_ids)
    pid_to_idx = {pid: np.where(patient_ids == pid)[0] for pid in unique_pids}

    buckets: Dict[str, List[float]] = {
        "auroc": [],
        "auprc": [],
        "sens_at_0.50": [],
        "spec_at_0.50": [],
        "f1_at_0.50": [],
        "sens_at_0.56": [],
        "spec_at_0.56": [],
        "f1_at_0.56": [],
        "ece": [],
        "brier": [],
    }
    for _ in range(n_bootstrap):
        sampled = rng.choice(unique_pids, size=len(unique_pids), replace=True)
        idx = np.concatenate([pid_to_idx[p] for p in sampled])
        yt, yp = y_true[idx], probs[idx]
        if yt.sum() == 0 or yt.sum() == len(yt):
            continue
        buckets["auroc"].append(compute_auroc(yt, yp))
        buckets["auprc"].append(compute_pr_auc(yt, yp))
        m50 = compute_binary_metrics(yt, yp, threshold=0.50)
        m56 = compute_binary_metrics(yt, yp, threshold=0.56)
        buckets["sens_at_0.50"].append(float(m50["sensitivity"]))
        buckets["spec_at_0.50"].append(float(m50["specificity"]))
        buckets["f1_at_0.50"].append(float(m50["f1"]))
        buckets["sens_at_0.56"].append(float(m56["sensitivity"]))
        buckets["spec_at_0.56"].append(float(m56["specificity"]))
        buckets["f1_at_0.56"].append(float(m56["f1"]))
        buckets["ece"].append(float(expected_calibration_error(yt, yp)["ece"]))
        buckets["brier"].append(float(np.mean((yp - yt) ** 2)))

    out: Dict[str, Dict[str, float]] = {}
    for k, vals in buckets.items():
        arr = np.asarray(vals, dtype=np.float64)
        out[k] = {
            "mean": round(float(arr.mean()), 5),
            "ci95_low": round(float(np.percentile(arr, 2.5)), 5),
            "ci95_high": round(float(np.percentile(arr, 97.5)), 5),
        }
    return out


def paired_patient_bootstrap_diff(
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    patient_ids: np.ndarray,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired patient-level bootstrap test for (Model A - Model B) AUROC and AUPRC."""
    rng = np.random.default_rng(seed)
    unique_pids = np.unique(patient_ids)
    pid_to_idx = {pid: np.where(patient_ids == pid)[0] for pid in unique_pids}

    d_auroc, d_auprc = [], []
    for _ in range(n_bootstrap):
        sampled = rng.choice(unique_pids, size=len(unique_pids), replace=True)
        idx = np.concatenate([pid_to_idx[p] for p in sampled])
        yt = y_true[idx]
        if yt.sum() == 0 or yt.sum() == len(yt):
            continue
        d_auroc.append(compute_auroc(yt, probs_a[idx]) - compute_auroc(yt, probs_b[idx]))
        d_auprc.append(compute_pr_auc(yt, probs_a[idx]) - compute_pr_auc(yt, probs_b[idx]))

    da = np.asarray(d_auroc)
    dp = np.asarray(d_auprc)
    p_auroc = 2.0 * min(float(np.mean(da <= 0.0)), float(np.mean(da >= 0.0)))
    p_auprc = 2.0 * min(float(np.mean(dp <= 0.0)), float(np.mean(dp >= 0.0)))
    return {
        "delta_auroc": {
            "observed": round(float(compute_auroc(y_true, probs_a) - compute_auroc(y_true, probs_b)), 5),
            "ci95_low": round(float(np.percentile(da, 2.5)), 5),
            "ci95_high": round(float(np.percentile(da, 97.5)), 5),
            "two_sided_p": round(min(1.0, p_auroc), 5),
        },
        "delta_auprc": {
            "observed": round(float(compute_pr_auc(y_true, probs_a) - compute_pr_auc(y_true, probs_b)), 5),
            "ci95_low": round(float(np.percentile(dp, 2.5)), 5),
            "ci95_high": round(float(np.percentile(dp, 97.5)), 5),
            "two_sided_p": round(min(1.0, p_auprc), 5),
        },
    }


def patient_grouped_oof_temperature_recalibration(
    logits: np.ndarray,
    y_true: np.ndarray,
    patient_ids: np.ndarray,
    n_folds: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Simulated site-specific recalibration using strict patient-grouped K-fold OOF.
    NEVER mixed with zero-shot numbers; isolates calibration shift vs. discrimination gap.
    """
    rng = np.random.default_rng(seed)
    unique_pids = np.unique(patient_ids)
    shuffled = rng.permutation(unique_pids)
    folds = np.array_split(shuffled, n_folds)

    oof_probs = np.zeros_like(logits, dtype=np.float64)
    temps = []
    for k in range(n_folds):
        val_pids = set(folds[k].tolist())
        val_mask = np.isin(patient_ids, list(val_pids))
        fit_mask = ~val_mask
        t_k = fit_temperature_scaling(logits[fit_mask], y_true[fit_mask])
        temps.append(t_k)
        oof_probs[val_mask] = sigmoid_np(logits[val_mask] / max(t_k, 1e-6))

    m50 = compute_binary_metrics(y_true, oof_probs, threshold=0.50)
    return {
        "note": "Patient-grouped 5-fold OOF temperature recalibration (NOT zero-shot; isolates calibration gap)",
        "mean_fitted_temperature": round(float(np.mean(temps)), 5),
        "auroc": round(float(compute_auroc(y_true, oof_probs)), 5),
        "auprc": round(float(compute_pr_auc(y_true, oof_probs)), 5),
        "ece": round(float(expected_calibration_error(y_true, oof_probs)["ece"]), 5),
        "brier": round(float(np.mean((oof_probs - y_true) ** 2)), 5),
        "at_0.50": {
            "sens": round(float(m50["sensitivity"]), 5),
            "spec": round(float(m50["specificity"]), 5),
            "f1": round(float(m50["f1"]), 5),
        },
    }


def load_model_and_predict(
    ckpt_path: Path,
    x_tensor: torch.Tensor,
    device: torch.device,
    tta_mode: str = "none",  # "none" | "hflip_2view" | "hvflip_4view"
) -> Tuple[np.ndarray, np.ndarray, float, torch.nn.Module]:
    """Run deterministic inference and return (raw_logits, calibrated_probs, temperature, model)."""
    ck = safe_torch_load(ckpt_path, map_location="cpu")
    model = build_model(
        architecture=ck["architecture"],
        pretrained=False,
        dropout=float(ck.get("dropout", 0.3)),
    ).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    T = float(ck.get("temperature", 1.0))

    raw_logits_list = []
    cal_probs_list = []
    with torch.no_grad():
        for i in range(0, len(x_tensor), 16):
            xb = x_tensor[i : i + 16].to(device)
            if tta_mode == "none":
                lg = model(xb).squeeze(-1)
                pr = torch.sigmoid(lg / max(T, 1e-6))
            elif tta_mode == "hflip_2view":
                views = [xb, torch.flip(xb, dims=[3])]
                lgs = [model(v).squeeze(-1) for v in views]
                lg = torch.stack(lgs, dim=0).mean(dim=0)
                pr = torch.stack([torch.sigmoid(l / max(T, 1e-6)) for l in lgs], dim=0).mean(dim=0)
            elif tta_mode == "hvflip_4view":
                views = [xb, torch.flip(xb, dims=[3]), torch.flip(xb, dims=[2]), torch.flip(xb, dims=[2, 3])]
                lgs = [model(v).squeeze(-1) for v in views]
                lg = torch.stack(lgs, dim=0).mean(dim=0)
                pr = torch.stack([torch.sigmoid(l / max(T, 1e-6)) for l in lgs], dim=0).mean(dim=0)
            else:
                raise ValueError(f"Unknown tta_mode: {tta_mode}")
            raw_logits_list.append(lg.cpu().numpy())
            cal_probs_list.append(pr.cpu().numpy())

    return np.concatenate(raw_logits_list), np.concatenate(cal_probs_list), T, model


def compute_subgroup_metrics(df_bin: pd.DataFrame, probs: np.ndarray) -> Dict[str, Any]:
    """Compute AUROC/AUPRC across PAPILA clinical subgroups (OD/OS, Age, Gender, Phakic)."""
    subgroups: Dict[str, Any] = {}
    splits = {
        "side_OD": df_bin["side"] == "OD",
        "side_OS": df_bin["side"] == "OS",
        "age_under_60": df_bin["age"].notna() & (df_bin["age"] < 60),
        "age_60_plus": df_bin["age"].notna() & (df_bin["age"] >= 60),
        "gender_0": df_bin["gender"] == 0,
        "gender_1": df_bin["gender"] == 1,
        "phakic_0": df_bin["phakic"] == 0,
        "pseudophakic_1": df_bin["phakic"] == 1,
    }
    y_all = df_bin["diagnosis"].values.astype(int)
    for name, mask in splits.items():
        idx = np.where(mask.values)[0]
        if len(idx) < 10 or y_all[idx].sum() == 0 or y_all[idx].sum() == len(idx):
            continue
        subgroups[name] = {
            "n": int(len(idx)),
            "positives": int(y_all[idx].sum()),
            "auroc": round(float(compute_auroc(y_all[idx], probs[idx])), 4),
            "auprc": round(float(compute_pr_auc(y_all[idx], probs[idx])), 4),
        }
    return subgroups


def generate_plots(
    y_true: np.ndarray,
    model_probs: Dict[str, np.ndarray],
    suspect_probs: Dict[str, np.ndarray],
    out_dir: Path,
) -> None:
    colors = {
        "exp002_single": "#0f766e",
        "exp003_single": "#d97706",
        "ensemble_50_50_prob": "#2563eb",
    }

    # 1. ROC & PR Curves
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    for name, probs in model_probs.items():
        if name not in colors:
            continue
        fpr, tpr, _ = compute_roc_curve(y_true, probs)
        auroc = compute_auroc(y_true, probs)
        auprc = compute_pr_auc(y_true, probs)
        axes[0].plot(fpr, tpr, lw=2, color=colors[name], label=f"{name} (AUROC={auroc:.4f})")

        order = np.argsort(-probs, kind="mergesort")
        ys = y_true[order]
        tps = np.cumsum(ys)
        prec = tps / np.arange(1, len(ys) + 1)
        rec = tps / max(1, int(y_true.sum()))
        axes[1].plot(rec, prec, lw=2, color=colors[name], label=f"{name} (AUPRC={auprc:.4f})")

    axes[0].plot([0, 1], [0, 1], "--", color="#94a3b8", lw=1)
    axes[0].set_xlabel("False Positive Rate (1 - Specificity)")
    axes[0].set_ylabel("True Positive Rate (Sensitivity)")
    axes[0].set_title("PAPILA External ROC Curves (n=420 definite)")
    axes[0].legend(loc="lower right", fontsize=8.5)
    axes[0].grid(True, alpha=0.25)

    axes[1].axhline(y_true.mean(), ls="--", color="#94a3b8", lw=1, label=f"Prevalence ({y_true.mean():.3f})")
    axes[1].set_xlabel("Recall (Sensitivity)")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("PAPILA External Precision-Recall Curves")
    axes[1].legend(loc="lower left", fontsize=8.5)
    axes[1].grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "roc_pr_curves.png", dpi=150)
    plt.close(fig)

    # 2. Calibration Reliability Diagrams
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    ax.plot([0, 1], [0, 1], "--", color="#64748b", lw=1.2, label="Perfect calibration")
    for name, probs in model_probs.items():
        if name not in colors:
            continue
        ece_res = expected_calibration_error(y_true, probs, n_bins=10)
        xs = [b["mean_confidence"] for b in ece_res["bins"]]
        ys = [b["empirical_positive_rate"] for b in ece_res["bins"]]
        ax.plot(xs, ys, marker="o", lw=2, color=colors[name], label=f"{name} (ECE={ece_res['ece']:.4f})")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Empirical Glaucoma Rate")
    ax.set_title("PAPILA External Reliability Diagram (Zero-Shot)")
    ax.legend(fontsize=8.5)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "calibration_reliability.png", dpi=150)
    plt.close(fig)

    # 3. Probability Distributions: Healthy vs Suspect vs Glaucoma
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), sharey=True)
    for ax, name in zip(axes, ["exp002_single", "exp003_single", "ensemble_50_50_prob"]):
        p_h = model_probs[name][y_true == 0]
        p_s = suspect_probs[name]
        p_g = model_probs[name][y_true == 1]
        ax.boxplot([p_h, p_s, p_g], tick_labels=["Healthy\n(n=333)", "Suspect\n(n=68)", "Glaucoma\n(n=87)"], showfliers=False)
        ax.set_title(name)
        ax.set_ylabel("Predicted Probability")
        ax.grid(True, axis="y", alpha=0.25)
    fig.suptitle("PAPILA Predicted Risk Separation (Suspects Kept Separate)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "probability_distributions.png", dpi=150)
    plt.close(fig)


def generate_gradcam_grid(
    df_bin: pd.DataFrame,
    x_bin: torch.Tensor,
    p_exp002: np.ndarray,
    p_exp003: np.ndarray,
    model_002: torch.nn.Module,
    model_003: torch.nn.Module,
    device: torch.device,
    out_dir: Path,
) -> None:
    """Save side-by-side Grad-CAM comparison on disagreement / error cases."""
    y = df_bin["diagnosis"].values.astype(int)
    # Pick 4 informative cases: top TP, top disagreement (exp002 right / exp003 wrong), FN, FP
    idx_tp = int(np.where(y == 1)[0][np.argmax(p_exp002[y == 1])])
    idx_fn = int(np.where(y == 1)[0][np.argmin(p_exp002[y == 1])])
    idx_fp_003 = int(np.where(y == 0)[0][np.argmax(p_exp003[y == 0] - p_exp002[y == 0])])
    idx_disagree_pos = int(np.where(y == 1)[0][np.argmax(p_exp002[y == 1] - p_exp003[y == 1])])
    picks = [
        ("True Positive (High Risk)", idx_tp),
        ("Glaucoma: exp002 > exp003", idx_disagree_pos),
        ("Healthy: exp003 False Pos", idx_fp_003),
        ("Glaucoma: Missed (FN)", idx_fn),
    ]

    cam_002 = GradCAM(model_002, model_002.get_gradcam_target_layer())
    cam_003 = GradCAM(model_003, model_003.get_gradcam_target_layer())
    cfg = PreprocessConfig(image_size=384, crop_fov=True, apply_clahe=False)

    fig, axes = plt.subplots(len(picks), 3, figsize=(10.5, 3.3 * len(picks)))
    for r, (label, idx) in enumerate(picks):
        row = df_bin.iloc[idx]
        rgb_proc = preprocess_fundus_rgb(np.asarray(Image.open(row["image_path"]).convert("RGB")), cfg)
        x1 = x_bin[idx : idx + 1].to(device)
        hm2 = cam_002.generate(x1)
        hm3 = cam_003.generate(x1)
        ov2 = overlay_gradcam_on_rgb(rgb_proc, hm2, alpha=0.45)
        ov3 = overlay_gradcam_on_rgb(rgb_proc, hm3, alpha=0.45)

        axes[r, 0].imshow(rgb_proc)
        axes[r, 0].set_title(f"{label}\n{row['filename']} (y={row['diagnosis']})", fontsize=9)
        axes[r, 1].imshow(ov2)
        axes[r, 1].set_title(f"exp002 Grad-CAM (p={p_exp002[idx]:.3f})", fontsize=9)
        axes[r, 2].imshow(ov3)
        axes[r, 2].set_title(f"exp003 Grad-CAM (p={p_exp003[idx]:.3f})", fontsize=9)
        for c in range(3):
            axes[r, c].axis("off")

    cam_002.remove_hooks()
    cam_003.remove_hooks()
    fig.suptitle("PAPILA Grad-CAM Attention Comparison: exp002 vs. exp003", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "gradcam_comparison.png", dpi=140)
    plt.close(fig)


def summarize_zero_shot(
    y_true: np.ndarray,
    probs: np.ndarray,
    patient_ids: np.ndarray,
    suspect_probs: np.ndarray,
    n_bootstrap: int,
) -> Dict[str, Any]:
    m50 = compute_binary_metrics(y_true, probs, threshold=0.50)
    m56 = compute_binary_metrics(y_true, probs, threshold=0.56)
    s95, thr95 = sensitivity_at_specificity(y_true, probs, target_spec=0.95)
    return {
        "point_estimates": {
            "auroc": round(float(compute_auroc(y_true, probs)), 5),
            "auprc": round(float(compute_pr_auc(y_true, probs)), 5),
            "ece": round(float(expected_calibration_error(y_true, probs)["ece"]), 5),
            "brier": round(float(np.mean((probs - y_true) ** 2)), 5),
            "oracle_sens_at_95_spec": round(float(s95), 5),
            "oracle_thr_at_95_spec_in_sample": round(float(thr95), 5),
            "at_0.50": {
                "sens": m50["sensitivity"],
                "spec": m50["specificity"],
                "f1": m50["f1"],
                "tp": m50["tp"],
                "tn": m50["tn"],
                "fp": m50["fp"],
                "fn": m50["fn"],
            },
            "at_0.56": {
                "sens": m56["sensitivity"],
                "spec": m56["specificity"],
                "f1": m56["f1"],
                "tp": m56["tp"],
                "tn": m56["tn"],
                "fp": m56["fp"],
                "fn": m56["fn"],
            },
        },
        "patient_bootstrap_95ci": patient_clustered_bootstrap(y_true, probs, patient_ids, n_bootstrap=n_bootstrap),
        "risk_ordering_means": {
            "healthy_mean": round(float(probs[y_true == 0].mean()), 4),
            "suspect_mean": round(float(suspect_probs.mean()), 4),
            "glaucoma_mean": round(float(probs[y_true == 1].mean()), 4),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="OcuLens AI — PAPILA External Generalization Audit")
    parser.add_argument("--papila-dir", type=Path, default=Path("external_unseen_papila"))
    parser.add_argument("--chaksu-test-zip", type=Path, default=Path("data/chaksu/Test.zip"))
    parser.add_argument("--exp002-ckpt", type=Path, default=Path("artifacts/checkpoints/exp002_convnext_tiny_384_v34_clean_best.pt"))
    parser.add_argument("--exp003-ckpt", type=Path, default=Path("artifacts/checkpoints/exp003_justraigs_to_chaksu_convnext_tiny_384_best.pt"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/papila_audit"))
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("[1/5] Loading PAPILA metadata & verifying dataset integrity...")
    meta_df, integrity_audit = load_papila_metadata(args.papila_dir)
    df_bin = meta_df[meta_df["diagnosis"].isin([0, 1])].reset_index(drop=True)
    df_sus = meta_df[meta_df["diagnosis"] == 2].reset_index(drop=True)
    y_true = df_bin["diagnosis"].values.astype(int)
    pids = df_bin["patient_id"].values

    print("[2/5] Computing domain-shift statistics (PAPILA vs. Chákṣu Test.zip)...")
    domain_stats = check_chaksu_overlap_and_domain_stats(meta_df, args.chaksu_test_zip, args.out_dir)

    print("[3/5] Preprocessing PAPILA images (standard & CLAHE ablation)...")
    cfg_std = PreprocessConfig(image_size=384, crop_fov=True, apply_clahe=False)
    cfg_clahe = PreprocessConfig(image_size=384, crop_fov=True, apply_clahe=True)

    def _build_tensor(paths: List[str], cfg: PreprocessConfig) -> torch.Tensor:
        arrs = [to_model_tensor_np(preprocess_fundus_rgb(np.asarray(Image.open(p).convert("RGB")), cfg)) for p in paths]
        return torch.from_numpy(np.stack(arrs)).float()

    x_bin_std = _build_tensor(df_bin["image_path"].tolist(), cfg_std)
    x_sus_std = _build_tensor(df_sus["image_path"].tolist(), cfg_std)
    x_bin_clahe = _build_tensor(df_bin["image_path"].tolist(), cfg_clahe)
    x_sus_clahe = _build_tensor(df_sus["image_path"].tolist(), cfg_clahe)

    print("[4/5] Running frozen baselines & controlled zero-shot ablations on", device, "...")
    lg002, p002, t002, m002 = load_model_and_predict(args.exp002_ckpt, x_bin_std, device, "none")
    _, p002_sus, _, _ = load_model_and_predict(args.exp002_ckpt, x_sus_std, device, "none")

    lg003, p003, t003, m003 = load_model_and_predict(args.exp003_ckpt, x_bin_std, device, "none")
    _, p003_sus, _, _ = load_model_and_predict(args.exp003_ckpt, x_sus_std, device, "none")

    # H1: Anatomically valid 2-view H-flip TTA vs 4-view H+V flip TTA
    _, p002_h2, _, _ = load_model_and_predict(args.exp002_ckpt, x_bin_std, device, "hflip_2view")
    _, p002_h2_sus, _, _ = load_model_and_predict(args.exp002_ckpt, x_sus_std, device, "hflip_2view")
    _, p003_h2, _, _ = load_model_and_predict(args.exp003_ckpt, x_bin_std, device, "hflip_2view")
    _, p003_h2_sus, _, _ = load_model_and_predict(args.exp003_ckpt, x_sus_std, device, "hflip_2view")
    _, p003_hv4, _, _ = load_model_and_predict(args.exp003_ckpt, x_bin_std, device, "hvflip_4view")
    _, p003_hv4_sus, _, _ = load_model_and_predict(args.exp003_ckpt, x_sus_std, device, "hvflip_4view")

    # H2: Fixed a-priori 50/50 ensemble (zero tuning on PAPILA)
    p_ens_prob = 0.5 * (p002 + p003)
    p_ens_prob_sus = 0.5 * (p002_sus + p003_sus)
    p_ens_logit = sigmoid_np(0.5 * (lg002 / max(t002, 1e-6) + lg003 / max(t003, 1e-6)))
    p_ens_logit_sus = sigmoid_np(
        0.5 * (
            np.log(np.clip(p002_sus, 1e-6, 1 - 1e-6) / (1 - np.clip(p002_sus, 1e-6, 1 - 1e-6)))
            + np.log(np.clip(p003_sus, 1e-6, 1 - 1e-6) / (1 - np.clip(p003_sus, 1e-6, 1 - 1e-6)))
        )
    )

    # H3: Inference-time LAB-CLAHE ablation
    _, p002_clahe, _, _ = load_model_and_predict(args.exp002_ckpt, x_bin_clahe, device, "none")
    _, p002_clahe_sus, _, _ = load_model_and_predict(args.exp002_ckpt, x_sus_clahe, device, "none")
    _, p003_clahe, _, _ = load_model_and_predict(args.exp003_ckpt, x_bin_clahe, device, "none")
    _, p003_clahe_sus, _, _ = load_model_and_predict(args.exp003_ckpt, x_sus_clahe, device, "none")

    print("[5/5] Computing patient-clustered CIs, paired tests, subgroups, plots, and Grad-CAMs...")
    all_probs = {
        "exp002_single": p002,
        "exp002_hflip_2view": p002_h2,
        "exp002_clahe": p002_clahe,
        "exp003_single": p003,
        "exp003_hflip_2view": p003_h2,
        "exp003_hvflip_4view": p003_hv4,
        "exp003_clahe": p003_clahe,
        "ensemble_50_50_prob": p_ens_prob,
        "ensemble_50_50_logit": p_ens_logit,
    }
    all_sus = {
        "exp002_single": p002_sus,
        "exp002_hflip_2view": p002_h2_sus,
        "exp002_clahe": p002_clahe_sus,
        "exp003_single": p003_sus,
        "exp003_hflip_2view": p003_h2_sus,
        "exp003_hvflip_4view": p003_hv4_sus,
        "exp003_clahe": p003_clahe_sus,
        "ensemble_50_50_prob": p_ens_prob_sus,
        "ensemble_50_50_logit": p_ens_logit_sus,
    }

    report: Dict[str, Any] = {
        "phase1_integrity_audit": integrity_audit,
        "phase2_domain_shift": domain_stats,
        "phase3_and_4_zero_shot_experiments": {
            name: summarize_zero_shot(y_true, all_probs[name], pids, all_sus[name], n_bootstrap=args.n_bootstrap)
            for name in all_probs
        },
        "paired_significance_tests": {
            "exp002_minus_exp003": paired_patient_bootstrap_diff(y_true, p002, p003, pids, n_bootstrap=args.n_bootstrap),
            "ensemble_prob_minus_exp002": paired_patient_bootstrap_diff(y_true, p_ens_prob, p002, pids, n_bootstrap=args.n_bootstrap),
            "ensemble_logit_minus_exp002": paired_patient_bootstrap_diff(y_true, p_ens_logit, p002, pids, n_bootstrap=args.n_bootstrap),
            "exp002_hflip2_minus_single": paired_patient_bootstrap_diff(y_true, p002_h2, p002, pids, n_bootstrap=args.n_bootstrap),
        },
        "subgroups": {
            "exp002_single": compute_subgroup_metrics(df_bin, p002),
            "exp003_single": compute_subgroup_metrics(df_bin, p003),
            "ensemble_50_50_prob": compute_subgroup_metrics(df_bin, p_ens_prob),
        },
        "phase4_h4_oof_site_recalibration": {
            "exp002_oof_temp": patient_grouped_oof_temperature_recalibration(lg002, y_true, pids),
            "exp003_oof_temp": patient_grouped_oof_temperature_recalibration(lg003, y_true, pids),
        },
    }

    generate_plots(y_true, all_probs, all_sus, args.out_dir)
    generate_gradcam_grid(df_bin, x_bin_std, p002, p003, m002, m003, device, args.out_dir)

    out_json = args.out_dir / "papila_audit_results.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved full JSON report and figures to {args.out_dir}/")
    print(json.dumps({
        k: {
            "auroc": v["point_estimates"]["auroc"],
            "auroc_ci95": [v["patient_bootstrap_95ci"]["auroc"]["ci95_low"], v["patient_bootstrap_95ci"]["auroc"]["ci95_high"]],
            "auprc": v["point_estimates"]["auprc"],
            "ece": v["point_estimates"]["ece"],
            "brier": v["point_estimates"]["brier"],
            "sens@0.50": v["point_estimates"]["at_0.50"]["sens"],
            "spec@0.50": v["point_estimates"]["at_0.50"]["spec"],
        }
        for k, v in report["phase3_and_4_zero_shot_experiments"].items()
    }, indent=2))
    print("\nPaired significance (exp002 - exp003):", json.dumps(report["paired_significance_tests"]["exp002_minus_exp003"], indent=2))
    print("Paired significance (ensemble_prob - exp002):", json.dumps(report["paired_significance_tests"]["ensemble_prob_minus_exp002"], indent=2))


if __name__ == "__main__":
    main()
