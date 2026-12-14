#!/usr/bin/env python3
"""
OcuLens AI — Controlled Experiment: Deep + Structural OD/OC Morphology Fusion
& Stage-1 OD Localization Readiness Audit on Unseen PAPILA.

Safeguards:
  - All checkpoints (exp002, exp003, od_oc_unet) are frozen and read-only.
  - Meta-classifier weights are fit STRICTLY on Chákṣu's internal calibration split (Train.zip, seed=42).
  - Official Chákṣu Test.zip (n=336) and Spanish PAPILA (n=420 definite + 68 suspects) are strictly untouched evaluation sets.
  - Pure NumPy/SciPy L2-regularized logistic regression (zero sklearn dependency).
"""

from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.optimize import minimize

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.prepare_chaksu_classification_manifest import _extract_partition_rows
from src.data.preprocessing import PreprocessConfig, preprocess_fundus_rgb, to_model_tensor_np
from src.evaluation.calibration import expected_calibration_error, sigmoid_np
from src.evaluation.metrics import compute_auroc, compute_binary_metrics, compute_pr_auc
from src.models.backbones import build_model
from src.segmentation.morphology import compute_optic_disc_morphology
from src.segmentation.od_oc_unet import ODOCSegmentationUNet
from src.training.recovery import safe_torch_load


def load_chaksu_cal_and_test(chaksu_dir: Path, seed: int = 42) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Reproduce the exact Chákṣu calibration (n=151) and official_test (n=336) splits."""
    train_zip = chaksu_dir / "Train.zip"
    test_zip = chaksu_dir / "Test.zip"
    train_rows = _extract_partition_rows(train_zip, chaksu_dir, "train")
    test_rows = _extract_partition_rows(test_zip, chaksu_dir, "test")

    rng = np.random.default_rng(seed)
    df_tr = pd.DataFrame(train_rows)
    splits = np.array(["train"] * len(df_tr), dtype=object)
    for lbl in (0, 1):
        idxs = np.where(df_tr["label"].values == lbl)[0]
        perm = rng.permutation(idxs)
        n_val = max(1, int(round(len(perm) * 0.15)))
        n_cal = max(1, int(round(len(perm) * 0.15)))
        splits[perm[:n_val]] = "val"
        splits[perm[n_val : n_val + n_cal]] = "calibration"
    df_tr["split"] = splits
    cal_rows = df_tr[df_tr["split"] == "calibration"].to_dict(orient="records")
    return cal_rows, test_rows


def load_papila_definite(papila_root: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    candidates = sorted(papila_root.glob("PapilaDB-PAPILA-*"))
    base = candidates[0] if candidates else papila_root
    fundus_dir = base / "FundusImages"
    clin_dir = base / "ClinicalData"

    definite, suspect = [], []
    for side, fname in [("OD", "patient_data_od.xlsx"), ("OS", "patient_data_os.xlsx")]:
        df = pd.read_excel(clin_dir / fname, header=None).iloc[3:]
        for _, row in df.iterrows():
            if pd.isna(row[0]) or pd.isna(row[3]):
                continue
            pid = str(row[0]).strip().lstrip("#").zfill(3)
            diag = int(row[3])
            p = fundus_dir / f"RET{pid}{side}.jpg"
            if not p.exists():
                continue
            rec = {"patient_id": f"PAPILA_{pid}", "image_path": str(p), "label": diag}
            if diag in (0, 1):
                definite.append(rec)
            elif diag == 2:
                suspect.append(rec)
    return definite, suspect


def extract_features_for_images(
    rgb_list: List[np.ndarray],
    m002: torch.nn.Module,
    t002: float,
    m003: torch.nn.Module,
    t003: float,
    seg_model: torch.nn.Module,
    seg_size: int,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """Compute calibrated logits from exp002 & exp003 plus OD/OC U-Net morphology."""
    cfg_cls = PreprocessConfig(image_size=384, crop_fov=True, apply_clahe=False)
    cfg_seg = PreprocessConfig(image_size=seg_size, crop_fov=False, apply_clahe=False)

    x_cls = torch.from_numpy(
        np.stack([to_model_tensor_np(preprocess_fundus_rgb(rgb, cfg_cls)) for rgb in rgb_list])
    ).float()
    x_seg = torch.from_numpy(
        np.stack([to_model_tensor_np(preprocess_fundus_rgb(rgb, cfg_seg)) for rgb in rgb_list])
    ).float()

    z2_list, z3_list, vcdr_list, acdr_list, od_ok_list = [], [], [], [], []
    with torch.no_grad():
        for i in range(0, len(x_cls), 16):
            xb = x_cls[i : i + 16].to(device)
            z2_list.append((m002(xb).squeeze(-1) / max(t002, 1e-6)).cpu().numpy())
            z3_list.append((m003(xb).squeeze(-1) / max(t003, 1e-6)).cpu().numpy())

        for i in range(0, len(x_seg), 16):
            xs = x_seg[i : i + 16].to(device)
            probs = torch.sigmoid(seg_model(xs)).cpu().numpy()
            for j in range(probs.shape[0]):
                od_mask = (probs[j, 0] >= 0.5).astype(np.uint8)
                oc_mask = (probs[j, 1] >= 0.5).astype(np.uint8)
                morph = compute_optic_disc_morphology(od_mask, oc_mask)
                vcdr = morph.get("vcdr")
                acdr = morph.get("acdr")
                od_ok = vcdr is not None and acdr is not None
                od_ok_list.append(1.0 if od_ok else 0.0)
                vcdr_list.append(float(vcdr) if vcdr is not None else 0.5)
                acdr_list.append(float(acdr) if acdr is not None else 0.25)

    return {
        "z002": np.concatenate(z2_list).astype(np.float64),
        "z003": np.concatenate(z3_list).astype(np.float64),
        "vcdr": np.asarray(vcdr_list, dtype=np.float64),
        "acdr": np.asarray(acdr_list, dtype=np.float64),
        "od_detected": np.asarray(od_ok_list, dtype=np.float64),
    }


def fit_l2_logistic(X: np.ndarray, y: np.ndarray, l2_reg: float = 1.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit standardized L2-regularized logistic regression strictly on calibration features."""
    mean = X.mean(axis=0)
    std = np.where(X.std(axis=0) > 1e-6, X.std(axis=0), 1.0)
    Xs = (X - mean) / std
    n, d = Xs.shape

    def loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        w, b = params[:d], params[d]
        logits = Xs @ w + b
        probs = sigmoid_np(logits)
        eps = 1e-7
        nll = -np.mean(y * np.log(np.clip(probs, eps, 1 - eps)) + (1 - y) * np.log(np.clip(1 - probs, eps, 1 - eps)))
        reg = 0.5 * (l2_reg / n) * float(np.sum(w ** 2))
        diff = (probs - y) / n
        grad_w = Xs.T @ diff + (l2_reg / n) * w
        grad_b = float(np.sum(diff))
        return float(nll + reg), np.concatenate([grad_w, [grad_b]])

    res = minimize(loss_and_grad, np.zeros(d + 1), jac=True, method="BFGS")
    return res.x, mean, std


def predict_l2_logistic(X: np.ndarray, params: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    d = X.shape[1]
    Xs = (X - mean) / std
    return sigmoid_np(Xs @ params[:d] + params[d])


def eval_summary(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    m50 = compute_binary_metrics(y_true, probs, threshold=0.50)
    return {
        "auroc": round(float(compute_auroc(y_true, probs)), 5),
        "auprc": round(float(compute_pr_auc(y_true, probs)), 5),
        "ece": round(float(expected_calibration_error(y_true, probs)["ece"]), 5),
        "brier": round(float(np.mean((probs - y_true) ** 2)), 5),
        "sens@0.50": m50["sensitivity"],
        "spec@0.50": m50["specificity"],
        "f1@0.50": m50["f1"],
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    chaksu_dir = Path("data/chaksu")
    papila_dir = Path("external_unseen_papila")

    print("[1/4] Loading frozen exp002, exp003, and od_oc_unet checkpoints on", device, "...")
    ck2 = safe_torch_load(Path("artifacts/checkpoints/exp002_convnext_tiny_384_v34_clean_best.pt"), map_location="cpu")
    m002 = build_model(ck2["architecture"], pretrained=False, dropout=float(ck2.get("dropout", 0.3))).to(device)
    m002.load_state_dict(ck2["state_dict"]); m002.eval()
    t002 = float(ck2.get("temperature", 1.0))

    ck3 = safe_torch_load(Path("artifacts/checkpoints/exp003_justraigs_to_chaksu_convnext_tiny_384_best.pt"), map_location="cpu")
    m003 = build_model(ck3["architecture"], pretrained=False, dropout=float(ck3.get("dropout", 0.3))).to(device)
    m003.load_state_dict(ck3["state_dict"]); m003.eval()
    t003 = float(ck3.get("temperature", 1.0))

    cks = safe_torch_load(Path("artifacts/checkpoints/od_oc_unet_chaksu_best.pt"), map_location="cpu")
    seg_size = int(cks.get("image_size", 256))
    seg_model = ODOCSegmentationUNet().to(device)
    seg_model.load_state_dict(cks["state_dict"]); seg_model.eval()

    print("[2/4] Extracting features on Chákṣu calibration (n=151) & official Test.zip (n=336)...")
    cal_rows, test_rows = load_chaksu_cal_and_test(chaksu_dir)

    def _read_zip_rgbs(zip_path: Path, rows: List[Dict[str, Any]]) -> List[np.ndarray]:
        with zipfile.ZipFile(zip_path, "r") as zf:
            return [np.asarray(Image.open(io.BytesIO(zf.read(r["image_member"]))).convert("RGB")) for r in rows]

    f_cal = extract_features_for_images(_read_zip_rgbs(chaksu_dir / "Train.zip", cal_rows), m002, t002, m003, t003, seg_model, seg_size, device)
    y_cal = np.array([int(r["label"]) for r in cal_rows], dtype=int)

    f_ctest = extract_features_for_images(_read_zip_rgbs(chaksu_dir / "Test.zip", test_rows), m002, t002, m003, t003, seg_model, seg_size, device)
    y_ctest = np.array([int(r["label"]) for r in test_rows], dtype=int)

    print("[3/4] Extracting features on unseen Spanish PAPILA (n=420 definite + 68 suspects)...")
    pap_def, pap_sus = load_papila_definite(papila_dir)
    f_pap = extract_features_for_images([np.asarray(Image.open(r["image_path"]).convert("RGB")) for r in pap_def], m002, t002, m003, t003, seg_model, seg_size, device)
    y_pap = np.array([int(r["label"]) for r in pap_def], dtype=int)

    print("[4/4] Fitting L2 fusion meta-classifier strictly on Chákṣu calibration split...")
    def _feat_mat(f: Dict[str, np.ndarray]) -> np.ndarray:
        return np.column_stack([f["z002"], f["z003"], f["vcdr"], f["acdr"]])

    params, mean, std = fit_l2_logistic(_feat_mat(f_cal), y_cal, l2_reg=2.0)

    def _eval_cohort(name: str, f: Dict[str, np.ndarray], y: np.ndarray) -> Dict[str, Any]:
        p002 = sigmoid_np(f["z002"])
        p003 = sigmoid_np(f["z003"])
        p_ens = sigmoid_np(0.5 * (f["z002"] + f["z003"]))
        p_fus = predict_l2_logistic(_feat_mat(f), params, mean, std)
        return {
            "n_samples": int(len(y)),
            "n_positives": int(y.sum()),
            "stage1_od_detection_rate": round(float(f["od_detected"].mean()), 4),
            "standalone_vcdr_auroc": round(float(compute_auroc(y, f["vcdr"])), 5),
            "standalone_area_cdr_auroc": round(float(compute_auroc(y, f["acdr"])), 5),
            "exp002_single": eval_summary(y, p002),
            "exp003_single": eval_summary(y, p003),
            "ensemble_50_50_logit": eval_summary(y, p_ens),
            "fusion_deep_plus_morphology": eval_summary(y, p_fus),
        }

    out = {
        "fusion_meta_weights_standardized": {
            "w_z002": round(float(params[0]), 4),
            "w_z003": round(float(params[1]), 4),
            "w_vcdr": round(float(params[2]), 4),
            "w_acdr": round(float(params[3]), 4),
            "bias": round(float(params[4]), 4),
        },
        "chaksu_official_test": _eval_cohort("chaksu_test", f_ctest, y_ctest),
        "papila_unseen_external": _eval_cohort("papila", f_pap, y_pap),
    }

    out_path = Path("artifacts/papila_audit/morphology_fusion_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
