import json, pathlib
import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.data.preprocessing import PreprocessConfig, preprocess_fundus_rgb, to_model_tensor_np
from src.evaluation.calibration import expected_calibration_error, sigmoid_np
from src.evaluation.metrics import compute_auroc, compute_pr_auc, compute_binary_metrics, sensitivity_at_specificity
from src.models.backbones import build_model
from src.training.recovery import safe_torch_load

papila_dirs = list(pathlib.Path("external_unseen_papila").glob("PapilaDB-PAPILA-*"))
assert papila_dirs, "PapilaDB folder not found under external_unseen_papila"
base = papila_dirs[0]
fundus_dir = base / "FundusImages"

binary_rows, suspect_paths = [], []
for side, xlsx in [("OD", base / "ClinicalData" / "patient_data_od.xlsx"), ("OS", base / "ClinicalData" / "patient_data_os.xlsx")]:
    df = pd.read_excel(xlsx, header=None).iloc[3:]
    for _, row in df.iterrows():
        if pd.isna(row[0]) or pd.isna(row[3]):
            continue
        pid = str(row[0]).strip().lstrip("#").zfill(3)
        diag = int(row[3])
        img_path = fundus_dir / f"RET{pid}{side}.jpg"
        if not img_path.exists():
            continue
        if diag in (0, 1):
            binary_rows.append((img_path, diag))
        elif diag == 2:
            suspect_paths.append(img_path)

cfg = PreprocessConfig(image_size=384, crop_fov=True, apply_clahe=False)
def load_tensors(paths):
    arrs = [to_model_tensor_np(preprocess_fundus_rgb(np.asarray(Image.open(p).convert("RGB")), cfg)) for p in paths]
    return torch.from_numpy(np.stack(arrs)).float()

x_bin = load_tensors([p for p, _ in binary_rows])
y_true = np.array([lbl for _, lbl in binary_rows], dtype=int)
x_sus = load_tensors(suspect_paths) if suspect_paths else None

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def predict_probs(model, x, T, tta=False):
    logits_list = []
    with torch.no_grad():
        for i in range(0, len(x), 16):
            xb = x[i:i+16].to(device)
            if not tta:
                logits_list.append(model(xb).squeeze(-1).cpu().numpy())
            else:
                views = [xb, torch.flip(xb, dims=[3]), torch.flip(xb, dims=[2]), torch.flip(xb, dims=[2, 3])]
                probs_v = [torch.sigmoid(model(v).squeeze(-1) / max(T, 1e-6)) for v in views]
                p_mean = torch.stack(probs_v, dim=0).mean(dim=0).clamp(1e-6, 1 - 1e-6)
                logits_list.append((torch.log(p_mean / (1 - p_mean)) * max(T, 1e-6)).cpu().numpy())
    return sigmoid_np(np.concatenate(logits_list) / max(T, 1e-6))

def summarize(probs):
    m50 = compute_binary_metrics(y_true, probs, threshold=0.50)
    m56 = compute_binary_metrics(y_true, probs, threshold=0.56)
    s95, thr95 = sensitivity_at_specificity(y_true, probs, target_spec=0.95)
    return {
        "auroc": round(float(compute_auroc(y_true, probs)), 5),
        "auprc": round(float(compute_pr_auc(y_true, probs)), 5),
        "sens_at_95_spec": round(float(s95), 5),
        "thr_at_95_spec": round(float(thr95), 5),
        "at_0.50": {"sens": round(float(m50["sensitivity"]), 5), "spec": round(float(m50["specificity"]), 5), "f1": round(float(m50["f1"]), 5)},
        "at_0.56": {"sens": round(float(m56["sensitivity"]), 5), "spec": round(float(m56["specificity"]), 5), "f1": round(float(m56["f1"]), 5)},
        "ece": round(float(expected_calibration_error(y_true, probs)["ece"]), 5),
        "brier": round(float(np.mean((probs - y_true) ** 2)), 5),
    }

results = {
    "dataset": "PAPILA (unseen external, Spanish cohort)",
    "n_definite": len(y_true),
    "n_healthy": int((y_true == 0).sum()),
    "n_glaucoma": int((y_true == 1).sum()),
    "n_suspect_separate": len(suspect_paths),
}

for name, ckpt_path, run_tta in [
    ("exp002_justraigs_only", pathlib.Path("artifacts/checkpoints/exp002_convnext_tiny_384_v34_clean_best.pt"), False),
    ("exp003_justraigs_to_chaksu", pathlib.Path("artifacts/checkpoints/exp003_justraigs_to_chaksu_convnext_tiny_384_best.pt"), True),
]:
    ck = safe_torch_load(ckpt_path, map_location="cpu")
    model = build_model(architecture=ck["architecture"], pretrained=False, dropout=float(ck.get("dropout", 0.3))).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    T = float(ck.get("temperature", 1.0))

    p_single = predict_probs(model, x_bin, T, tta=False)
    entry = {"single_pass": summarize(p_single)}
    if x_sus is not None:
        p_sus = predict_probs(model, x_sus, T, tta=False)
        entry["mean_prob_healthy"] = round(float(p_single[y_true == 0].mean()), 4)
        entry["mean_prob_suspect"] = round(float(p_sus.mean()), 4)
        entry["mean_prob_glaucoma"] = round(float(p_single[y_true == 1].mean()), 4)
    if run_tta:
        entry["tta_4view"] = summarize(predict_probs(model, x_bin, T, tta=True))
    results[name] = entry

print(json.dumps(results, indent=2))

