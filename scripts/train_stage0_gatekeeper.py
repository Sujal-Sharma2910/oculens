#!/usr/bin/env python3
"""
OcuLens AI — Day 1 (Step 1A): Stage-0 Fundus Domain & Image-Quality Gatekeeper.

Trains a fast ConvNeXt-Atto / MobileNetV3-Small gatekeeper (224x224) to run BEFORE
glaucoma screening and OD/OC segmentation, rejecting:
  - Non-fundus images (natural photos, screenshots, anterior-segment / external eye photos)
  - Severely ungradable fundus captures (extreme defocus blur, blackout, whiteout glare,
    heavy occlusion / missing retinal field of view)

Outputs:
  artifacts/checkpoints/stage0_fundus_gatekeeper_best.pt
  artifacts/papila_audit/stage0_gatekeeper_results.json

Safeguards:
  - Trains ONLY on JustRAIGS train split + Chákṣu Train.zip + CIFAR-10 train (non-fundus)
    + synthetic severe-ungradable fundus corruptions.
  - Evaluates zero-shot pass rate on untouched Chákṣu Test.zip (n=336), unseen Spanish
    PAPILA (n=488), and CIFAR-10 test (n=1,000 non-fundus).
"""

from __future__ import annotations

import argparse
import io
import json
import random
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.prepare_chaksu_classification_manifest import _extract_partition_rows
from src.data.dataset import FundusScreeningDataset, load_manifest_df
from src.data.preprocessing import PreprocessConfig, preprocess_fundus_rgb, to_model_tensor_np
from src.evaluation.calibration import sigmoid_np
from src.evaluation.metrics import compute_auroc, compute_binary_metrics


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_ungradable_fundus(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Create clearly ungradable fundus failures (severe blur, blackout, glare, heavy crop)."""
    mode = int(rng.integers(0, 4))
    out = rgb.copy().astype(np.float32)
    if mode == 0:
        # Extreme optical defocus blur
        k = int(rng.choice([21, 31, 41]))
        out = cv2.GaussianBlur(out, (k, k), sigmaX=float(rng.uniform(8.0, 18.0)))
    elif mode == 1:
        # Severe underexposure / blackout
        out = out * float(rng.uniform(0.03, 0.14))
    elif mode == 2:
        # Severe whiteout / lens glare washout
        out = np.clip(out * float(rng.uniform(2.2, 3.5)) + float(rng.uniform(80, 140)), 0, 255)
    else:
        # Severe occlusion / partial blank capture
        h, w = out.shape[:2]
        out[: int(h * rng.uniform(0.55, 0.8)), :] = 0
    return np.clip(out, 0, 255).astype(np.uint8)


class GatekeeperDataset(Dataset):
    """Balanced dataset of valid gradable fundus (1) vs non-fundus/ungradable (0)."""

    def __init__(
        self,
        fundus_rgbs: List[np.ndarray],
        non_fundus_rgbs: List[np.ndarray],
        image_size: int = 224,
        train: bool = True,
        seed: int = 42,
    ) -> None:
        self.fundus_rgbs = fundus_rgbs
        self.non_fundus_rgbs = non_fundus_rgbs
        self.image_size = image_size
        self.train = train
        self.seed = seed
        self.epoch = 0
        # 50% valid fundus, 35% non-fundus natural images, 15% severely ungradable fundus
        self.n_pos = len(fundus_rgbs)
        self.n_non_fundus = min(len(non_fundus_rgbs), int(round(self.n_pos * 0.70)))
        self.n_ungradable = int(round(self.n_pos * 0.30))
        self.total = self.n_pos + self.n_non_fundus + self.n_ungradable

    def set_epoch(self, ep: int) -> None:
        self.epoch = int(ep)

    def __len__(self) -> int:
        return self.total

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(self.seed + self.epoch * 100003 + idx * 31)
        if idx < self.n_pos:
            rgb = self.fundus_rgbs[idx].copy()
            label = 1.0
        elif idx < self.n_pos + self.n_non_fundus:
            j = (idx - self.n_pos + (self.epoch * 997 if self.train else 0)) % len(self.non_fundus_rgbs)
            rgb = self.non_fundus_rgbs[j].copy()
            label = 0.0
        else:
            j = (idx - self.n_pos - self.n_non_fundus) % len(self.fundus_rgbs)
            rgb = make_ungradable_fundus(self.fundus_rgbs[j], rng)
            label = 0.0

        if self.train:
            if rng.random() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1, :])
            if rng.random() < 0.5:
                f = rgb.astype(np.float32) / 255.0
                f = np.clip(f * float(rng.uniform(0.85, 1.15)), 0.0, 1.0)
                rgb = (f * 255.0).astype(np.uint8)

        resized = cv2.resize(rgb, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(to_model_tensor_np(resized, normalize_imagenet=True)).float()
        return tensor, torch.tensor(label, dtype=torch.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="OcuLens AI — Stage-0 Fundus Gatekeeper Trainer")
    parser.add_argument("--justraigs-manifest", type=Path, default=Path("data/splits/justraigs_splits_v3.4_seed42.csv"))
    parser.add_argument("--chaksu-dir", type=Path, default=Path("data/chaksu"))
    parser.add_argument("--papila-dir", type=Path, default=Path("external_unseen_papila"))
    parser.add_argument("--out-ckpt", type=Path, default=Path("artifacts/checkpoints/stage0_fundus_gatekeeper_best.pt"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    pp_224 = PreprocessConfig(image_size=224, crop_fov=True, apply_clahe=False)

    print("[1/5] Loading fundus training samples (JustRAIGS train + Chákṣu Train.zip)...")
    jr_df = load_manifest_df(args.justraigs_manifest)
    split_col = "split" if "split" in jr_df.columns else "partition"
    label_col = "label" if "label" in jr_df.columns else "final_label"
    image_col = "image_path" if "image_path" in jr_df.columns else "eye_id"

    jr_tr = jr_df[jr_df[split_col] == "train"].sample(n=2000, random_state=args.seed).reset_index(drop=True)
    jr_val = jr_df[jr_df[split_col] == "val"].sample(n=400, random_state=args.seed).reset_index(drop=True)

    def _extract_jr_rgbs(df_sub: pd.DataFrame) -> List[np.ndarray]:
        ds = FundusScreeningDataset(df_sub, image_col=image_col, label_col=label_col, preprocess_cfg=pp_224)
        out = []
        for i in range(len(ds)):
            # Undo ImageNet norm or read directly via preprocess
            x = ds[i]["image"].numpy().transpose(1, 2, 0)
            x = np.clip((x * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])) * 255.0, 0, 255).astype(np.uint8)
            out.append(x)
        return out

    jr_tr_rgbs = _extract_jr_rgbs(jr_tr)
    jr_val_rgbs = _extract_jr_rgbs(jr_val)

    ch_tr_rows = _extract_partition_rows(args.chaksu_dir / "Train.zip", args.chaksu_dir, "train")
    with zipfile.ZipFile(args.chaksu_dir / "Train.zip", "r") as zf:
        ch_tr_rgbs = [
            preprocess_fundus_rgb(np.asarray(Image.open(io.BytesIO(zf.read(r["image_member"]))).convert("RGB")), pp_224)
            for r in ch_tr_rows[:800]
        ]

    print("[2/5] Downloading/loading CIFAR-10 natural non-fundus negatives...")
    cifar_dir = Path("data/cache_cifar10")
    cifar_tr = datasets.CIFAR10(root=str(cifar_dir), train=True, download=True)
    cifar_te = datasets.CIFAR10(root=str(cifar_dir), train=False, download=True)
    rng = np.random.default_rng(args.seed)
    tr_idx = rng.choice(len(cifar_tr.data), size=3000, replace=False)
    va_idx = rng.choice(len(cifar_te.data), size=600, replace=False)
    non_fundus_tr = [cifar_tr.data[i] for i in tr_idx]
    non_fundus_val = [cifar_te.data[i] for i in va_idx]

    train_ds = GatekeeperDataset(jr_tr_rgbs + ch_tr_rgbs, non_fundus_tr, image_size=224, train=True, seed=args.seed)
    val_ds = GatekeeperDataset(jr_val_rgbs, non_fundus_val, image_size=224, train=False, seed=args.seed + 1)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0, pin_memory=use_amp)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

    print("[3/5] Training MobileNetV3-Large Stage-0 Gatekeeper on", device, "...")
    model = timm.create_model("mobilenetv3_large_100", pretrained=True, num_classes=1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler(device="cuda", enabled=use_amp)

    best_auc = -1.0
    best_state = None
    for ep in range(1, args.epochs + 1):
        train_ds.set_epoch(ep)
        model.train()
        tot_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                lg = model(xb).squeeze(-1)
                loss = criterion(lg, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            tot_loss += float(loss.item())

        model.eval()
        v_lgs, v_ys = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                v_lgs.append(model(xb.to(device)).squeeze(-1).cpu().numpy())
                v_ys.append(yb.numpy())
        v_probs = sigmoid_np(np.concatenate(v_lgs))
        v_y = np.concatenate(v_ys).astype(int)
        v_auc = compute_auroc(v_y, v_probs)
        print(f"Epoch {ep:02d}/{args.epochs:02d} | loss={tot_loss / len(train_loader):.4f} | val_auroc={v_auc:.5f}")
        if v_auc > best_auc:
            best_auc = v_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "architecture": "mobilenetv3_large_100",
            "image_size": 224,
            "threshold": 0.50,
            "val_auroc": round(best_auc, 5),
            "state_dict": best_state,
        },
        args.out_ckpt,
    )

    print("[4/5] Zero-shot audit on untouched Chákṣu Test.zip (n=336), PAPILA (n=488), and non-fundus...")
    def _score_rgbs(rgbs: List[np.ndarray]) -> np.ndarray:
        arrs = [to_model_tensor_np(cv2.resize(r, (224, 224), interpolation=cv2.INTER_AREA), True) for r in rgbs]
        xt = torch.from_numpy(np.stack(arrs)).float()
        out = []
        with torch.no_grad():
            for i in range(0, len(xt), 32):
                out.append(torch.sigmoid(model(xt[i : i + 32].to(device)).squeeze(-1)).cpu().numpy())
        return np.concatenate(out)

    ch_te_rows = _extract_partition_rows(args.chaksu_dir / "Test.zip", args.chaksu_dir, "test")
    with zipfile.ZipFile(args.chaksu_dir / "Test.zip", "r") as zf:
        ch_te_rgbs = [
            preprocess_fundus_rgb(np.asarray(Image.open(io.BytesIO(zf.read(r["image_member"]))).convert("RGB")), pp_224)
            for r in ch_te_rows
        ]
    p_chaksu = _score_rgbs(ch_te_rgbs)

    pap_imgs = sorted([p for p in args.papila_dir.rglob("*.jpg") if "fundusimages" in str(p).lower()])
    pap_rgbs = [preprocess_fundus_rgb(np.asarray(Image.open(p).convert("RGB")), pp_224) for p in pap_imgs]
    p_papila = _score_rgbs(pap_rgbs)
    p_non_fundus = _score_rgbs([cifar_te.data[i] for i in range(1000)])

    summary = {
        "checkpoint": str(args.out_ckpt),
        "duration_min": round((time.perf_counter() - t0) / 60.0, 2),
        "val_auroc": round(best_auc, 5),
        "chaksu_test_pass_rate": round(float((p_chaksu >= 0.5).mean()), 5),
        "papila_unseen_pass_rate": round(float((p_papila >= 0.5).mean()), 5),
        "non_fundus_rejection_rate": round(float((p_non_fundus < 0.5).mean()), 5),
    }
    Path("artifacts/papila_audit/stage0_gatekeeper_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[5/5] Done!\n" + json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
