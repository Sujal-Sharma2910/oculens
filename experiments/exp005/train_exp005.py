#!/usr/bin/env python3
"""
OcuLens AI — EXP005 Unified Multi-Center Training Pipeline (RTX 4050 6 GB VRAM).

Supports Experiments A, B, and C from YAML configs:
  - Experiment A: Controlled exp004 upgrade (source-aware balanced sampling, EMA, cosine warmup, label smoothing).
  - Experiment B: Anatomically safe photometric domain generalization (no vflip, FOV-preserved).
  - Experiment C: Foundation / Vision Transformer backbones (DINOv2 / EVA-02 / RETFound CFP) with
                  frozen linear probe, partial last-N-block fine-tuning, or full fine-tuning + grad checkpointing.

Strict Safeguards:
  - Never touches or overwrites existing checkpoints (exp001..exp004, od_oc_unet).
  - Never includes Chákṣu official Test.zip or PAPILA in training, checkpoint selection, or calibration.
  - Supports --pilot mode (fast 1-epoch sanity check measuring REAL peak CUDA VRAM and latency).
  - Supports --resume from per-experiment rolling checkpoint.
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import math
import random
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from experiments.exp005.dg_augmentations import PhotometricDGPolicy, apply_photometric_dg_augmentation
from scripts.prepare_chaksu_classification_manifest import _extract_partition_rows
from src.data.augmentations import AugmentationPolicy, apply_fundus_augmentation
from src.data.dataset import FundusScreeningDataset, load_manifest_df
from src.data.preprocessing import PreprocessConfig, preprocess_fundus_rgb, to_model_tensor_np
from src.evaluation.calibration import expected_calibration_error, fit_temperature_scaling, sigmoid_np
from src.evaluation.metrics import compute_auroc, compute_binary_metrics, compute_pr_auc
from src.models.backbones import SUPPORTED_ARCHITECTURES, build_model
from src.training.recovery import safe_torch_load


EXP004_STANDARD_AUG = AugmentationPolicy(
    name="exp004_standard_dg",
    hflip_prob=0.5,
    max_rotation_deg=15.0,
    max_translate_frac=0.05,
    scale_range=(0.90, 1.10),
    brightness_range=(0.75, 1.25),
    contrast_range=(0.75, 1.25),
    gamma_range=(0.78, 1.25),
    color_shift_std=0.10,
    blur_prob=0.25,
    jpeg_prob=0.30,
    jpeg_quality_range=(50, 95),
)


class FoundationGlaucomaNet(nn.Module):
    """Unified wrapper for timm ViT/DINOv2/EVA-02 and RETFound CFP weights."""

    def __init__(
        self,
        architecture: str,
        image_size: int = 392,
        dropout: float = 0.3,
        retfound_weights_path: str = "",
        grad_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        import timm

        self.architecture = architecture
        self.image_size = int(image_size)
        self.retfound_weights_path = retfound_weights_path

        if retfound_weights_path and Path(retfound_weights_path).is_file():
            self.architecture = "vit_large_patch16_224"
            self.backbone = timm.create_model(
                "vit_large_patch16_224",
                pretrained=False,
                num_classes=0,
                global_pool="avg",
                img_size=self.image_size,
            )
            ckpt = torch.load(retfound_weights_path, map_location="cpu", weights_only=False)
            state = ckpt.get("model", ckpt)
            state = {k: v for k, v in state.items() if not k.startswith("head.")}
            # Interpolate pos_embed if image_size != 224
            if "pos_embed" in state and state["pos_embed"].shape != self.backbone.pos_embed.shape:
                pos_embed = state["pos_embed"]
                num_extra = 1
                orig_size = int((pos_embed.shape[1] - num_extra) ** 0.5)
                new_size = int((self.backbone.pos_embed.shape[1] - num_extra) ** 0.5)
                extra_tokens = pos_embed[:, :num_extra]
                pos_tokens = pos_embed[:, num_extra:].reshape(-1, orig_size, orig_size, pos_embed.shape[-1]).permute(0, 3, 1, 2)
                pos_tokens = F.interpolate(pos_tokens, size=(new_size, new_size), mode="bicubic", align_corners=False)
                pos_tokens = pos_tokens.permute(0, 2, 3, 1).flatten(1, 2)
                state["pos_embed"] = torch.cat((extra_tokens, pos_tokens), dim=1)
            missing, unexpected = self.backbone.load_state_dict(state, strict=False)
            print(f"    Loaded RETFound CFP weights ({len(missing)} missing, {len(unexpected)} unexpected keys).")
        else:
            kwargs: Dict[str, Any] = {"pretrained": True, "num_classes": 0}
            if "vit" in architecture.lower() or "eva" in architecture.lower() or "dinov2" in architecture.lower():
                kwargs["img_size"] = self.image_size
            try:
                self.backbone = timm.create_model(architecture, dynamic_img_size=True, **kwargs)
            except TypeError:
                self.backbone = timm.create_model(architecture, **kwargs)

        if grad_checkpointing and hasattr(self.backbone, "set_grad_checkpointing"):
            self.backbone.set_grad_checkpointing(True)

        feat_dim = self.backbone.num_features
        self.mc_dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(feat_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        if feats.ndim > 2:
            feats = feats.mean(dim=1)
        return self.classifier(self.mc_dropout(feats)).squeeze(-1)

    def apply_fine_tune_mode(self, mode: str, unfreeze_last_n_blocks: int = 4) -> None:
        if mode == "full":
            for p in self.parameters():
                p.requires_grad = True
            return
        for p in self.backbone.parameters():
            p.requires_grad = False
        for p in self.classifier.parameters():
            p.requires_grad = True
        if mode == "partial":
            blocks = getattr(self.backbone, "blocks", None)
            if blocks is not None and len(blocks) > 0:
                for blk in list(blocks)[-max(1, int(unfreeze_last_n_blocks)) :]:
                    for p in blk.parameters():
                        p.requires_grad = True
            for norm_attr in ("norm", "fc_norm"):
                norm_mod = getattr(self.backbone, norm_attr, None)
                if norm_mod is not None:
                    for p in norm_mod.parameters():
                        p.requires_grad = True

    def parameter_groups(self, lr: float, backbone_lr_mult: float = 0.15) -> List[Dict[str, Any]]:
        bb_params = [p for p in self.backbone.parameters() if p.requires_grad]
        head_params = [p for p in self.classifier.parameters() if p.requires_grad]
        groups: List[Dict[str, Any]] = []
        if bb_params:
            groups.append({"params": bb_params, "lr": lr * backbone_lr_mult})
        if head_params:
            groups.append({"params": head_params, "lr": lr})
        return groups


def build_exp005_model(model_cfg: Dict[str, Any]) -> nn.Module:
    arch = str(model_cfg["architecture"])
    dropout = float(model_cfg.get("dropout", 0.3))
    grad_ckpt = bool(model_cfg.get("grad_checkpointing", False))
    retfound_path = str(model_cfg.get("retfound_weights_path", "") or "")

    if arch in SUPPORTED_ARCHITECTURES and not retfound_path:
        model = build_model(architecture=arch, pretrained=True, dropout=dropout)
        if grad_ckpt and hasattr(model.backbone, "set_grad_checkpointing"):
            model.backbone.set_grad_checkpointing(True)
        init_ckpt = str(model_cfg.get("init_checkpoint", "") or "")
        if init_ckpt and Path(init_ckpt).is_file():
            ckpt = safe_torch_load(Path(init_ckpt), map_location="cpu")
            state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
            model.load_state_dict(state, strict=True)
            print(f"    Initialized {arch} from {init_ckpt}")
        if model_cfg.get("fine_tune_mode", "full") == "frozen":
            for p in model.backbone.parameters():
                p.requires_grad = False
        return model

    model = FoundationGlaucomaNet(
        architecture=arch,
        image_size=int(model_cfg.get("image_size", 392)),
        dropout=dropout,
        retfound_weights_path=retfound_path,
        grad_checkpointing=grad_ckpt,
    )
    model.apply_fine_tune_mode(
        mode=str(model_cfg.get("fine_tune_mode", "partial")),
        unfreeze_last_n_blocks=int(model_cfg.get("unfreeze_last_n_blocks", 4)),
    )
    return model


class ModelEMA:
    """Exponential Moving Average of model weights for smoother calibration & generalization."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(msd[k])


class UnifiedFundusDataset(Dataset):
    """
    Worker-safe dataset supporting JustRAIGS (via FundusScreeningDataset), Chákṣu ZIP,
    and optional scrubbed SMDG-19 image files with consistent 5-key batch dicts.
    """

    def __init__(
        self,
        records: List[Dict[str, Any]],
        preprocess_cfg: PreprocessConfig,
        aug_mode: str = "none",
        seed: int = 42,
        zip_path: Optional[Path] = None,
    ) -> None:
        self.records = records
        self.preprocess_cfg = preprocess_cfg
        self.aug_mode = aug_mode
        self.seed = seed
        self.epoch = 0
        self.zip_path = Path(zip_path) if zip_path else None
        self._zf: Optional[zipfile.ZipFile] = None
        self.photometric_policy = PhotometricDGPolicy()

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.records)

    def _get_zf(self) -> zipfile.ZipFile:
        if self._zf is None:
            assert self.zip_path is not None
            self._zf = zipfile.ZipFile(self.zip_path, "r")
        return self._zf

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.records[idx]
        if self.zip_path is not None and "image_member" in row:
            raw = self._get_zf().read(row["image_member"])
            rgb = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
            source_name = self.zip_path.name
        else:
            rgb = np.asarray(Image.open(row["image_path"]).convert("RGB"))
            source_name = str(row.get("source_dataset", "file"))

        proc = preprocess_fundus_rgb(rgb, self.preprocess_cfg)
        if self.aug_mode != "none":
            rng = np.random.default_rng(self.seed + self.epoch * 100003 + idx * 97)
            if self.aug_mode == "exp005_photometric_dg":
                proc = apply_photometric_dg_augmentation(proc, self.photometric_policy, rng)
            elif self.aug_mode == "exp004_standard":
                proc = apply_fundus_augmentation(proc, EXP004_STANDARD_AUG, rng)

        tensor = torch.from_numpy(to_model_tensor_np(proc, self.preprocess_cfg.normalize_imagenet)).float()
        return {
            "image": tensor,
            "image_id": str(row.get("image_id", row.get("sample_id", idx))),
            "source_archive": source_name,
            "index": int(idx),
            "label": torch.tensor(int(row["label"]), dtype=torch.float32),
        }


class PhotometricJustRAIGSDataset(FundusScreeningDataset):
    """Subclass of FundusScreeningDataset that applies EXP005 PhotometricDGPolicy."""

    def __init__(self, *args: Any, photometric_policy: Optional[PhotometricDGPolicy] = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.photometric_policy = photometric_policy

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if self.photometric_policy is None:
            return super().__getitem__(idx)
        row = self.df.iloc[idx]
        rgb = self._load_rgb(row)
        proc = preprocess_fundus_rgb(rgb, self.preprocess_cfg)
        rng = np.random.default_rng(self.seed + self.epoch * 100003 + idx * 97)
        proc = apply_photometric_dg_augmentation(proc, self.photometric_policy, rng)
        tensor = torch.from_numpy(to_model_tensor_np(proc, self.preprocess_cfg.normalize_imagenet)).float()
        return {
            "image": tensor,
            "image_id": str(row.get("eye_id", row.get("image_id", idx))),
            "source_archive": str(row.get("source_archive", "justraigs")),
            "index": int(idx),
            "label": torch.tensor(int(row[self.label_col]), dtype=torch.float32),
        }


def compute_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    loss_name: str,
    pos_weight: float,
    focal_gamma: float,
    label_smoothing: float,
) -> torch.Tensor:
    if label_smoothing > 0.0:
        targets_sm = targets * (1.0 - label_smoothing) + 0.5 * label_smoothing
    else:
        targets_sm = targets

    pw = torch.tensor([pos_weight], device=logits.device, dtype=logits.dtype)
    bce = F.binary_cross_entropy_with_logits(logits, targets_sm, pos_weight=pw, reduction="none")
    if loss_name == "focal":
        probs = torch.sigmoid(logits)
        pt = probs * targets + (1.0 - probs) * (1.0 - targets)
        focal_factor = (1.0 - pt).clamp(min=1e-6).pow(focal_gamma)
        return (focal_factor * bce).mean()
    return bce.mean()


def build_source_balanced_sampler(
    dataset_sizes: List[Tuple[str, List[int]]],
) -> WeightedRandomSampler:
    """
    Build a source-aware, class-balanced WeightedRandomSampler so every domain
    (JustRAIGS, Chákṣu, optional SMDG-19) contributes balanced positive/negative signal.
    """
    weights: List[float] = []
    n_sources = max(1, len(dataset_sizes))
    for _src_name, labels in dataset_sizes:
        arr = np.asarray(labels, dtype=int)
        n_pos = max(1, int((arr == 1).sum()))
        n_neg = max(1, int((arr == 0).sum()))
        for lbl in arr:
            w = (1.0 / (2.0 * n_pos)) if lbl == 1 else (1.0 / (2.0 * n_neg))
            weights.append(w / n_sources)
    weights_t = torch.as_tensor(weights, dtype=torch.double)
    return WeightedRandomSampler(weights_t, num_samples=len(weights), replacement=True)


def evaluate_loader(model: nn.Module, loader: DataLoader, device: torch.device, use_amp: bool) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_all, labels_all = [], []
    with torch.no_grad():
        for batch in loader:
            x = batch["image"].to(device, non_blocking=True)
            with torch.amp.autocast(device_type="cuda", enabled=use_amp and device.type == "cuda"):
                lg = model(x)
                if lg.ndim > 1:
                    lg = lg.squeeze(-1)
            logits_all.append(lg.float().cpu().numpy())
            labels_all.append(batch["label"].numpy())
    return np.concatenate(logits_all), np.concatenate(labels_all).astype(int)


def find_youden_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    best_thr, best_j = 0.50, -1.0
    for thr in np.linspace(0.05, 0.95, 181):
        m = compute_binary_metrics(y_true, probs, threshold=float(thr))
        j = m["sensitivity"] + m["specificity"] - 1.0
        if j > best_j:
            best_j = j
            best_thr = float(thr)
    return round(best_thr, 4)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="OcuLens AI — EXP005 Multi-Center Trainer")
    parser.add_argument("--config", type=Path, required=True, help="Path to EXP005 YAML config")
    parser.add_argument("--pilot", action="store_true", help="Fast 1-epoch pilot run on small subset to verify VRAM & pipeline")
    parser.add_argument("--resume", type=Path, default=None, help="Optional path to rolling checkpoint to resume")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if cfg.get("safeguards", {}).get("allow_vertical_flip", False):
        raise ValueError("Config safeguard violated: allow_vertical_flip must be false.")

    exp_id = str(cfg["experiment_id"])
    if args.pilot:
        exp_id = f"{exp_id}_pilot"

    t_start = time.perf_counter()
    seed = int(cfg["training"]["seed"])
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg["training"].get("amp", True)) and device.type == "cuda"
    img_size = int(cfg["model"]["image_size"])
    pp_cfg = PreprocessConfig(image_size=img_size, crop_fov=True, apply_clahe=False)

    out_dir = Path("experiments/exp005/artifacts") / exp_id
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = out_dir / f"{exp_id}_best.pt"
    last_ckpt_path = out_dir / f"{exp_id}_last.pt"

    print(f"=== OcuLens AI EXP005: {exp_id} | device={device} | img_size={img_size} | pilot={args.pilot} ===")

    # 1. Load JustRAIGS replay (train/val/cal)
    data_cfg = cfg["data"]
    jr_df = load_manifest_df(Path(data_cfg["justraigs_manifest"]))
    split_col = "split" if "split" in jr_df.columns else "partition"
    label_col = "label" if "label" in jr_df.columns else "final_label"
    image_col = "image_path" if "image_path" in jr_df.columns else "eye_id"

    jr_tr = jr_df[jr_df[split_col] == "train"].reset_index(drop=True)
    n_neg_replay = 120 if args.pilot else int(data_cfg.get("justraigs_neg_replay", 4000))
    jr_tr_pos = jr_tr[jr_tr[label_col] == 1]
    if args.pilot:
        jr_tr_pos = jr_tr_pos.sample(n=min(60, len(jr_tr_pos)), random_state=seed)
    jr_tr_neg = jr_tr[jr_tr[label_col] == 0].sample(n=min(n_neg_replay, len(jr_tr[jr_tr[label_col] == 0])), random_state=seed)
    jr_tr_replay = pd.concat([jr_tr_pos, jr_tr_neg], ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    def _strat_sub(df_sub: pd.DataFrame, n_neg: int) -> pd.DataFrame:
        p = df_sub[df_sub[label_col] == 1]
        if args.pilot:
            p = p.sample(n=min(30, len(p)), random_state=seed)
        n = df_sub[df_sub[label_col] == 0].sample(n=min(n_neg, len(df_sub[df_sub[label_col] == 0])), random_state=seed)
        return pd.concat([p, n], ignore_index=True)

    jr_val_sub = _strat_sub(jr_df[jr_df[split_col] == "val"].reset_index(drop=True), n_neg=60 if args.pilot else 1200)
    jr_cal_sub = _strat_sub(jr_df[jr_df[split_col] == "calibration"].reset_index(drop=True), n_neg=60 if args.pilot else 1200)

    # 2. Load Chákṣu Train.zip ONLY (Test.zip is strictly excluded)
    chaksu_dir = Path(data_cfg["chaksu_dir"])
    ch_train_zip = chaksu_dir / "Train.zip"
    ch_all_tr = pd.DataFrame(_extract_partition_rows(ch_train_zip, chaksu_dir, "train"))
    rng = np.random.default_rng(seed)
    ch_splits = np.array(["train"] * len(ch_all_tr), dtype=object)
    for lbl in (0, 1):
        idxs = np.where(ch_all_tr["label"].values == lbl)[0]
        perm = rng.permutation(idxs)
        n_v = max(1, int(round(len(perm) * 0.15)))
        n_c = max(1, int(round(len(perm) * 0.15)))
        ch_splits[perm[:n_v]] = "val"
        ch_splits[perm[n_v : n_v + n_c]] = "calibration"
    ch_all_tr["split"] = ch_splits

    ch_tr_rows = ch_all_tr[ch_all_tr["split"] == "train"].to_dict(orient="records")
    ch_val_rows = ch_all_tr[ch_all_tr["split"] == "val"].to_dict(orient="records")
    ch_cal_rows = ch_all_tr[ch_all_tr["split"] == "calibration"].to_dict(orient="records")
    if args.pilot:
        ch_tr_rows = ch_tr_rows[:80]
        ch_val_rows = ch_val_rows[:40]
        ch_cal_rows = ch_cal_rows[:40]

    aug_mode = str(data_cfg.get("augmentation_mode", "exp005_photometric_dg"))
    if aug_mode == "exp005_photometric_dg":
        jr_train_ds = PhotometricJustRAIGSDataset(
            jr_tr_replay, image_col=image_col, label_col=label_col, preprocess_cfg=pp_cfg,
            photometric_policy=PhotometricDGPolicy(), seed=seed,
        )
    else:
        jr_train_ds = FundusScreeningDataset(
            jr_tr_replay, image_col=image_col, label_col=label_col, preprocess_cfg=pp_cfg,
            aug_policy=EXP004_STANDARD_AUG, seed=seed,
        )

    sampling_mode = str(data_cfg.get("sampling_mode", "source_balanced"))
    ch_repeat = 1 if (args.pilot or sampling_mode != "natural_repeat") else max(1, int(data_cfg.get("chaksu_repeat", 4)))
    smdg_repeat = 1 if (args.pilot or sampling_mode != "natural_repeat") else max(1, int(data_cfg.get("smdg_repeat", 1)))

    ch_tr_effective = ch_tr_rows * ch_repeat
    ch_train_ds = UnifiedFundusDataset(ch_tr_effective, pp_cfg, aug_mode=aug_mode, seed=seed, zip_path=ch_train_zip)
    train_datasets: List[Dataset] = [jr_train_ds, ch_train_ds]
    source_labels: List[Tuple[str, List[int]]] = [
        ("justraigs", jr_tr_replay[label_col].astype(int).tolist()),
        ("chaksu", [int(r["label"]) for r in ch_tr_effective]),
    ]

    # 3. Optional scrubbed SMDG-19 expansion (strictly pre-scrubbed by data_audit_and_scrubber.py)
    smdg_csv = Path(str(data_cfg.get("smdg_scrubbed_csv", "")))
    smdg_val_loader = None
    smdg_cal_loader = None
    if smdg_csv.is_file():
        smdg_df = pd.read_csv(smdg_csv)
        smdg_tr = smdg_df[smdg_df["split"] == "train"].to_dict(orient="records")
        smdg_val = smdg_df[smdg_df["split"] == "val"].to_dict(orient="records")
        smdg_cal = smdg_df[smdg_df["split"] == "calibration"].to_dict(orient="records")
        if args.pilot:
            smdg_tr, smdg_val, smdg_cal = smdg_tr[:60], smdg_val[:30], smdg_cal[:30]
        if smdg_tr:
            smdg_tr_effective = smdg_tr * smdg_repeat
            train_datasets.append(UnifiedFundusDataset(smdg_tr_effective, pp_cfg, aug_mode=aug_mode, seed=seed))
            source_labels.append(("smdg19", [int(r["label"]) for r in smdg_tr_effective]))
            print(f"    Included scrubbed SMDG-19: train={len(smdg_tr)} (x{smdg_repeat}={len(smdg_tr_effective)}), val={len(smdg_val)}, cal={len(smdg_cal)}")
        if smdg_val:
            smdg_val_loader = DataLoader(UnifiedFundusDataset(smdg_val, pp_cfg, aug_mode="none"), batch_size=16, shuffle=False, num_workers=0)
        if smdg_cal:
            smdg_cal_loader = DataLoader(UnifiedFundusDataset(smdg_cal, pp_cfg, aug_mode="none"), batch_size=16, shuffle=False, num_workers=0)
    else:
        print("    [INFO] No scrubbed SMDG-19 manifest found; training on JustRAIGS + Chákṣu Train.")

    joint_train_ds = ConcatDataset(train_datasets)
    print(f"    Sampling mode={sampling_mode} | Total samples/epoch={len(joint_train_ds)} | "
          + ", ".join(f"{name}={len(lbls)}" for name, lbls in source_labels))

    tr_cfg = cfg["training"]
    batch_size = int(tr_cfg["batch_size"])
    grad_accum = int(tr_cfg["grad_accum_steps"])
    epochs = 1 if args.pilot else int(tr_cfg["epochs"])

    if sampling_mode == "natural_repeat":
        train_loader = DataLoader(
            joint_train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
            drop_last=True,
        )
    else:
        sampler = build_source_balanced_sampler(source_labels)
        train_loader = DataLoader(
            joint_train_ds,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
            drop_last=True,
        )
    jr_val_loader = DataLoader(FundusScreeningDataset(jr_val_sub, image_col=image_col, label_col=label_col, preprocess_cfg=pp_cfg), batch_size=16, shuffle=False, num_workers=0)
    ch_val_loader = DataLoader(UnifiedFundusDataset(ch_val_rows, pp_cfg, aug_mode="none", zip_path=ch_train_zip), batch_size=16, shuffle=False, num_workers=0)
    jr_cal_loader = DataLoader(FundusScreeningDataset(jr_cal_sub, image_col=image_col, label_col=label_col, preprocess_cfg=pp_cfg), batch_size=16, shuffle=False, num_workers=0)
    ch_cal_loader = DataLoader(UnifiedFundusDataset(ch_cal_rows, pp_cfg, aug_mode="none", zip_path=ch_train_zip), batch_size=16, shuffle=False, num_workers=0)

    # 4. Build model, optimizer, scheduler, EMA
    model = build_exp005_model(cfg["model"]).to(device)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"    Model: {cfg['model']['architecture']} | trainable={trainable_params:,} / {total_params:,}")

    optimizer = torch.optim.AdamW(
        model.parameter_groups(lr=float(tr_cfg["lr"]), backbone_lr_mult=float(tr_cfg.get("backbone_lr_mult", 0.25))),
        weight_decay=float(tr_cfg.get("weight_decay", 0.02)),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ema_helper = ModelEMA(model, decay=float(tr_cfg.get("ema_decay", 0.995))) if tr_cfg.get("use_ema", True) else None

    total_opt_steps = max(1, math.ceil(len(train_loader) / grad_accum) * epochs)
    warmup_steps = max(1, int(total_opt_steps * (float(tr_cfg.get("warmup_epochs", 1)) / max(1, epochs))))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    start_epoch = 1
    best_mean_val = -1.0
    best_epoch = 0
    history: List[Dict[str, Any]] = []

    if args.resume and args.resume.is_file():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_mean_val = float(ckpt.get("best_mean_val", -1.0))
        best_epoch = int(ckpt.get("best_epoch", 0))
        history = list(ckpt.get("history", []))
        if ema_helper is not None and "ema_state_dict" in ckpt:
            ema_helper.ema.load_state_dict(ckpt["ema_state_dict"])
        print(f"    Resumed from {args.resume} at epoch {start_epoch}")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # 5. Training loop
    for epoch in range(start_epoch, epochs + 1):
        ep_t0 = time.perf_counter()
        for ds in train_datasets:
            if hasattr(ds, "set_epoch"):
                ds.set_epoch(epoch)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_batches = 0

        for step, batch in enumerate(train_loader, start=1):
            x = batch["image"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                logits = model(x)
                if logits.ndim > 1:
                    logits = logits.squeeze(-1)
                loss = compute_loss(
                    logits, y,
                    loss_name=str(tr_cfg.get("loss", "weighted_bce")),
                    pos_weight=float(tr_cfg.get("pos_weight", 2.0)),
                    focal_gamma=float(tr_cfg.get("focal_gamma", 2.0)),
                    label_smoothing=float(tr_cfg.get("label_smoothing", 0.03)),
                ) / grad_accum

            scaler.scale(loss).backward()
            running_loss += float(loss.item() * grad_accum)
            n_batches += 1

            if step % grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                if ema_helper is not None:
                    ema_helper.update(model)

        eval_net = ema_helper.ema if ema_helper is not None else model
        jr_lg, jr_y = evaluate_loader(eval_net, jr_val_loader, device, use_amp)
        ch_lg, ch_y = evaluate_loader(eval_net, ch_val_loader, device, use_amp)
        jr_auc = float(compute_auroc(jr_y, sigmoid_np(jr_lg)))
        ch_auc = float(compute_auroc(ch_y, sigmoid_np(ch_lg)))
        val_aucs = [jr_auc, ch_auc]
        smdg_auc = None
        if smdg_val_loader is not None:
            sm_lg, sm_y = evaluate_loader(eval_net, smdg_val_loader, device, use_amp)
            smdg_auc = float(compute_auroc(sm_y, sigmoid_np(sm_lg)))
            val_aucs.append(smdg_auc)

        mean_val = float(np.mean(val_aucs))
        ep_sec = time.perf_counter() - ep_t0
        peak_vram_mb = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0

        rec = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(1, n_batches), 5),
            "jr_val_auroc": round(jr_auc, 5),
            "chaksu_val_auroc": round(ch_auc, 5),
            "smdg_val_auroc": round(smdg_auc, 5) if smdg_auc is not None else None,
            "mean_val_auroc": round(mean_val, 5),
            "epoch_sec": round(ep_sec, 1),
            "peak_vram_mb": round(peak_vram_mb, 1),
        }
        history.append(rec)
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | loss={rec['train_loss']:.4f} | "
            f"jr_val={jr_auc:.4f} | chaksu_val={ch_auc:.4f} | mean={mean_val:.4f} | "
            f"vram={peak_vram_mb:.0f}MB | {ep_sec:.1f}s"
        )

        # Save rolling resume checkpoint
        torch.save(
            {
                "epoch": epoch,
                "experiment_id": exp_id,
                "config": cfg,
                "model_state_dict": model.state_dict(),
                "ema_state_dict": ema_helper.ema.state_dict() if ema_helper is not None else None,
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_mean_val": best_mean_val,
                "best_epoch": best_epoch,
                "history": history,
            },
            last_ckpt_path,
        )

        if mean_val > best_mean_val:
            best_mean_val = mean_val
            best_epoch = epoch
            torch.save(
                {
                    "experiment_id": exp_id,
                    "epoch": epoch,
                    "config": cfg,
                    "model_state_dict": eval_net.state_dict(),
                    "best_mean_val_auroc": best_mean_val,
                    "image_size": img_size,
                    "architecture": cfg["model"]["architecture"],
                    "retfound_weights_path": cfg["model"].get("retfound_weights_path", ""),
                },
                best_ckpt_path,
            )

    # 6. Fit independent temperature scaling & frozen Youden threshold on pooled internal calibration splits
    best_payload = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_payload["model_state_dict"])

    cal_logits_list, cal_labels_list = [], []
    for loader in (jr_cal_loader, ch_cal_loader, smdg_cal_loader):
        if loader is not None:
            lg, y = evaluate_loader(model, loader, device, use_amp)
            cal_logits_list.append(lg)
            cal_labels_list.append(y)
    cal_logits = np.concatenate(cal_logits_list)
    cal_labels = np.concatenate(cal_labels_list)

    cal_res = fit_temperature_scaling(cal_logits, cal_labels)
    temperature = float(cal_res["temperature"]) if isinstance(cal_res, dict) else float(cal_res)
    cal_probs = sigmoid_np(cal_logits / temperature)
    cal_youden_thr = find_youden_threshold(cal_labels, cal_probs)

    best_payload["calibration_temperature"] = temperature
    best_payload["calibration_threshold_youden"] = cal_youden_thr
    best_payload["calibration_ece"] = float(expected_calibration_error(cal_labels, cal_probs)["ece"])
    torch.save(best_payload, best_ckpt_path)

    summary = {
        "experiment_id": exp_id,
        "pilot_mode": args.pilot,
        "best_epoch": best_epoch,
        "best_mean_val_auroc": round(best_mean_val, 5),
        "calibration_temperature": round(temperature, 5),
        "calibration_threshold_youden": cal_youden_thr,
        "calibration_ece": round(best_payload["calibration_ece"], 5),
        "peak_vram_mb": round((torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0, 1),
        "duration_min": round((time.perf_counter() - t_start) / 60.0, 2),
        "best_checkpoint": str(best_ckpt_path),
        "history": history,
    }
    summary_path = out_dir / f"{exp_id}_train_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== Training Complete ===\n" + json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
