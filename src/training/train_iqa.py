#!/usr/bin/env python3
"""
OcuLens AI v3 — Experiment C: Dedicated RIQA Training Pipeline (Issue H).

Trains `OcuLensIQANet` on BRSET + SHA-256-deduplicated EyeQ quality labels only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
from typing import Dict

import numpy as np
from src.data.dataset import FundusScreeningDataset, load_manifest_df
from src.data.registry import load_dataset_registry, validate_experiment_config
from src.data.preprocessing import PreprocessConfig


def train_iqa_model(
    manifest_path: Path,
    out_ckpt: Path,
    dataset_id: str = "eyeq",
    registry_path: Path = Path("configs/datasets.yaml"),
    cloud_environment: bool = False,
    architecture: str = "resnet34",
    image_size: int = 256,
    epochs: int = 12,
    batch_size: int = 32,
    lr: float = 3e-4,
    seed: int = 42,
) -> Dict[str, object]:
    reg = load_dataset_registry(registry_path)
    validate_experiment_config(
        {"experiment_id": f"iqa_{dataset_id}", "task": "iqa", "training_datasets": [dataset_id]},
        reg,
        enforce_license_gates=True,
        cloud_environment=cloud_environment,
    )
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from src.models.iqa_model import IQA_CLASSES, OcuLensIQANet

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = load_manifest_df(manifest_path)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    pp_cfg = PreprocessConfig(image_size=image_size, crop_fov=True)
    train_ds = FundusScreeningDataset(train_df, label_col="iqa_label", preprocess_cfg=pp_cfg)
    val_ds = FundusScreeningDataset(val_df, label_col="iqa_label", preprocess_cfg=pp_cfg)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = OcuLensIQANet(architecture=architecture, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_acc = -1.0
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            imgs = batch["image"].to(device)
            targets = batch["label"].long().to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(imgs), targets)
            loss.backward()
            optimizer.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for batch in val_loader:
                imgs = batch["image"].to(device)
                targets = batch["label"].long().to(device)
                preds = model(imgs).argmax(dim=1)
                correct += int((preds == targets).sum().item())
                total += int(targets.numel())
        acc = correct / max(total, 1)
        print(f"IQA Epoch {epoch:02d}/{epochs} | val_acc={acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            torch.save(
                {
                    "task": "retinal_image_quality_assessment",
                    "architecture": architecture,
                    "classes": list(IQA_CLASSES),
                    "image_size": image_size,
                    "validated_iqa": True,
                    "val_accuracy": round(best_acc, 5),
                    "state_dict": model.state_dict(),
                },
                out_ckpt,
            )
    return {"checkpoint": str(out_ckpt), "best_val_accuracy": round(best_acc, 5)}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="OcuLens AI v3.3.8 — RIQA Trainer")
    parser.add_argument("--manifest", "--manifest-csv", dest="manifest", type=Path, required=True)
    parser.add_argument("--out-ckpt", type=Path, default=Path("artifacts/checkpoints/iqa_resnet34_best.pt"))
    parser.add_argument("--dataset-id", type=str, default="eyeq")
    parser.add_argument("--registry-path", type=Path, default=Path("configs/datasets.yaml"))
    parser.add_argument("--architecture", type=str, default="resnet34")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv=None) -> int:
    args = build_arg_parser().parse_args(argv)
    res = train_iqa_model(
        manifest_path=args.manifest,
        out_ckpt=args.out_ckpt,
        dataset_id=args.dataset_id,
        registry_path=args.registry_path,
        architecture=args.architecture,
        image_size=args.image_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )
    print("[OK] RIQA training complete:", res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
