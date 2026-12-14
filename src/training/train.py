#!/usr/bin/env python3
"""
OcuLens AI v3.3.1 — Reproducible PyTorch Training, Atomic OOM Rollback & Verified Resume.

Fixes in v3.3.1:
  - Captures an exact beginning-of-epoch snapshot (model, optimizer, scaler) before every epoch.
  - On CUDA OOM partway through an epoch, restores the exact beginning-of-epoch state so zero
    partial updates are double-counted, steps down batch_size / adjusts grad_accum_steps,
    logs every recovery event, and retries cleanly (or fails safely with MemoryError).
  - Validates experiment_config consistency on checkpoint resume and restores model, optimizer,
    scheduler, scaler, epoch, history, and oom_recovery_events consistently.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
import warnings
import sys
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
from typing import Any, Dict, List, Optional

import numpy as np
import yaml
try:
    import torch
    from torch.utils.data import DataLoader
except ImportError:
    torch = None  # type: ignore
    DataLoader = None  # type: ignore

from src.data.augmentations import AugmentationPolicy
from src.data.dataset import FundusScreeningDataset, build_class_balanced_sampler, load_manifest_df
from src.data.registry import load_dataset_registry, validate_experiment_config
from src.data.preprocessing import PreprocessConfig
from src.evaluation.calibration import (
    binary_predictive_entropy,
    coverage_risk_curve,
    expected_calibration_error,
    fit_temperature_scaling,
    sigmoid_np,
)
from src.evaluation.metrics import compute_binary_metrics
try:
    from src.models.backbones import build_model
    from src.training.losses import build_loss
except ImportError:
    build_model = None  # type: ignore
    build_loss = None  # type: ignore
from src.training.recovery import (
    build_experiment_signature,
    capture_torch_epoch_snapshot,
    compute_accum_group_size,
    restore_torch_epoch_snapshot,
    run_epoch_with_oom_rollback,
    safe_torch_load,
    should_stop_for_session_limit,
    validate_checkpoint_config_consistency,
)
from src.utils.hardware import detect_runtime_environment


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evaluate_loader(model, loader, device: str, use_amp: bool = True) -> Dict[str, np.ndarray]:
    model.eval()
    logits_all, labels_all = [], []
    with torch.no_grad():
        for batch in loader:
            imgs = batch["image"].to(device, non_blocking=True)
            with torch.amp.autocast(device_type="cuda", enabled=use_amp and device.startswith("cuda")):
                logits = model(imgs)
            logits_all.append(logits.float().cpu().numpy())
            labels_all.append(batch["label"].numpy())
    return {
        "logits": np.concatenate(logits_all),
        "labels": np.concatenate(labels_all).astype(np.int64),
    }


def append_experiment_ledger(ledger_path: Path, row: Dict[str, object]) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    exists = ledger_path.exists()
    with ledger_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def save_training_curves(
    history: List[Dict[str, Any]],
    oom_events: List[Dict[str, Any]],
    out_dir: Path,
    exp_id: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{exp_id}_history.json").write_text(
        json.dumps({"history": history, "oom_recovery_events": oom_events}, indent=2),
        encoding="utf-8",
    )
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        epochs = [h["epoch"] for h in history]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].plot(epochs, [h["train_loss"] for h in history], marker="o", label="Train Loss")
        axes[0].set_title("Training Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(epochs, [h["val_auroc"] for h in history], marker="o", label="Val AUROC")
        axes[1].plot(epochs, [h["val_pr_auc"] for h in history], marker="s", label="Val AUPRC")
        axes[1].set_title("Validation Discrimination")
        axes[1].set_xlabel("Epoch")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / f"{exp_id}_curves.png", dpi=150)
        plt.close(fig)
    except Exception:
        pass


def train_from_config(
    cfg: Dict[str, Any],
    resume_from: Optional[Path] = None,
    auto_resume: bool = False,
    max_session_minutes: Optional[float] = None,
) -> Dict[str, object]:
    # MANDATORY LICENSING & ACCESS GATE (cannot be bypassed via direct CLI)
    reg_path = Path(cfg.get('registry_path', 'configs/datasets.yaml'))
    reg = load_dataset_registry(reg_path)
    validate_experiment_config(
        cfg,
        reg,
        enforce_license_gates=True,
        cloud_environment=bool(cfg.get('cloud_environment', False)),
    )
    seed_everything(int(cfg['seed']))
    env = detect_runtime_environment()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    df = load_manifest_df(Path(cfg["data"]["manifest_csv"]))
    split_col = cfg["data"]["split_col"]
    train_df = df[df[split_col] == "train"].reset_index(drop=True)
    val_df = df[df[split_col] == "val"].reset_index(drop=True)
    cal_df = df[df[split_col] == "calibration"].reset_index(drop=True)

    if len(train_df) == 0 or len(val_df) == 0:
        raise ValueError("Manifest must contain non-empty 'train' and 'val' partitions.")
    if len(cal_df) == 0:
        raise ValueError("Manifest must contain a dedicated 'calibration' partition separate from 'val'.")

    pp_cfg = PreprocessConfig(
        image_size=int(cfg["data"]["image_size"]),
        crop_fov=bool(cfg["data"]["crop_fov"]),
        apply_clahe=bool(cfg["data"]["apply_clahe"]),
    )
    train_ds = FundusScreeningDataset(
        train_df,
        image_col=cfg["data"]["image_col"],
        label_col=cfg["data"]["label_col"],
        preprocess_cfg=pp_cfg,
        aug_policy=AugmentationPolicy(),
        seed=int(cfg["seed"]),
        base_dir=cfg["data"].get("base_dir"),
    )
    val_ds = FundusScreeningDataset(
        val_df, image_col=cfg["data"]["image_col"], label_col=cfg["data"]["label_col"], preprocess_cfg=pp_cfg, base_dir=cfg["data"].get("base_dir")
    )
    cal_ds = FundusScreeningDataset(
        cal_df, image_col=cfg["data"]["image_col"], label_col=cfg["data"]["label_col"], preprocess_cfg=pp_cfg, base_dir=cfg["data"].get("base_dir")
    )

    use_balanced_sampler = bool(cfg["training"].get("class_balanced_sampler", False))
    if use_balanced_sampler:
        warnings.warn("class_balanced_sampler=True samples with replacement; prefer weighted_bce.", UserWarning)
    sampler = build_class_balanced_sampler(train_df[cfg["data"]["label_col"]].values) if use_balanced_sampler else None

    batch_size = int(cfg["training"]["batch_size"])
    accum = int(cfg["training"].get("grad_accum_steps", 1))
    num_workers = int(cfg["data"]["num_workers"])
    pin_mem = bool(cfg["data"]["pin_memory"]) and device == "cuda"

    def make_train_loader(bs: int) -> DataLoader:
        return DataLoader(
            train_ds,
            batch_size=bs,
            shuffle=(sampler is None),
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=pin_mem,
            drop_last=False,
        )

    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_mem)
    cal_loader = DataLoader(cal_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_mem)

    model = build_model(
        architecture=cfg["model"]["architecture"],
        pretrained=bool(cfg["model"]["pretrained"]),
        dropout=float(cfg["model"]["dropout"]),
    ).to(device)

    criterion = build_loss(
        loss_name=cfg["training"]["loss"],
        pos_weight=float(cfg["training"].get("pos_weight", 8.0)),
        focal_gamma=float(cfg["training"].get("focal_gamma", 2.0)),
        device=device,
    )
    param_groups = model.parameter_groups(
        lr=float(cfg["training"]["lr"]),
        backbone_lr_mult=float(cfg["training"].get("backbone_lr_mult", 0.1)),
    )
    opt_name = cfg["training"]["optimizer"].lower()
    if opt_name == "adamw":
        optimizer = torch.optim.AdamW(param_groups, weight_decay=float(cfg["training"]["weight_decay"]))
    elif opt_name == "sgd":
        optimizer = torch.optim.SGD(param_groups, momentum=0.9, weight_decay=float(cfg["training"]["weight_decay"]))
    else:
        raise ValueError(f"Unsupported optimizer: {opt_name}")

    epochs = int(cfg["training"]["epochs"])
    warmup = int(cfg["training"].get("warmup_epochs", 2))

    def lr_lambda(ep: int) -> float:
        if ep < warmup:
            return float(ep + 1) / float(max(1, warmup))
        progress = (ep - warmup) / float(max(1, epochs - warmup))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = bool(cfg["training"]["amp"]) and device == "cuda"
    scaler = torch.amp.GradScaler(device="cuda", enabled=use_amp)

    ckpt_dir = Path(cfg["outputs"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / f"{cfg['experiment_id']}_best.pt"
    latest_ckpt = ckpt_dir / f"{cfg['experiment_id']}_latest.pt"

    exp_config_summary = build_experiment_signature(cfg)

    start_epoch = 1
    best_auroc = -1.0
    best_epoch = 0
    best_val_metrics: Dict[str, object] = {}
    history: List[Dict[str, Any]] = []
    oom_recovery_events: List[Dict[str, Any]] = []
    stale = 0

    resume_target = resume_from or (latest_ckpt if auto_resume and latest_ckpt.exists() else None)
    if resume_target is not None and Path(resume_target).exists():
        r_ckpt = safe_torch_load(resume_target, map_location=device)
        validate_checkpoint_config_consistency(r_ckpt, cfg)
        model.load_state_dict(r_ckpt["state_dict"])
        if "optimizer_state_dict" in r_ckpt:
            optimizer.load_state_dict(r_ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in r_ckpt and r_ckpt["scheduler_state_dict"] is not None:
            scheduler.load_state_dict(r_ckpt["scheduler_state_dict"])
        if "scaler_state_dict" in r_ckpt and r_ckpt["scaler_state_dict"] is not None and use_amp:
            scaler.load_state_dict(r_ckpt["scaler_state_dict"])
        start_epoch = int(r_ckpt.get("epoch", r_ckpt.get("best_epoch", 0))) + 1
        best_epoch = int(r_ckpt.get("best_epoch", 0))
        best_val_metrics = dict(r_ckpt.get("val_metrics") or {})
        best_auroc = float(best_val_metrics.get("auroc", -1.0))
        history = list(r_ckpt.get("history") or [])
        oom_recovery_events = list(r_ckpt.get("oom_recovery_events") or [])
        print(f"[RESUME] Verified & restored {resume_target} -> continuing from epoch {start_epoch}")

    patience = int(cfg["training"].get("early_stopping_patience", 5))
    ckpt_freq = int(cfg["training"].get("checkpoint_every_n_epochs", 1))
    auto_oom = bool(cfg["training"].get("auto_oom_fallback", True))
    start_t = time.time()

    session_limit = max_session_minutes or cfg['training'].get('max_session_minutes')
    epoch_durations: List[float] = []
    interrupted_for_session_limit = False
    for epoch in range(start_epoch, epochs + 1):
        elapsed_min = (time.time() - start_t) / 60.0
        avg_ep = float(np.mean(epoch_durations)) if epoch_durations else 0.0
        stop_now, stop_msg = should_stop_for_session_limit(elapsed_min, session_limit, avg_ep)
        if stop_now:
            interrupted_for_session_limit = True
            print(f'[SESSION GUARD] {stop_msg}')
            break
        ep_t0 = time.time()
        train_ds.set_epoch(epoch)

        def _execute_one_epoch(cur_bs: int, cur_acc: int) -> float:
            loader = make_train_loader(cur_bs)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            running_loss = 0.0
            total_steps = len(loader)
            for step, batch in enumerate(loader, start=1):
                group_size = compute_accum_group_size(step, total_steps, cur_acc)
                imgs = batch["image"].to(device, non_blocking=True)
                targets = batch["label"].to(device, non_blocking=True)
                with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                    logits = model(imgs)
                    loss = criterion(logits, targets) / group_size
                scaler.scale(loss).backward()
                if step % cur_acc == 0 or step == total_steps:
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                running_loss += float(loss.item() * group_size)
            return round(running_loss / max(len(loader), 1), 5)

        def _oom_cleanup() -> None:
            optimizer.zero_grad(set_to_none=True)
            if device == "cuda":
                torch.cuda.empty_cache()

        epoch_loss, batch_size, accum, new_events = run_epoch_with_oom_rollback(
            epoch=epoch,
            batch_size=batch_size,
            grad_accum_steps=accum,
            auto_oom_fallback=auto_oom and (device == "cuda"),
            capture_snapshot_fn=lambda: capture_torch_epoch_snapshot(model, optimizer, scheduler, scaler, use_amp, {'epoch': epoch}),
            restore_snapshot_fn=lambda snap: restore_torch_epoch_snapshot(snap, model, optimizer, scheduler, scaler, device, use_amp),
            run_epoch_fn=_execute_one_epoch,
            on_oom_cleanup_fn=_oom_cleanup,
        )
        if new_events:
            oom_recovery_events.extend(new_events)
            print(f"[OOM ROLLBACK] Epoch {epoch}: restored epoch start & stepped down to bs={batch_size}, accum={accum}")

        scheduler.step()
        val_out = evaluate_loader(model, val_loader, device=device, use_amp=use_amp)
        val_probs = sigmoid_np(val_out["logits"])
        metrics = compute_binary_metrics(val_out["labels"], val_probs, threshold=0.5)
        auroc = float(metrics["auroc"])
        history.append(
            {
                "epoch": epoch,
                "train_loss": epoch_loss,
                "batch_size": batch_size,
                "grad_accum_steps": accum,
                "val_auroc": auroc,
                "val_pr_auc": float(metrics["pr_auc"]),
                "val_f1": float(metrics["f1"]),
                "val_balanced_accuracy": float(metrics["balanced_accuracy"]),
            }
        )
        print(f"Epoch {epoch:02d}/{epochs} | loss={epoch_loss:.4f} | val_auroc={auroc:.4f} | val_auprc={metrics['pr_auc']:.4f}")

        state_bundle = {
            "experiment_id": cfg["experiment_id"],
            "experiment_config": exp_config_summary,
            "hardware_batch_config": {"batch_size": batch_size, "grad_accum_steps": accum},
            "architecture": cfg["model"]["architecture"],
            "dropout": cfg["model"]["dropout"],
            "preprocess_cfg": pp_cfg.__dict__,
            "temperature": 1.0,
            "epoch": epoch,
            "best_epoch": best_epoch,
            "val_metrics": best_val_metrics,
            "history": history,
            "oom_recovery_events": oom_recovery_events,
            "weight_source": model.weight_source,
            "state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if use_amp else None,
        }
        if auroc > best_auroc:
            best_auroc = auroc
            best_epoch = epoch
            stale = 0
            best_val_metrics = dict(metrics)
            state_bundle["best_epoch"] = best_epoch
            state_bundle["val_metrics"] = best_val_metrics
            torch.save(state_bundle, best_ckpt)
        else:
            stale += 1

        epoch_durations.append((time.time() - ep_t0) / 60.0)
        if epoch % ckpt_freq == 0:
            torch.save(state_bundle, latest_ckpt)
        if stale >= patience:
            print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}, AUROC={best_auroc:.4f}).")
            break

    # Independent calibration on held-out `calibration` partition ONLY
    best_payload = safe_torch_load(best_ckpt, map_location=device)
    model.load_state_dict(best_payload["state_dict"])
    cal_out = evaluate_loader(model, cal_loader, device=device, use_amp=use_amp)
    temp = fit_temperature_scaling(cal_out["logits"], cal_out["labels"])
    cal_probs = sigmoid_np(cal_out["logits"] / temp)
    cal_ece = expected_calibration_error(cal_out["labels"], cal_probs)["ece"]
    cal_brier = float(np.mean((cal_probs - cal_out["labels"]) ** 2))
    cov_risk = coverage_risk_curve(cal_out["labels"], cal_probs, binary_predictive_entropy(cal_probs), threshold=0.5)

    best_payload["temperature"] = temp
    best_payload["calibration_metrics"] = {
        "n_calibration_samples": int(len(cal_df)),
        "temperature": temp,
        "calibrated_ece": cal_ece,
        "calibrated_brier": round(cal_brier, 5),
        "coverage_risk": cov_risk,
    }
    torch.save(best_payload, best_ckpt)

    save_training_curves(
        history, oom_recovery_events, Path(cfg["outputs"].get("history_dir", "reports/training_history")), cfg["experiment_id"]
    )

    duration_min = round((time.time() - start_t) / 60.0, 2)
    ledger_row = {
        "experiment_id": cfg["experiment_id"],
        "dataset_version": cfg.get("dataset_version", "unspecified"),
        "split_version": cfg.get("split_version", "unspecified"),
        "architecture": cfg["model"]["architecture"],
        "seed": cfg["seed"],
        "hardware_profile": env["recommended_profile"]["profile_id"],
        "gpu_model": env["gpu_model"] or "CPU",
        "image_size": cfg["data"]["image_size"],
        "final_batch_size": batch_size,
        "final_grad_accum": accum,
        "oom_recovery_count": len(oom_recovery_events),
        "loss": cfg["training"]["loss"],
        "optimizer": cfg["training"]["optimizer"],
        "lr": cfg["training"]["lr"],
        "train_samples": len(train_df),
        "val_samples": len(val_df),
        "cal_samples": len(cal_df),
        "best_epoch": best_epoch,
        "val_auroc": best_val_metrics.get("auroc"),
        "val_auprc": best_val_metrics.get("pr_auc"),
        "val_sensitivity": best_val_metrics.get("sensitivity"),
        "val_specificity": best_val_metrics.get("specificity"),
        "val_balanced_accuracy": best_val_metrics.get("balanced_accuracy"),
        "val_f1": best_val_metrics.get("f1"),
        "cal_temperature": temp,
        "cal_ece": cal_ece,
        "cal_brier": round(cal_brier, 5),
        "duration_min": duration_min,
        "checkpoint_path": str(best_ckpt),
    }
    append_experiment_ledger(Path(cfg["outputs"]["ledger_csv"]), ledger_row)
    return ledger_row


def main() -> int:
    parser = argparse.ArgumentParser(description="OcuLens AI v3.3.1 — PyTorch Training CLI")
    parser.add_argument("--config", type=Path, default=Path("configs/train_baseline.yaml"))
    parser.add_argument("--resume", type=Path, default=None, help="Explicit checkpoint path to resume")
    parser.add_argument("--auto-resume", action="store_true", help="Automatically resume from *_latest.pt if present")
    parser.add_argument("--max-session-minutes", type=float, default=None, help="Safe time-aware stop before Kaggle/Colab session timeout")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    summary = train_from_config(cfg, resume_from=args.resume, auto_resume=args.auto_resume, max_session_minutes=args.max_session_minutes)
    print("[OK] Training & independent calibration complete:", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
