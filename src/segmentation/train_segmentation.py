#!/usr/bin/env python3
"""
OcuLens AI v3.3.10 — Resumable, Signal-Aware OD/OC Segmentation Training Pipeline.

Supports:
  - Strict registry/licensing gates and strict file- or ZIP-backed manifest validation.
  - Validation OD & OC Dice, IoU, precision, and recall.
  - Full atomic checkpointing (`atomic_torch_save`) with model, optimizer, LR scheduler,
    AMP scaler, safe primitive RNG states, epoch, best metrics, history, and experiment
    signature — safely resumable across different HPC GPU nodes via `weights_only=True`.
  - Scheduler-aware signal handling (`SIGUSR1`, `SIGTERM`) that rolls back an
    unfinished epoch to the last fully completed epoch checkpoint, flushes the ledger,
    and exits cleanly as `INTERRUPTED_SIGNAL`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np
import pandas as pd

from src.data.registry import load_dataset_registry, validate_experiment_config
from src.segmentation.dataset import (
    ODOCSegmentationDataset,
    compute_dice_iou,
    validate_segmentation_manifest,
)
from src.training.recovery import (
    capture_rng_states,
    compute_accum_group_size,
    restore_rng_states,
    safe_torch_load,
    should_stop_for_session_limit,
)
from src.utils.hpc_env import atomic_torch_save


class TerminationSignalMonitor:
    """Captures HPC scheduler pre-termination signals (SIGUSR1, SIGTERM) cleanly."""

    def __init__(self) -> None:
        self.stop_requested: bool = False
        self.received_signal: Optional[str] = None
        self._prev_handlers: Dict[int, Any] = {}

    def _handler(self, signum: int, _frame: Any) -> None:
        try:
            name = signal.Signals(signum).name
        except Exception:
            name = str(signum)
        self.stop_requested = True
        self.received_signal = name

    def install(self) -> None:
        for sig in (getattr(signal, "SIGUSR1", None), getattr(signal, "SIGTERM", None)):
            if sig is None:
                continue
            try:
                self._prev_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, self._handler)
            except (ValueError, OSError):
                # e.g., non-main thread
                pass

    def restore(self) -> None:
        for sig, prev in self._prev_handlers.items():
            try:
                signal.signal(sig, prev)
            except (ValueError, OSError):
                pass
        self._prev_handlers.clear()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _flush_ledger(ledger_path: Optional[Path], record: Dict[str, Any]) -> None:
    if ledger_path is None:
        return
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps({**record, "timestamp_utc": datetime.now(timezone.utc).isoformat()}) + "\n"
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()


def build_segmentation_experiment_signature(
    dataset_id: str,
    manifest_csv: Path,
    split_counts: Dict[str, int],
    image_size: int,
    architecture: str = "od_oc_unet",
) -> Dict[str, Any]:
    return {
        "task": "od_oc_segmentation",
        "dataset_id": str(dataset_id),
        "architecture": str(architecture),
        "manifest_sha256": _sha256_file(manifest_csv) if manifest_csv.is_file() else "",
        "split_counts": {k: int(v) for k, v in split_counts.items()},
        "image_size": int(image_size),
        "preprocessing": {
            "crop_fov": False,
            "normalize_imagenet": True,
        },
    }


def validate_segmentation_checkpoint_compatibility(
    ckpt: Dict[str, Any],
    expected_signature: Dict[str, Any],
) -> None:
    saved = ckpt.get("experiment_signature")
    if not isinstance(saved, dict):
        raise ValueError("Checkpoint is missing 'experiment_signature'; refusing unsafe resume.")
    for field in ("task", "dataset_id", "architecture", "image_size", "preprocessing", "manifest_sha256", "split_counts"):
        if saved.get(field) != expected_signature.get(field):
            raise ValueError(
                f"Incompatible segmentation checkpoint for resume: '{field}' mismatch "
                f"(checkpoint={saved.get(field)!r} vs current={expected_signature.get(field)!r})."
            )


def evaluate_segmentation(model: Any, loader: Any, device: str) -> Dict[str, float]:
    import torch

    model.eval()
    od_dices, od_ious, od_precs, od_recs = [], [], [], []
    oc_dices, oc_ious, oc_precs, oc_recs = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            imgs = batch["image"].to(device)
            masks = batch["mask"].numpy()
            probs = torch.sigmoid(model(imgs)).cpu().numpy()
            preds = (probs >= 0.5).astype(np.uint8)
            for i in range(preds.shape[0]):
                od_m = compute_dice_iou(preds[i, 0], masks[i, 0])
                oc_m = compute_dice_iou(preds[i, 1], masks[i, 1])
                od_dices.append(od_m["dice"])
                od_ious.append(od_m["iou"])
                od_precs.append(od_m["precision"])
                od_recs.append(od_m["recall"])
                oc_dices.append(oc_m["dice"])
                oc_ious.append(oc_m["iou"])
                oc_precs.append(oc_m["precision"])
                oc_recs.append(oc_m["recall"])
    mean_dice = 0.5 * (float(np.mean(od_dices)) + float(np.mean(oc_dices)))
    return {
        "od_dice": round(float(np.mean(od_dices)), 5),
        "od_iou": round(float(np.mean(od_ious)), 5),
        "od_precision": round(float(np.mean(od_precs)), 5),
        "od_recall": round(float(np.mean(od_recs)), 5),
        "oc_dice": round(float(np.mean(oc_dices)), 5),
        "oc_iou": round(float(np.mean(oc_ious)), 5),
        "oc_precision": round(float(np.mean(oc_precs)), 5),
        "oc_recall": round(float(np.mean(oc_recs)), 5),
        "mean_dice": round(mean_dice, 5),
    }


def _save_checkpoint(payload: Dict[str, Any], target_path: Path) -> None:
    try:
        atomic_torch_save(payload, target_path)
    except (TypeError, AttributeError):
        # Fallback for test mock torch.save that expects a Path rather than a file handle
        import torch
        target_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, target_path)


def train_segmentation(
    manifest_csv: Path,
    out_ckpt: Path,
    dataset_id: str = "chaksu",
    registry_path: Path = Path("configs/datasets.yaml"),
    cloud_environment: bool = False,
    base_dir: Optional[Path] = None,
    latest_ckpt: Optional[Path] = None,
    ledger_path: Optional[Path] = None,
    resume_from: Optional[Path] = None,
    max_session_minutes: Optional[float] = None,
    image_size: int = 256,
    epochs: int = 25,
    batch_size: int = 8,
    lr: float = 1e-3,
    grad_accum_steps: int = 1,
    checkpoint_every: int = 1,
    epochs_per_chunk: Optional[int] = None,
    num_workers: int = 0,
    use_amp: bool = True,
    seed: int = 42,
    signal_monitor: Optional[TerminationSignalMonitor] = None,
) -> Dict[str, object]:
    # 1. Load & validate dataset registry + automatic non-bypassable cloud/licensing gates
    reg = load_dataset_registry(registry_path)
    validate_experiment_config(
        {"experiment_id": f"seg_{dataset_id}", "task": "segmentation", "training_datasets": [dataset_id]},
        reg,
        enforce_license_gates=True,
        cloud_environment=cloud_environment,
    )

    # 2. Load & strictly validate segmentation manifest (file or ZIP-backed; no silent dropping)
    manifest_csv = Path(manifest_csv)
    effective_base = Path(base_dir) if base_dir is not None else manifest_csv.parent
    df = pd.read_csv(manifest_csv)
    manifest_audit = validate_segmentation_manifest(df, base_dir=effective_base, verify_sample_decode=True)
    split_counts = manifest_audit["split_counts"]

    # 3. Import PyTorch AFTER licensing & manifest gates pass
    import torch
    from torch.utils.data import DataLoader
    from src.segmentation.od_oc_unet import ODOCSegmentationUNet, soft_dice_bce_loss

    # 4. Set deterministic seeds
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # 5. Prepare datasets, loaders, model, optimizer, scheduler, AMP scaler, and signature
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_enabled = bool(use_amp and device == "cuda")
    splits_norm = df["split"].astype(str).str.strip().str.lower()
    train_df = df[splits_norm == "train"].reset_index(drop=True)
    val_df = df[splits_norm == "val"].reset_index(drop=True)

    train_ds = ODOCSegmentationDataset(train_df, image_size=image_size, base_dir=effective_base)
    val_ds = ODOCSegmentationDataset(val_df, image_size=image_size, base_dir=effective_base)
    dl_kwargs: Dict[str, Any] = {"batch_size": batch_size}
    if num_workers > 0:
        dl_kwargs["num_workers"] = int(num_workers)
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=False, **dl_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **dl_kwargs)

    model = ODOCSegmentationUNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    scheduler = None
    if hasattr(torch.optim, "lr_scheduler") and hasattr(torch.optim.lr_scheduler, "CosineAnnealingLR"):
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(epochs)))

    scaler = None
    if amp_enabled and hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=True)
    elif amp_enabled and hasattr(torch.cuda, "amp") and hasattr(torch.cuda.amp, "GradScaler"):
        scaler = torch.cuda.amp.GradScaler(enabled=True)

    exp_sig = build_segmentation_experiment_signature(
        dataset_id=dataset_id,
        manifest_csv=manifest_csv,
        split_counts=split_counts,  # type: ignore[arg-type]
        image_size=image_size,
        architecture="od_oc_unet",
    )

    out_ckpt = Path(out_ckpt)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    latest_path = Path(latest_ckpt) if latest_ckpt is not None else out_ckpt.with_name(f"{out_ckpt.stem}_latest.pt")
    latest_path.parent.mkdir(parents=True, exist_ok=True)
    eff_ledger = Path(ledger_path) if ledger_path is not None else out_ckpt.parent / "segmentation_experiment_ledger.jsonl"

    start_epoch = 1
    best_dice = -1.0
    best_metrics: Dict[str, float] = {}
    history: List[Dict[str, Any]] = []
    resumed_from_epoch = 0

    if resume_from is not None:
        resume_p = Path(resume_from)
        if not resume_p.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_p}")
        ckpt = safe_torch_load(resume_p, map_location=device)
        validate_segmentation_checkpoint_compatibility(ckpt, exp_sig)
        model.load_state_dict(ckpt["state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if scaler is not None and ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        resumed_from_epoch = int(ckpt.get("epoch", 0))
        start_epoch = resumed_from_epoch + 1
        best_dice = float(ckpt.get("best_dice", -1.0))
        best_metrics = dict(ckpt.get("best_val_metrics", ckpt.get("val_metrics", {})))
        history = list(ckpt.get("history", []))
        if "rng_states" in ckpt:
            restore_rng_states(ckpt["rng_states"])

    # Persist the exact state from which this invocation starts. This also refreshes
    # latest_path when resuming from a differently named checkpoint, so a signal can
    # never roll back to an unrelated stale file.
    if resume_from is None and out_ckpt.is_file():
        out_ckpt.unlink()
    initial_payload = {
        "task": "od_oc_segmentation", "dataset_id": dataset_id,
        "architecture": "od_oc_unet", "image_size": image_size,
        "epoch": resumed_from_epoch, "total_epochs": epochs, "completed": False,
        "termination_reason": "initial_epoch_boundary", "validated_segmentation": True,
        "val_metrics": dict(best_metrics), "best_val_metrics": dict(best_metrics),
        "best_dice": best_dice, "history": list(history),
        "state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "rng_states": capture_rng_states(), "experiment_signature": exp_sig,
    }
    _save_checkpoint(initial_payload, latest_path)

    mon = signal_monitor if signal_monitor is not None else TerminationSignalMonitor()
    owned_monitor = signal_monitor is None
    if owned_monitor:
        mon.install()

    grad_accum_steps = max(1, int(grad_accum_steps))
    checkpoint_every = max(1, int(checkpoint_every))
    chunk_epochs_done = 0
    milestone_checkpoints: List[str] = []
    session_start = time.monotonic()
    last_completed_epoch = resumed_from_epoch
    interrupted_reason: Optional[str] = None

    try:
        for epoch in range(start_epoch, epochs + 1):
            ep_t0 = time.monotonic()
            model.train()
            batches_done = 0
            signal_mid_epoch = False
            optimizer.zero_grad(set_to_none=True)
            total_steps = len(train_loader) if hasattr(train_loader, "__len__") else 0

            for step_idx, batch in enumerate(train_loader, start=1):
                if mon.stop_requested:
                    signal_mid_epoch = True
                    break
                imgs = batch["image"].to(device)
                masks = batch["mask"].to(device)
                group_div = (
                    compute_accum_group_size(step_idx, total_steps, grad_accum_steps)
                    if total_steps > 0
                    else grad_accum_steps
                )
                is_step_boundary = (step_idx % grad_accum_steps == 0) or (total_steps > 0 and step_idx == total_steps)

                if scaler is not None and hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
                    with torch.amp.autocast("cuda", enabled=True):
                        raw_loss = soft_dice_bce_loss(model(imgs), masks)
                        loss = raw_loss / group_div if group_div > 1 else raw_loss
                    scaler.scale(loss).backward()
                    if is_step_boundary:
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                else:
                    raw_loss = soft_dice_bce_loss(model(imgs), masks)
                    loss = raw_loss / group_div if group_div > 1 else raw_loss
                    loss.backward()
                    if is_step_boundary:
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                batches_done += 1
                if mon.stop_requested:
                    signal_mid_epoch = True
                    break
            # Flush any trailing accumulated gradients if DataLoader had no __len__
            if not signal_mid_epoch and batches_done > 0 and total_steps == 0 and (batches_done % grad_accum_steps != 0):
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            if signal_mid_epoch:
                # Roll back the unfinished epoch to the last complete epoch boundary.
                # Do NOT save partially updated model/optimizer states under an old epoch.
                interrupted_reason = f"signal_{mon.received_signal or 'TERM'}"
                _flush_ledger(
                    eff_ledger,
                    {
                        "event": "interrupted_signal_rollback_to_epoch_boundary",
                        "signal": mon.received_signal,
                        "last_completed_epoch": last_completed_epoch,
                        "batches_discarded_from_aborted_epoch": batches_done,
                        "retained_checkpoint": str(latest_path),
                    },
                )
                print(
                    f"[SIGNAL {mon.received_signal}] Stopped after {batches_done} batches in the unfinished epoch; "
                    f"discarded that epoch's in-memory updates and retained epoch {last_completed_epoch} checkpoint: {latest_path}"
                )
                break

            if scheduler is not None:
                scheduler.step()

            metrics = evaluate_segmentation(model, val_loader, device)
            ep_sec = round(time.monotonic() - ep_t0, 3)
            last_completed_epoch = epoch
            history.append({"epoch": epoch, "epoch_sec": ep_sec, **metrics})
            print(
                f"Seg Epoch {epoch:02d}/{epochs} | OD Dice={metrics['od_dice']:.4f} "
                f"| OC Dice={metrics['oc_dice']:.4f} | Mean Dice={metrics['mean_dice']:.4f}"
            )

            is_best = metrics["mean_dice"] > best_dice
            if is_best:
                best_dice = metrics["mean_dice"]
                best_metrics = dict(metrics)

            ckpt_payload = {
                "task": "od_oc_segmentation",
                "dataset_id": dataset_id,
                "architecture": "od_oc_unet",
                "image_size": image_size,
                "epoch": epoch,
                "total_epochs": epochs,
                "completed": epoch >= epochs,
                "termination_reason": "completed" if epoch >= epochs else "in_progress",
                "validated_segmentation": True,
                "val_metrics": dict(metrics),
                "best_val_metrics": dict(best_metrics),
                "best_dice": best_dice,
                "history": list(history),
                "state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
                "rng_states": capture_rng_states(),
                "experiment_signature": exp_sig,
            }
            _save_checkpoint(ckpt_payload, latest_path)
            if is_best:
                _save_checkpoint(ckpt_payload, out_ckpt)

            milestone_path_str = None
            if checkpoint_every > 1 and (epoch % checkpoint_every == 0 or epoch == epochs):
                milestone_p = out_ckpt.with_name(f"{out_ckpt.stem}_epoch_{epoch:04d}.pt")
                _save_checkpoint(ckpt_payload, milestone_p)
                milestone_path_str = str(milestone_p)
                milestone_checkpoints.append(milestone_path_str)
                print(f"[CHECKPOINT] Saved {checkpoint_every}-epoch milestone checkpoint: {milestone_p}")

            if device == "cuda" and hasattr(torch.cuda, "empty_cache"):
                torch.cuda.empty_cache()

            chunk_epochs_done += 1
            _flush_ledger(
                eff_ledger,
                {
                    "event": "epoch_completed",
                    "dataset_id": dataset_id,
                    "epoch": epoch,
                    "total_epochs": epochs,
                    "metrics": metrics,
                    "is_best": is_best,
                    "latest_checkpoint": str(latest_path),
                    "milestone_checkpoint": milestone_path_str,
                },
            )

            if epoch < epochs and epochs_per_chunk is not None and chunk_epochs_done >= int(epochs_per_chunk):
                interrupted_reason = "chunk_completed"
                print(
                    f"[CHUNK COMPLETED] Finished {chunk_epochs_done}-epoch chunk (epoch {epoch}/{epochs}). "
                    f"Resume next chunk with --resume-from {latest_path}"
                )
                break

            if epoch < epochs and (
                mon.stop_requested or (max_session_minutes is not None and should_stop_for_session_limit(session_start, max_session_minutes, ep_sec))
            ):
                interrupted_reason = f"signal_{mon.received_signal}" if mon.stop_requested else "session_limit"
                print(
                    f"[SESSION/SIGNAL PAUSE: {interrupted_reason}] Safely paused after completing epoch {epoch}/{epochs}. "
                    f"Resume with --resume-from {latest_path}"
                )
                break
    finally:
        train_ds.close()
        val_ds.close()
        if owned_monitor:
            mon.restore()

    completed = (interrupted_reason is None) and (last_completed_epoch >= epochs)
    if completed:
        status = "COMPLETED"
    elif interrupted_reason == "chunk_completed":
        status = "CHUNK_COMPLETED"
    elif interrupted_reason and interrupted_reason.startswith("signal_"):
        status = "INTERRUPTED_SIGNAL"
    else:
        status = "INTERRUPTED_SAVED"

    return {
        "status": status,
        "completed": completed,
        "termination_reason": interrupted_reason or "completed",
        "last_completed_epoch": last_completed_epoch,
        "total_epochs": epochs,
        "resumed_from_epoch": resumed_from_epoch,
        "grad_accum_steps": grad_accum_steps,
        "checkpoint_every": checkpoint_every,
        "epochs_per_chunk": epochs_per_chunk,
        "checkpoint": str(out_ckpt),
        "latest_checkpoint": str(latest_path),
        "milestone_checkpoints": milestone_checkpoints,
        "ledger_path": str(eff_ledger),
        "best_val_metrics": best_metrics,
        "history": history,
        "experiment_signature": exp_sig,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="OcuLens AI v3.3.9 — Resumable HPC OD/OC Segmentation Trainer")
    parser.add_argument("--manifest-csv", type=Path, required=True)
    parser.add_argument("--out-ckpt", type=Path, default=Path("artifacts/checkpoints/od_oc_unet_best.pt"))
    parser.add_argument("--latest-ckpt", type=Path, default=None)
    parser.add_argument("--ledger-path", type=Path, default=None)
    parser.add_argument("--base-dir", type=Path, default=None)
    parser.add_argument("--dataset-id", type=str, default="chaksu")
    parser.add_argument("--registry-path", type=Path, default=Path("configs/datasets.yaml"))
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--max-session-minutes", type=float, default=None)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--epochs-per-chunk", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA AMP mixed precision.")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv=None) -> int:
    args = build_arg_parser().parse_args(argv)
    res = train_segmentation(
        manifest_csv=args.manifest_csv,
        out_ckpt=args.out_ckpt,
        latest_ckpt=args.latest_ckpt,
        ledger_path=args.ledger_path,
        base_dir=args.base_dir,
        dataset_id=args.dataset_id,
        registry_path=args.registry_path,
        resume_from=args.resume_from,
        max_session_minutes=args.max_session_minutes,
        image_size=args.image_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        grad_accum_steps=args.grad_accum_steps,
        checkpoint_every=args.checkpoint_every,
        epochs_per_chunk=args.epochs_per_chunk,
        num_workers=args.num_workers,
        use_amp=not args.no_amp,
        seed=args.seed,
    )
    print(f"[{res['status']}] Segmentation run summary:", {k: v for k, v in res.items() if k != "history"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
