#!/usr/bin/env python3
"""
OcuLens AI v3.3.11 — Local VS Code + RTX 4050 Chunked Training Orchestrator.

Cross-platform (Windows PowerShell/CMD, WSL2, Linux, macOS):
  - Streams directly from official Chákṣu `Train.zip` (never extracts ~230 GB).
  - Trains in 4-epoch chunks (`--epochs-per-chunk 4`) with durable milestone checkpoints
    saved every 4 epochs (`--checkpoint-every 4`) plus `latest.pt` and `best.pt`.
  - Uses RTX 4050 6 GB VRAM-safe defaults: `image_size=256`, `batch_size=2`,
    `grad_accum_steps=4` (effective batch size 8), and CUDA AMP FP16.
  - Auto-resumes from `artifacts/checkpoints/od_oc_unet_chaksu_latest.pt` across chunks.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import yaml

from src.segmentation.train_segmentation import train_segmentation


def run_rtx4050_chunks(
    config_path: Path = Path("configs/train_chaksu_rtx4050.yaml"),
    data_dir: Path = Path("data/chaksu"),
    manifest_csv: Path = Path("artifacts/manifests/chaksu_train_val.csv"),
    checkpoint_dir: Path = Path("artifacts/checkpoints"),
    log_dir: Path = Path("artifacts/logs"),
    mode: str = "single-chunk",
    cooldown_seconds: int = 15,
    epochs_override: int | None = None,
    epochs_per_chunk_override: int | None = None,
    checkpoint_every_override: int | None = None,
    batch_size_override: int | None = None,
    grad_accum_override: int | None = None,
    image_size_override: int | None = None,
    num_workers_override: int | None = None,
    no_amp: bool = False,
    auto_resume: bool = True,
) -> dict:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    tr = cfg["training"]

    dataset_id = str(cfg.get("dataset_id", "chaksu"))
    registry_path = Path(cfg.get("registry_path", "configs/datasets.yaml"))
    total_epochs = int(epochs_override if epochs_override is not None else tr["epochs"])
    epochs_per_chunk = int(epochs_per_chunk_override if epochs_per_chunk_override is not None else tr.get("epochs_per_chunk", 4))
    checkpoint_every = int(checkpoint_every_override if checkpoint_every_override is not None else tr.get("checkpoint_every", 4))
    batch_size = int(batch_size_override if batch_size_override is not None else tr["batch_size"])
    grad_accum_steps = int(grad_accum_override if grad_accum_override is not None else tr.get("grad_accum_steps", 4))
    image_size = int(image_size_override if image_size_override is not None else tr["image_size"])
    num_workers = int(num_workers_override if num_workers_override is not None else tr.get("num_workers", 2))
    lr = float(tr["lr"])
    seed = int(tr.get("seed", 42))
    use_amp = (not no_amp) and bool(cfg.get("hardware_target", {}).get("use_amp", True))

    checkpoint_dir = Path(checkpoint_dir)
    log_dir = Path(log_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    best_ckpt = checkpoint_dir / f"od_oc_unet_{dataset_id}_best.pt"
    latest_ckpt = checkpoint_dir / f"od_oc_unet_{dataset_id}_latest.pt"
    ledger_path = log_dir / "rtx4050_segmentation_ledger.jsonl"

    chunk_runs = []
    chunk_idx = 0
    while True:
        chunk_idx += 1
        resume_from = latest_ckpt if (auto_resume and latest_ckpt.is_file()) else None
        print(
            f"\n=== OcuLens RTX 4050 Chunk #{chunk_idx} "
            f"(epochs_per_chunk={epochs_per_chunk}, checkpoint_every={checkpoint_every}, "
            f"batch_size={batch_size} x grad_accum={grad_accum_steps}, resume={resume_from}) ==="
        )
        res = train_segmentation(
            manifest_csv=manifest_csv,
            out_ckpt=best_ckpt,
            latest_ckpt=latest_ckpt,
            ledger_path=ledger_path,
            base_dir=data_dir,
            dataset_id=dataset_id,
            registry_path=registry_path,
            cloud_environment=False,
            resume_from=resume_from,
            image_size=image_size,
            epochs=total_epochs,
            batch_size=batch_size,
            lr=lr,
            grad_accum_steps=grad_accum_steps,
            checkpoint_every=checkpoint_every,
            epochs_per_chunk=epochs_per_chunk,
            num_workers=num_workers,
            use_amp=use_amp,
            seed=seed,
        )
        chunk_runs.append(
            {
                "chunk": chunk_idx,
                "status": res["status"],
                "last_completed_epoch": res["last_completed_epoch"],
                "total_epochs": res["total_epochs"],
                "milestone_checkpoints": res.get("milestone_checkpoints", []),
            }
        )
        if res["completed"] or res["status"] != "CHUNK_COMPLETED" or mode == "single-chunk":
            break
        if cooldown_seconds > 0:
            print(f"[COOLDOWN] Pausing {cooldown_seconds}s before next 4-epoch chunk (Ctrl+C safe anytime)...")
            time.sleep(cooldown_seconds)

    return {
        "mode": mode,
        "final_status": chunk_runs[-1]["status"] if chunk_runs else "NO_OP",
        "chunks_executed": len(chunk_runs),
        "last_completed_epoch": chunk_runs[-1]["last_completed_epoch"] if chunk_runs else 0,
        "total_epochs": total_epochs,
        "best_checkpoint": str(best_ckpt),
        "latest_checkpoint": str(latest_ckpt),
        "chunk_runs": chunk_runs,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="OcuLens AI v3.3.11 — VS Code + RTX 4050 Chunked Trainer")
    parser.add_argument("--config", type=Path, default=Path("configs/train_chaksu_rtx4050.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/chaksu"))
    parser.add_argument("--manifest-csv", type=Path, default=Path("artifacts/manifests/chaksu_train_val.csv"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("artifacts/checkpoints"))
    parser.add_argument("--log-dir", type=Path, default=Path("artifacts/logs"))
    parser.add_argument("--mode", choices=["single-chunk", "all-chunks"], default="single-chunk")
    parser.add_argument("--cooldown-seconds", type=int, default=15)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--epochs-per-chunk", type=int, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-auto-resume", action="store_true")
    args = parser.parse_args(argv)
    out = run_rtx4050_chunks(
        config_path=args.config,
        data_dir=args.data_dir,
        manifest_csv=args.manifest_csv,
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir,
        mode=args.mode,
        cooldown_seconds=args.cooldown_seconds,
        epochs_override=args.epochs,
        epochs_per_chunk_override=args.epochs_per_chunk,
        checkpoint_every_override=args.checkpoint_every,
        batch_size_override=args.batch_size,
        grad_accum_override=args.grad_accum_steps,
        image_size_override=args.image_size,
        num_workers_override=args.num_workers,
        no_amp=args.no_amp,
        auto_resume=not args.no_auto_resume,
    )
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
