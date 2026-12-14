#!/usr/bin/env python3
"""
OcuLens AI v3.3.8 — Task-Aware Real CUDA GPU Synthetic Training Smoke Test.

Supports:
  --task segmentation   Uses ODOCSegmentationUNet (requires PyTorch + CUDA; does NOT require timm)
  --task classification Uses build_model(architecture) (requires PyTorch + CUDA + timm when needed)

NEVER silently falls back to CPU — reports `NOT_EXECUTED` when CUDA or required
packages are absent, with live runtime package inventory.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def _probe_ml_packages() -> Dict[str, Any]:
    installed: Dict[str, str] = {}
    missing = []
    for pkg in ("torch", "torchvision", "timm"):
        try:
            mod = importlib.import_module(pkg)
            installed[pkg] = getattr(mod, "__version__", "installed")
        except ImportError:
            missing.append(pkg)
    return {"installed": installed, "missing": missing}


def _write_json(output_json: Path | None, result: Dict[str, Any]) -> Dict[str, Any]:
    if output_json:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def run_cuda_gpu_smoke(
    output_json: Path | None = None,
    architecture: str = "resnet50",
    task: str = "classification",
) -> Dict[str, Any]:
    task_norm = task.lower().strip()
    if task_norm not in {"classification", "segmentation"}:
        raise ValueError(f"Unsupported smoke test task: {task!r}. Expected 'classification' or 'segmentation'.")

    pkg_info = _probe_ml_packages()
    required_pkgs = ["torch"] if task_norm == "segmentation" else ["torch", "timm"]
    req_missing = [p for p in required_pkgs if p in pkg_info["missing"]]
    if req_missing:
        return _write_json(
            output_json,
            {
                "status": "NOT_EXECUTED",
                "task": task_norm,
                "reason": f"Missing required packages for task='{task_norm}': {req_missing}",
                "installed_packages": pkg_info["installed"],
                "missing_packages": pkg_info["missing"],
                "cuda_available": False,
                "cuda_tested": False,
            },
        )

    import torch
    import torch.nn as nn

    if not torch.cuda.is_available():
        return _write_json(
            output_json,
            {
                "status": "NOT_EXECUTED",
                "task": task_norm,
                "reason": "No CUDA GPU detected in this runtime (refusing to fall back to CPU).",
                "installed_packages": pkg_info["installed"],
                "missing_packages": pkg_info["missing"],
                "torch_version": torch.__version__,
                "timm_version": pkg_info["installed"].get("timm"),
                "cuda_available": False,
                "cuda_tested": False,
            },
        )

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    if task_norm == "segmentation":
        from src.segmentation.od_oc_unet import ODOCSegmentationUNet, soft_dice_bce_loss
        from src.training.recovery import safe_torch_load

        x = torch.randn(2, 3, 64, 64, device=device)
        y_masks = (torch.rand(2, 2, 64, 64, device=device) > 0.5).float()

        model = ODOCSegmentationUNet().to(device)
        first_param = next(model.parameters())
        before_weight = first_param.detach().clone()

        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        forward_pass_ok = bool(tuple(logits.shape) == (2, 2, 64, 64))
        loss = soft_dice_bce_loss(logits, y_masks)
        loss.backward()
        backward_pass_ok = any(p.grad is not None for p in model.parameters())
        optimizer.step()

        after_weight = first_param.detach().clone()
        params_changed = bool(not torch.allclose(before_weight, after_weight))
        assert forward_pass_ok and backward_pass_ok and params_changed, "Segmentation GPU forward/backward/optimizer check failed!"

        model.eval()
        with torch.no_grad():
            ref_out = model(x)

        with tempfile.TemporaryDirectory(prefix="oculens_seg_gpu_smoke_") as tmp:
            ckpt_path = Path(tmp) / "od_oc_unet_cuda_smoke.pt"
            torch.save({"task": "od_oc_segmentation", "state_dict": model.state_dict()}, ckpt_path)
            checkpoint_saved = ckpt_path.exists() and ckpt_path.stat().st_size > 0
            reloaded = ODOCSegmentationUNet().to(device)
            reloaded.load_state_dict(safe_torch_load(ckpt_path, map_location=device)["state_dict"])
            reloaded.eval()
            with torch.no_grad():
                reload_out = reloaded(x)
            max_diff = float((ref_out - reload_out).abs().max().item())
            assert checkpoint_saved and max_diff < 1e-5, f"Reloaded segmentation GPU checkpoint mismatch: max_diff={max_diff}"

        elapsed = round(time.perf_counter() - t0, 3)
        return _write_json(
            output_json,
            {
                "status": "PASSED_CUDA",
                "task": "segmentation",
                "architecture": "ODOCSegmentationUNet",
                "timm_required": False,
                "cuda_available": True,
                "cuda_tested": True,
                "gpu_model": props.name,
                "gpu_vram_gb": round(props.total_memory / (1024 ** 3), 2),
                "cuda_version": torch.version.cuda,
                "installed_packages": pkg_info["installed"],
                "missing_packages": pkg_info["missing"],
                "torch_version": torch.__version__,
                "timm_version": pkg_info["installed"].get("timm"),
                "forward_pass_ok": forward_pass_ok,
                "backward_pass_ok": backward_pass_ok,
                "optimizer_params_changed": params_changed,
                "checkpoint_saved": checkpoint_saved,
                "checkpoint_reloaded_ok": max_diff < 1e-5,
                "checkpoint_reload_max_abs_diff": max_diff,
                "synthetic_loss": round(float(loss.item()), 5),
                "runtime_sec": elapsed,
                "disclaimer": "Synthetic segmentation GPU smoke test only; NOT clinical dataset performance.",
            },
        )

    # Classification task
    from src.models.backbones import build_model
    from src.training.recovery import safe_torch_load

    x = torch.randn(4, 3, 64, 64, device=device)
    y = torch.tensor([0.0, 1.0, 0.0, 1.0], device=device)

    model = build_model(architecture=architecture, pretrained=False, dropout=0.2).to(device)
    before_weight = model.classifier.weight.detach().clone()

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.BCEWithLogitsLoss()

    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(x)
    forward_pass_ok = bool(logits.shape == (4,))
    loss = criterion(logits, y)
    loss.backward()
    backward_pass_ok = any(p.grad is not None for p in model.parameters())
    optimizer.step()

    after_weight = model.classifier.weight.detach().clone()
    params_changed = bool(not torch.allclose(before_weight, after_weight))
    assert forward_pass_ok and backward_pass_ok and params_changed, "Classification GPU forward/backward/optimizer check failed!"

    model.eval()
    with torch.no_grad():
        ref_out = model(x)

    with tempfile.TemporaryDirectory(prefix="oculens_cls_gpu_smoke_") as tmp:
        ckpt_path = Path(tmp) / f"{architecture}_cuda_smoke.pt"
        torch.save({"architecture": architecture, "state_dict": model.state_dict()}, ckpt_path)
        checkpoint_saved = ckpt_path.exists() and ckpt_path.stat().st_size > 0
        reloaded = build_model(architecture=architecture, pretrained=False, dropout=0.2).to(device)
        reloaded.load_state_dict(safe_torch_load(ckpt_path, map_location=device)["state_dict"])
        reloaded.eval()
        with torch.no_grad():
            reload_out = reloaded(x)
        max_diff = float((ref_out - reload_out).abs().max().item())
        assert checkpoint_saved and max_diff < 1e-5, f"Reloaded GPU checkpoint mismatch: max_diff={max_diff}"

    elapsed = round(time.perf_counter() - t0, 3)
    return _write_json(
        output_json,
        {
            "status": "PASSED_CUDA",
            "task": "classification",
            "architecture": architecture,
            "timm_required": True,
            "cuda_available": True,
            "cuda_tested": True,
            "gpu_model": props.name,
            "gpu_vram_gb": round(props.total_memory / (1024 ** 3), 2),
            "cuda_version": torch.version.cuda,
            "installed_packages": pkg_info["installed"],
            "missing_packages": pkg_info["missing"],
            "torch_version": torch.__version__,
            "timm_version": pkg_info["installed"].get("timm"),
            "forward_pass_ok": forward_pass_ok,
            "backward_pass_ok": backward_pass_ok,
            "optimizer_params_changed": params_changed,
            "checkpoint_saved": checkpoint_saved,
            "checkpoint_reloaded_ok": max_diff < 1e-5,
            "checkpoint_reload_max_abs_diff": max_diff,
            "synthetic_loss": round(float(loss.item()), 5),
            "runtime_sec": elapsed,
            "disclaimer": "Synthetic classification GPU smoke test only; NOT clinical dataset performance.",
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OcuLens AI v3.3.8 — Task-Aware Real CUDA GPU Smoke Test")
    parser.add_argument("--task", type=str, choices=["classification", "segmentation"], default="classification")
    parser.add_argument("--output-json", type=Path, default=Path("reports/gpu_smoke_result.json"))
    parser.add_argument("--architecture", type=str, default="resnet50")
    args = parser.parse_args()
    res = run_cuda_gpu_smoke(args.output_json, args.architecture, task=args.task)
    print(json.dumps(res, indent=2))
