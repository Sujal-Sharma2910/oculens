#!/usr/bin/env python3
"""
OcuLens AI v3.3.10 — Real HPC CUDA GPU U-Net Segmentation Smoke Test.

Uses the actual `ODOCSegmentationUNet` on live CUDA (`torch.cuda.is_available() == True`).
Verifies: forward pass, soft_dice_bce_loss, backpropagation, AdamW update, atomic checkpoint
saving, safe weights_only=True checkpoint reload, and output consistency.
NEVER silently falls back to CPU — clearly reports `NOT_EXECUTED` when CUDA is unavailable.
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

_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.training.recovery import safe_torch_load
from src.utils.hpc_env import atomic_torch_save, detect_hpc_scheduler


def _probe_packages() -> Dict[str, Any]:
    installed, missing = {}, []
    for pkg in ("torch", "torchvision", "timm"):
        try:
            m = importlib.import_module(pkg)
            installed[pkg] = getattr(m, "__version__", "installed")
        except ImportError:
            missing.append(pkg)
    return {"installed": installed, "missing": missing}


def _write_json(output_json: Path | None, result: Dict[str, Any]) -> Dict[str, Any]:
    if output_json:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def run_hpc_unet_gpu_smoke(output_json: Path | None = None) -> Dict[str, Any]:
    pkg_info = _probe_packages()
    sched = detect_hpc_scheduler()
    if "torch" in pkg_info["missing"]:
        return _write_json(
            output_json,
            {
                "status": "NOT_EXECUTED",
                "task": "segmentation",
                "reason": "PyTorch (`torch`) is not installed in this environment.",
                "installed_packages": pkg_info["installed"],
                "missing_packages": pkg_info["missing"],
                "scheduler": sched["scheduler"],
                "cuda_available": False,
                "cuda_tested": False,
            },
        )

    import torch

    if not torch.cuda.is_available():
        return _write_json(
            output_json,
            {
                "status": "NOT_EXECUTED",
                "task": "segmentation",
                "reason": "CUDA is unavailable in this runtime (refusing to silently fall back to CPU).",
                "installed_packages": pkg_info["installed"],
                "missing_packages": pkg_info["missing"],
                "torch_version": torch.__version__,
                "scheduler": sched["scheduler"],
                "cuda_available": False,
                "cuda_tested": False,
            },
        )

    from src.segmentation.od_oc_unet import ODOCSegmentationUNet, soft_dice_bce_loss

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    x = torch.randn(2, 3, 64, 64, device=device)
    y = (torch.rand(2, 2, 64, 64, device=device) > 0.5).float()

    model = ODOCSegmentationUNet().to(device)
    first_param = next(model.parameters())
    before = first_param.detach().clone()

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(x)
    forward_ok = bool(tuple(logits.shape) == (2, 2, 64, 64))
    loss = soft_dice_bce_loss(logits, y)
    loss.backward()
    backward_ok = any(p.grad is not None for p in model.parameters())
    optimizer.step()

    after = first_param.detach().clone()
    params_changed = bool(not torch.allclose(before, after))
    assert forward_ok and backward_ok and params_changed, "HPC U-Net GPU forward/backward/optimizer check failed!"

    model.eval()
    with torch.no_grad():
        ref_out = model(x)

    with tempfile.TemporaryDirectory(prefix="oculens_hpc_smoke_") as tmp:
        ckpt_p = Path(tmp) / "od_oc_unet_hpc_smoke.pt"
        atomic_torch_save({"task": "od_oc_segmentation", "state_dict": model.state_dict()}, ckpt_p)
        ckpt_saved = ckpt_p.exists() and ckpt_p.stat().st_size > 0
        reloaded = ODOCSegmentationUNet().to(device)
        reloaded.load_state_dict(safe_torch_load(ckpt_p, map_location=device)["state_dict"])
        reloaded.eval()
        with torch.no_grad():
            rel_out = reloaded(x)
        max_diff = float((ref_out - rel_out).abs().max().item())
        assert ckpt_saved and max_diff < 1e-5, f"Reloaded HPC U-Net checkpoint mismatch: max_diff={max_diff}"

    return _write_json(
        output_json,
        {
            "status": "PASSED_CUDA",
            "task": "segmentation",
            "architecture": "ODOCSegmentationUNet",
            "scheduler": sched["scheduler"],
            "cuda_available": True,
            "cuda_tested": True,
            "gpu_model": props.name,
            "gpu_vram_gb": round(props.total_memory / (1024 ** 3), 2),
            "cuda_version": torch.version.cuda,
            "torch_version": torch.__version__,
            "installed_packages": pkg_info["installed"],
            "missing_packages": pkg_info["missing"],
            "forward_pass_ok": forward_ok,
            "backward_pass_ok": backward_ok,
            "optimizer_params_changed": params_changed,
            "checkpoint_saved": ckpt_saved,
            "checkpoint_reloaded_ok": max_diff < 1e-5,
            "checkpoint_reload_max_abs_diff": max_diff,
            "synthetic_loss": round(float(loss.item()), 5),
            "runtime_sec": round(time.perf_counter() - t0, 3),
            "disclaimer": "Synthetic HPC CUDA smoke test only; NOT clinical dataset performance.",
        },
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="OcuLens AI v3.3.10 — HPC U-Net CUDA GPU Smoke Test")
    parser.add_argument("--output-json", type=Path, default=Path("reports/hpc_gpu_smoke_result.json"))
    args = parser.parse_args(argv)
    res = run_hpc_unet_gpu_smoke(args.output_json)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
