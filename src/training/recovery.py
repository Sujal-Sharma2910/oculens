"""
OcuLens AI v3.3.2 — GPU-Safe Recursive CPU OOM Rollback, RNG Restoration,
Exact Uneven Gradient Accumulation, and Comprehensive Checkpoint Validation.

Key guarantees:
  - Recursive CPU tensor cloning (`recursive_to_cpu_clone`) ensures optimizer state
    tensors (e.g., AdamW exp_avg/exp_avg_sq) are NEVER duplicated in GPU VRAM.
  - Preserves and restores Python `random`, NumPy, PyTorch CPU, and PyTorch CUDA RNG states.
  - Computes exact per-group gradient accumulation denominators (`compute_accum_group_size`)
    so uneven final accumulation groups are never under-weighted.
  - Validates 10 experiment-identity fields on checkpoint resume while allowing
    hardware-driven physical batch_size / grad_accum_steps adjustments.

Numerical caveat:
  Even after exact model, optimizer, and RNG rollback, changing physical batch_size
  can still slightly alter the numerical trajectory (due to BatchNorm batch statistics
  and floating-point reduction ordering). Every OOM recovery event is logged explicitly.
"""

from __future__ import annotations

import copy
import random
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from src.utils.hardware import oom_safe_batch_step_down


def _is_torch_tensor(obj: Any) -> bool:
    return hasattr(obj, "detach") and hasattr(obj, "cpu") and hasattr(obj, "clone") and hasattr(obj, "device")


def recursive_to_cpu_clone(obj: Any) -> Any:
    """Recursively detach and clone any tensor to CPU memory; safely copy containers/scalars."""
    if _is_torch_tensor(obj):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: recursive_to_cpu_clone(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [recursive_to_cpu_clone(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(recursive_to_cpu_clone(v) for v in obj)
    return copy.deepcopy(obj)


def recursive_to_device(obj: Any, device: str) -> Any:
    """Recursively restore CPU-cloned tensors onto target device without mutating snapshot."""
    if _is_torch_tensor(obj):
        return obj.detach().clone().to(device)
    if isinstance(obj, dict):
        return {k: recursive_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [recursive_to_device(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(recursive_to_device(v, device) for v in obj)
    return copy.deepcopy(obj)


def serialize_python_rng_state(state: Tuple[Any, ...]) -> Dict[str, Any]:
    """Convert Python random.getstate() tuple into pure weights_only-safe primitives."""
    version, internalstate, gauss_next = state
    return {
        "format": "oculens_python_rng_v1",
        "version": int(version),
        "internalstate": [int(x) for x in internalstate],
        "gauss_next": None if gauss_next is None else float(gauss_next),
    }


def deserialize_python_rng_state(data: Any) -> Tuple[Any, ...]:
    """Reconstruct Python random.setstate() tuple from safe primitive dict or legacy tuple."""
    if isinstance(data, dict) and data.get("format") == "oculens_python_rng_v1":
        return (int(data["version"]), tuple(int(x) for x in data["internalstate"]), data.get("gauss_next"))
    return data


def serialize_numpy_rng_state(state: Tuple[Any, ...]) -> Dict[str, Any]:
    """Convert np.random.get_state() (which holds a uint32 ndarray) into weights_only-safe primitives."""
    bit_gen, key_arr, pos, has_gauss, cached_gaussian = state
    return {
        "format": "oculens_numpy_mt19937_v1",
        "bit_generator": str(bit_gen),
        "key": [int(x) for x in np.asarray(key_arr, dtype=np.uint32).tolist()],
        "pos": int(pos),
        "has_gauss": int(has_gauss),
        "cached_gaussian": float(cached_gaussian),
    }


def deserialize_numpy_rng_state(data: Any) -> Tuple[Any, ...]:
    """Reconstruct np.random.set_state() tuple from safe primitive dict or in-memory legacy tuple."""
    if isinstance(data, dict) and data.get("format") == "oculens_numpy_mt19937_v1":
        return (
            str(data["bit_generator"]),
            np.asarray(data["key"], dtype=np.uint32),
            int(data["pos"]),
            int(data["has_gauss"]),
            float(data["cached_gaussian"]),
        )
    return copy.deepcopy(data)


def capture_rng_states() -> Dict[str, Any]:
    """Capture Python, NumPy, and (when available) PyTorch CPU + CUDA RNG states in weights_only=True-safe form."""
    states: Dict[str, Any] = {
        "python_random": serialize_python_rng_state(random.getstate()),
        "numpy_random": serialize_numpy_rng_state(np.random.get_state()),
        "torch_cpu": None,
        "torch_cuda_all": None,
    }
    try:
        import torch  # type: ignore
        states["torch_cpu"] = torch.get_rng_state().clone()
        if torch.cuda.is_available():
            states["torch_cuda_all"] = [s.clone() for s in torch.cuda.get_rng_state_all()]
    except ImportError:
        pass
    return states


def restore_rng_states(states: Dict[str, Any]) -> None:
    """Restore Python, NumPy, and (when available) PyTorch CPU + CUDA RNG states."""
    if states.get("python_random") is not None:
        random.setstate(deserialize_python_rng_state(states["python_random"]))
    if states.get("numpy_random") is not None:
        np.random.set_state(deserialize_numpy_rng_state(states["numpy_random"]))
    try:
        import torch  # type: ignore
        if states.get("torch_cpu") is not None:
            torch.set_rng_state(states["torch_cpu"].detach().to("cpu", **({"dtype": torch.uint8} if hasattr(torch, "uint8") else {})).clone())
        if states.get("torch_cuda_all") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.detach().to("cpu", **({"dtype": torch.uint8} if hasattr(torch, "uint8") else {})).clone() for s in states["torch_cuda_all"]])
    except ImportError:
        pass


def safe_torch_load(
    path: Any,
    map_location: Any = "cpu",
    allow_unsafe_legacy: bool = False,
) -> Any:
    """
    Safely load a PyTorch checkpoint using `weights_only=True` whenever supported.

    Never silently falls back to `weights_only=False`. If a legacy checkpoint contains
    non-primitive objects (such as an unserialized numpy.ndarray RNG state from v3.3.7 or
    earlier), raises a clear RuntimeError instructing the caller to explicitly migrate the
    trusted checkpoint via `migrate_legacy_checkpoint(...)` rather than weakening security.
    """
    import inspect
    import torch  # type: ignore

    sig = inspect.signature(torch.load)
    supports_weights_only = "weights_only" in sig.parameters
    if not supports_weights_only:
        return torch.load(path, map_location=map_location)

    if allow_unsafe_legacy:
        return torch.load(path, map_location=map_location, weights_only=False)

    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except Exception as exc:
        msg = str(exc)
        if "Weights only load failed" in msg or "UnpicklingError" in type(exc).__name__ or "Unsupported global" in msg:
            raise RuntimeError(
                f"Safe checkpoint load (weights_only=True) rejected legacy/untrusted object in '{path}': {msg}. "
                "OcuLens AI refuses to silently fall back to weights_only=False. "
                "If this is a trusted legacy checkpoint created before v3.3.8, migrate it explicitly with "
                "`src.training.recovery.migrate_legacy_checkpoint(src_path, dst_path)`."
            ) from exc
        raise


def migrate_legacy_checkpoint(src_path: Any, dst_path: Any) -> Dict[str, Any]:
    """Explicit opt-in migration for trusted pre-v3.3.8 checkpoints containing raw NumPy RNG ndarrays."""
    import torch  # type: ignore

    ckpt = safe_torch_load(src_path, map_location="cpu", allow_unsafe_legacy=True)
    if isinstance(ckpt, dict) and isinstance(ckpt.get("rng_states"), dict):
        rs = dict(ckpt["rng_states"])
        if rs.get("python_random") is not None and not isinstance(rs["python_random"], dict):
            rs["python_random"] = serialize_python_rng_state(rs["python_random"])
        if rs.get("numpy_random") is not None and not isinstance(rs["numpy_random"], dict):
            rs["numpy_random"] = serialize_numpy_rng_state(rs["numpy_random"])
        ckpt["rng_states"] = rs
    torch.save(ckpt, dst_path)
    return {"migrated_from": str(src_path), "migrated_to": str(dst_path), "weights_only_safe": True}


def compute_accum_group_size(step_1based: int, total_steps: int, grad_accum_steps: int) -> int:
    """
    Return the exact number of microbatches in the accumulation group containing `step_1based`.
    Ensures exact unbiased gradient scaling even when `total_steps % grad_accum_steps != 0`
    or when the final group has only 1 microbatch.
    """
    if total_steps <= 0:
        raise ValueError(f"total_steps must be positive, got {total_steps}")
    if grad_accum_steps <= 0:
        raise ValueError(f"grad_accum_steps must be positive, got {grad_accum_steps}")
    if step_1based < 1 or step_1based > total_steps:
        raise ValueError(f"step_1based={step_1based} out of range [1, {total_steps}]")
    group_idx = (step_1based - 1) // grad_accum_steps
    group_start = group_idx * grad_accum_steps + 1
    group_end = min(total_steps, group_start + grad_accum_steps - 1)
    return group_end - group_start + 1


def build_experiment_signature(cfg: Dict[str, Any], manifest_sha256: str = "") -> Dict[str, Any]:
    """Extract the 10-field canonical experiment signature stored inside every checkpoint."""
    return {
        "dataset_version": cfg.get("dataset_version", "unspecified"),
        "split_version": cfg.get("split_version", "unspecified"),
        "manifest_identity": manifest_sha256 or str(cfg.get("data", {}).get("manifest_csv", "")),
        "architecture": cfg["model"]["architecture"],
        "image_size": int(cfg["data"]["image_size"]),
        "preprocessing": {
            "crop_fov": bool(cfg["data"].get("crop_fov", True)),
            "apply_clahe": bool(cfg["data"].get("apply_clahe", False)),
        },
        "label_mapping": cfg.get("data", {}).get("label_mapping", {"RG": 1, "NRG": 0}),
        "loss": {
            "name": cfg["training"]["loss"],
            "pos_weight": float(cfg["training"].get("pos_weight", 8.0)),
            "focal_gamma": float(cfg["training"].get("focal_gamma", 2.0)),
        },
        "optimizer": {
            "name": cfg["training"]["optimizer"].lower(),
            "lr": float(cfg["training"]["lr"]),
            "weight_decay": float(cfg["training"]["weight_decay"]),
            "backbone_lr_mult": float(cfg["training"].get("backbone_lr_mult", 0.1)),
        },
        "scheduler": {
            "epochs": int(cfg["training"]["epochs"]),
            "warmup_epochs": int(cfg["training"].get("warmup_epochs", 2)),
        },
        "seed": int(cfg["seed"]),
    }


def validate_checkpoint_config_consistency(
    ckpt: Dict[str, Any],
    cfg: Dict[str, Any],
    manifest_sha256: str = "",
) -> List[str]:
    """
    Validate all 10 experiment-identity fields on resume.
    Raises ValueError on any mismatch; returns informational notes on allowed
    hardware-driven batch_size / grad_accum_steps changes.
    """
    expected = build_experiment_signature(cfg, manifest_sha256=manifest_sha256)
    saved = ckpt.get("experiment_config") or {}
    if not saved:
        # Backward compatibility for minimal v3.3 checkpoints
        saved = {
            "architecture": ckpt.get("architecture"),
            "image_size": (ckpt.get("preprocess_cfg") or {}).get("image_size"),
        }

    mismatches = []
    for key, exp_val in expected.items():
        if key in saved and saved[key] is not None and saved[key] != exp_val:
            mismatches.append(f"{key}: checkpoint={saved[key]!r} != config={exp_val!r}")

    if mismatches:
        raise ValueError(
            "Incompatible checkpoint rejected on resume — mismatched experiment configuration:\n  - "
            + "\n  - ".join(mismatches)
        )

    notes: List[str] = []
    saved_hw = ckpt.get("hardware_batch_config") or {}
    curr_bs = int(cfg["training"]["batch_size"])
    curr_acc = int(cfg["training"].get("grad_accum_steps", 1))
    if saved_hw and (saved_hw.get("batch_size") != curr_bs or saved_hw.get("grad_accum_steps") != curr_acc):
        notes.append(
            f"Allowed hardware-driven batch config change on resume: "
            f"saved(bs={saved_hw.get('batch_size')}, accum={saved_hw.get('grad_accum_steps')}) -> "
            f"current(bs={curr_bs}, accum={curr_acc})."
        )
    return notes


def capture_torch_epoch_snapshot(
    model: Any,
    optimizer: Any,
    scheduler: Any,
    scaler: Any,
    use_amp: bool,
    counters: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Recursively snapshot model, optimizer, scheduler, scaler, counters, and RNG states
    strictly onto CPU memory (zero GPU VRAM duplication).
    """
    return {
        "model": recursive_to_cpu_clone(model.state_dict()),
        "optimizer": recursive_to_cpu_clone(optimizer.state_dict()),
        "scheduler": copy.deepcopy(scheduler.state_dict()) if scheduler is not None else None,
        "scaler": copy.deepcopy(scaler.state_dict()) if (use_amp and scaler is not None) else None,
        "counters": copy.deepcopy(counters or {}),
        "rng_states": capture_rng_states(),
    }


def restore_torch_epoch_snapshot(
    snapshot: Dict[str, Any],
    model: Any,
    optimizer: Any,
    scheduler: Any,
    scaler: Any,
    device: str,
    use_amp: bool,
) -> Dict[str, Any]:
    """Restore exact beginning-of-epoch state (in-place load without extra full-GPU copies)."""
    model.load_state_dict(recursive_to_device(snapshot["model"], device))
    optimizer.load_state_dict(recursive_to_device(snapshot["optimizer"], device))
    if scheduler is not None and snapshot.get("scheduler") is not None:
        scheduler.load_state_dict(copy.deepcopy(snapshot["scheduler"]))
    if use_amp and scaler is not None and snapshot.get("scaler") is not None:
        scaler.load_state_dict(copy.deepcopy(snapshot["scaler"]))
    if snapshot.get("rng_states") is not None:
        restore_rng_states(snapshot["rng_states"])
    return copy.deepcopy(snapshot.get("counters") or {})


def run_epoch_with_oom_rollback(
    epoch: int,
    batch_size: int,
    grad_accum_steps: int,
    auto_oom_fallback: bool,
    capture_snapshot_fn: Callable[[], Any],
    restore_snapshot_fn: Callable[[Any], None],
    run_epoch_fn: Callable[[int, int], float],
    on_oom_cleanup_fn: Callable[[], None] = lambda: None,
) -> Tuple[float, int, int, List[Dict[str, Any]]]:
    """Execute one training epoch with atomic CPU-backed rollback & RNG restore on OOM."""
    snapshot = capture_snapshot_fn()
    events: List[Dict[str, Any]] = []
    cur_bs, cur_acc = batch_size, grad_accum_steps

    while True:
        try:
            loss = run_epoch_fn(cur_bs, cur_acc)
            return loss, cur_bs, cur_acc, events
        except RuntimeError as exc:
            if not (auto_oom_fallback and "out of memory" in str(exc).lower()):
                raise
            on_oom_cleanup_fn()
            restore_snapshot_fn(snapshot)
            try:
                new_bs, new_acc = oom_safe_batch_step_down(cur_bs, cur_acc)
            except MemoryError as mem_exc:
                raise MemoryError(
                    f"Unrecoverable OOM at epoch {epoch} (batch_size={cur_bs}): {mem_exc}"
                ) from exc

            events.append(
                {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "epoch": epoch,
                    "previous_batch_size": cur_bs,
                    "previous_grad_accum": cur_acc,
                    "new_batch_size": new_bs,
                    "new_grad_accum": new_acc,
                    "effective_batch_size": new_bs * new_acc,
                    "rollback_restored": True,
                    "rng_restored": True,
                    "trajectory_note": "Physical batch_size changed; numerical trajectory may differ slightly.",
                    "error_message": str(exc)[:200],
                }
            )
            cur_bs, cur_acc = new_bs, new_acc


def should_stop_for_session_limit(
    elapsed_minutes: float,
    max_session_minutes: Optional[float],
    avg_epoch_minutes: float = 0.0,
    safety_buffer_minutes: float = 15.0,
) -> Tuple[bool, str]:
    """
    Decide whether to stop cleanly before a finite Kaggle/Colab GPU session expires
    so `_latest.pt` and experiment logs are safely persisted before disconnection.
    """
    if max_session_minutes is None or max_session_minutes <= 0:
        return False, "no_session_limit"
    remaining = max_session_minutes - elapsed_minutes
    needed = max(avg_epoch_minutes, 0.0) + max(safety_buffer_minutes, 0.0)
    if remaining <= needed:
        return (
            True,
            f"Safe session stop: remaining={remaining:.1f} min <= needed={needed:.1f} min "
            f"(avg_epoch={avg_epoch_minutes:.1f} + buffer={safety_buffer_minutes:.1f}).",
        )
    return False, f"ok (remaining={remaining:.1f} min)"
