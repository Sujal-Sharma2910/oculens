"""
OcuLens AI v3.3 — Hardware-Adaptive Colab Environment Detector & OOM Safeguards (Req 2).

Detects actual runtime hardware (GPU, VRAM, RAM, local SSD, optional Google Drive mount,
CUDA, PyTorch, timm, CPU cores) and classifies it into one of 5 hardware profiles:
  A_LOW_RESOURCE_GPU  (< 12 GB VRAM)
  B_T4_CLASS_GPU      (12–20 GB VRAM, e.g. Colab Free T4 15 GB)
  C_L4_CLASS_GPU      (20–32 GB VRAM, e.g. Colab Pro L4 24 GB)
  D_A100_CLASS_GPU    (>= 32 GB VRAM, e.g. Colab Pro+ A100 40/80 GB)
  E_CPU_ONLY          (No CUDA GPU detected)
"""

from __future__ import annotations

import json
import os
import platform
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


@dataclass(frozen=True)
class HardwareRecommendation:
    profile_id: str
    profile_label: str
    image_size: int
    batch_size: int
    grad_accum_steps: int
    effective_batch_size: int
    num_workers: int
    amp: bool
    amp_dtype: str
    recommended_architectures: Tuple[str, ...]
    checkpoint_every_n_epochs: int
    notes: str


def classify_hardware_profile(
    cuda_available: bool,
    vram_gb: Optional[float],
    cpu_count: int = 2,
) -> HardwareRecommendation:
    """Pure-function hardware classifier (directly testable with mocked hardware profiles)."""
    workers = max(0, min(4, max(cpu_count - 1, 0))) if cuda_available else 0
    if not cuda_available or vram_gb is None or vram_gb <= 0:
        return HardwareRecommendation(
            profile_id="E_CPU_ONLY",
            profile_label="E. CPU-only environment",
            image_size=256,
            batch_size=8,
            grad_accum_steps=4,
            effective_batch_size=32,
            num_workers=0,
            amp=False,
            amp_dtype="float32",
            recommended_architectures=("resnet50",),
            checkpoint_every_n_epochs=1,
            notes="CPU-only suitable strictly for unit/smoke tests and inference, NOT 101k full-corpus training.",
        )
    if vram_gb < 12.0:
        return HardwareRecommendation(
            profile_id="A_LOW_RESOURCE_GPU",
            profile_label="A. Low-resource GPU (<12 GB VRAM)",
            image_size=256,
            batch_size=16,
            grad_accum_steps=4,
            effective_batch_size=64,
            num_workers=min(2, workers),
            amp=True,
            amp_dtype="float16",
            recommended_architectures=("resnet50", "efficientnet_b3"),
            checkpoint_every_n_epochs=1,
            notes="Keep resolution <= 256-320px and use gradient accumulation to prevent OOM.",
        )
    if vram_gb < 20.0:
        return HardwareRecommendation(
            profile_id="B_T4_CLASS_GPU",
            profile_label="B. T4-class GPU (12-20 GB VRAM)",
            image_size=384,
            batch_size=32,
            grad_accum_steps=2,
            effective_batch_size=64,
            num_workers=min(2, workers),
            amp=True,
            amp_dtype="float16",
            recommended_architectures=("resnet50", "efficientnet_b3", "convnext_tiny"),
            checkpoint_every_n_epochs=1,
            notes="Colab Free T4 baseline profile; use local SSD TAR shards and persist checkpoints to Drive.",
        )
    if vram_gb < 32.0:
        return HardwareRecommendation(
            profile_id="C_L4_CLASS_GPU",
            profile_label="C. L4-class GPU (20-32 GB VRAM)",
            image_size=512,
            batch_size=32,
            grad_accum_steps=2,
            effective_batch_size=64,
            num_workers=min(4, workers),
            amp=True,
            amp_dtype="bfloat16",
            recommended_architectures=("resnet50", "tf_efficientnetv2_s", "convnext_tiny", "convnext_small"),
            checkpoint_every_n_epochs=1,
            notes="Colab Pro L4 profile; supports 512px ablations and ConvNeXt-Small cleanly.",
        )
    return HardwareRecommendation(
        profile_id="D_A100_CLASS_GPU",
        profile_label="D. A100-class GPU (>=32 GB VRAM)",
        image_size=512,
        batch_size=64,
        grad_accum_steps=1,
        effective_batch_size=64,
        num_workers=min(4, workers),
        amp=True,
        amp_dtype="bfloat16",
        recommended_architectures=("resnet50", "tf_efficientnetv2_s", "convnext_tiny", "convnext_small"),
        checkpoint_every_n_epochs=1,
        notes="Colab Pro+ A100 profile; native bf16 throughput for full 101k training and deep ensembles.",
    )


def oom_safe_batch_step_down(batch_size: int, grad_accum_steps: int) -> Tuple[int, int]:
    """
    Safely halve batch_size and double grad_accum_steps upon CUDA OOM so the
    effective batch size (`batch_size * grad_accum_steps`) and experiment config remain preserved.
    """
    if batch_size <= 1:
        raise MemoryError("Cannot reduce batch_size below 1; lower image_size or switch GPU tier.")
    new_bs = max(1, batch_size // 2)
    new_accum = grad_accum_steps * max(1, batch_size // new_bs)
    return new_bs, new_accum


def detect_runtime_environment(
    local_path: Path = Path("."),
    drive_mount_path: Path = Path("/content/drive/MyDrive"),
) -> Dict[str, Any]:
    """Inspect live runtime hardware, package versions, local SSD, and optional Drive storage."""
    cpu_count = os.cpu_count() or 1
    ram_gb: Optional[float] = None
    try:
        if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names:
            ram_gb = round((os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024 ** 3), 2)
    except (ValueError, OSError):
        ram_gb = None

    local_usage = shutil.disk_usage(local_path)
    local_free_gb = round(local_usage.free / (1024 ** 3), 2)
    local_total_gb = round(local_usage.total / (1024 ** 3), 2)

    drive_info: Dict[str, Any] = {"mounted": False, "path": str(drive_mount_path), "free_gb": None, "total_gb": None}
    if drive_mount_path.exists():
        try:
            du = shutil.disk_usage(drive_mount_path)
            drive_info = {
                "mounted": True,
                "path": str(drive_mount_path),
                "free_gb": round(du.free / (1024 ** 3), 2),
                "total_gb": round(du.total / (1024 ** 3), 2),
            }
        except OSError:
            pass

    torch_ver, cuda_ver, gpu_name, vram_gb, cuda_ok = None, None, None, None, False
    try:
        import torch  # type: ignore
        torch_ver = torch.__version__
        cuda_ok = bool(torch.cuda.is_available())
        if cuda_ok:
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            vram_gb = round(props.total_memory / (1024 ** 3), 2)
            cuda_ver = torch.version.cuda
    except ImportError:
        pass

    timm_ver = None
    try:
        import timm  # type: ignore
        timm_ver = timm.__version__
    except ImportError:
        pass

    rec = classify_hardware_profile(cuda_available=cuda_ok, vram_gb=vram_gb, cpu_count=cpu_count)

    stage_storage_estimates_gb = {
        "preflight_only": 0.1,
        "external_cohorts_processed": 2.0,
        "justraigs_sequential_sharding_min": 32.0,
        "justraigs_full_simultaneous_extract": 120.0,
        "persistent_checkpoints_and_logs": 3.0,
    }

    return {
        "os": f"{platform.system()} {platform.release()}",
        "python_version": platform.python_version(),
        "cpu_count": cpu_count,
        "ram_gb": ram_gb,
        "torch_version": torch_ver,
        "timm_version": timm_ver,
        "cuda_available": cuda_ok,
        "cuda_version": cuda_ver,
        "gpu_model": gpu_name,
        "gpu_vram_gb": vram_gb,
        "local_disk": {"path": str(local_path.resolve()), "free_gb": local_free_gb, "total_gb": local_total_gb},
        "google_drive": drive_info,
        "recommended_profile": asdict(rec),
        "stage_storage_estimates_gb": stage_storage_estimates_gb,
        "stage_feasibility": {
            stage: local_free_gb >= req for stage, req in stage_storage_estimates_gb.items()
        },
    }


def setup_colab_workspace_dirs(
    local_root: Path = Path("/content/oculens_local"),
    persistent_root: Path = Path("/content/drive/MyDrive/OcuLens_Persistent"),
) -> Dict[str, str]:
    """
    Create high-I/O temporary dirs on local runtime SSD and persistent dirs on Drive
    (falling back cleanly to local_root/persistent if Drive is not mounted).
    """
    actual_persist = persistent_root if persistent_root.parent.exists() else (local_root / "persistent")
    dirs = {
        "local_raw_tmp": local_root / "raw_tmp",
        "local_shards": local_root / "shards",
        "persistent_checkpoints": actual_persist / "checkpoints",
        "persistent_manifests": actual_persist / "manifests",
        "persistent_logs": actual_persist / "logs",
        "persistent_reports": actual_persist / "reports",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return {k: str(v) for k, v in dirs.items()}


if __name__ == "__main__":
    print(json.dumps(detect_runtime_environment(), indent=2))
