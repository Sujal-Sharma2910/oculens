"""
OcuLens AI v3.3.10 — Institutional HPC Scheduler, Hardware, Storage & Atomic Checkpoint Utilities.

Supports MANIT-style PBS plus Slurm, PBS/PBS Pro, LSF, and interactive GPU allocations
without hardcoding cluster-specific partitions, accounts, queues, or filesystem paths.
"""

from __future__ import annotations

import importlib
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


class HPCStorageError(RuntimeError):
    """Raised when HPC storage paths, permissions, persistence, or capacity checks fail."""


CHAKSU_COMPRESSED_GB_ESTIMATE = 11.33
CHAKSU_UNCOMPRESSED_GB_ESTIMATE = 230.0


def detect_hpc_scheduler(
    env: Optional[Dict[str, str]] = None,
    which_fn: Callable[[str], Optional[str]] = shutil.which,
) -> Dict[str, Any]:
    """Detect active or available HPC job scheduler (Slurm, PBS/PBS Pro, LSF, or interactive)."""
    e = dict(os.environ) if env is None else dict(env)

    if e.get("SLURM_JOB_ID"):
        job_name = e.get("SLURM_JOB_NAME", "")
        is_interactive = job_name.lower() in {"interactive", "bash", "sh", "zsh"} or bool(e.get("SLURM_PTY_PORT"))
        return {
            "scheduler": "slurm",
            "mode": "interactive_allocation" if is_interactive else "batch_job",
            "job_id": e.get("SLURM_JOB_ID"),
            "partition": e.get("SLURM_JOB_PARTITION") or e.get("SLURM_PARTITION"),
            "node_list": e.get("SLURM_NODELIST"),
            "cpus_allocated": e.get("SLURM_CPUS_PER_TASK") or e.get("SLURM_CPUS_ON_NODE"),
            "gpus_allocated": e.get("SLURM_GPUS_ON_NODE") or e.get("CUDA_VISIBLE_DEVICES"),
            "node_local_tmpdir": e.get("SLURM_TMPDIR") or e.get("TMPDIR"),
            "available_commands": [c for c in ("sbatch", "srun", "squeue", "scontrol") if which_fn(c)],
        }

    if e.get("PBS_JOBID"):
        return {
            "scheduler": "pbs",
            "mode": "interactive_allocation" if e.get("PBS_ENVIRONMENT") == "PBS_INTERACTIVE" else "batch_job",
            "job_id": e.get("PBS_JOBID"),
            "queue": e.get("PBS_QUEUE"),
            "node_local_tmpdir": e.get("TMPDIR"),
            "available_commands": [c for c in ("qsub", "qstat") if which_fn(c)],
        }

    if e.get("LSB_JOBID"):
        return {
            "scheduler": "lsf",
            "mode": "interactive_allocation" if e.get("LSB_INTERACTIVE") == "Y" else "batch_job",
            "job_id": e.get("LSB_JOBID"),
            "queue": e.get("LSB_QUEUE"),
            "node_local_tmpdir": e.get("TMPDIR"),
            "available_commands": [c for c in ("bsub", "bjobs") if which_fn(c)],
        }

    # Explicit selection for login nodes where more than one scheduler CLI may be installed.
    requested = str(e.get("OCULENS_HPC_SCHEDULER", "")).strip().lower()
    if requested in {"pbs", "slurm", "lsf"}:
        commands = {"pbs": ("qsub", "qstat"), "slurm": ("sbatch", "srun", "squeue", "scontrol"),
                    "lsf": ("bsub", "bjobs")}[requested]
        return {"scheduler": requested, "mode": "login_or_submit_node", "job_id": None,
                "node_local_tmpdir": e.get("TMPDIR"),
                "available_commands": [c for c in commands if which_fn(c)]}

    # Not currently inside a batch job: check which scheduler CLI is installed on login/interactive node
    if which_fn("sbatch"):
        return {
            "scheduler": "slurm",
            "mode": "login_or_submit_node",
            "job_id": None,
            "node_local_tmpdir": e.get("TMPDIR"),
            "available_commands": [c for c in ("sbatch", "srun", "squeue", "scontrol") if which_fn(c)],
        }
    if which_fn("qsub"):
        return {
            "scheduler": "pbs",
            "mode": "login_or_submit_node",
            "job_id": None,
            "node_local_tmpdir": e.get("TMPDIR"),
            "available_commands": [c for c in ("qsub", "qstat") if which_fn(c)],
        }
    if which_fn("bsub"):
        return {
            "scheduler": "lsf",
            "mode": "login_or_submit_node",
            "job_id": None,
            "node_local_tmpdir": e.get("TMPDIR"),
            "available_commands": [c for c in ("bsub", "bjobs") if which_fn(c)],
        }

    return {
        "scheduler": "interactive_or_local",
        "mode": "interactive_allocation" if e.get("CUDA_VISIBLE_DEVICES") else "local_shell",
        "job_id": None,
        "node_local_tmpdir": e.get("TMPDIR"),
        "available_commands": [],
    }


def _query_nvidia_smi() -> Dict[str, Any]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {"nvidia_smi_available": False, "driver_version": None, "gpus": []}
    try:
        proc = subprocess.run(
            [smi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"nvidia_smi_available": True, "driver_version": None, "gpus": []}
        gpus = []
        driver = None
        for line in proc.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                driver = driver or parts[2]
                gpus.append({"name": parts[0], "vram_gb": round(float(parts[1]) / 1024.0, 2)})
        return {"nvidia_smi_available": True, "driver_version": driver, "gpus": gpus}
    except Exception:
        return {"nvidia_smi_available": True, "driver_version": None, "gpus": []}


def _disk_stats(path: Optional[Path]) -> Dict[str, Any]:
    if path is None:
        return {"path": None, "exists": False, "free_gb": None, "total_gb": None}
    probe = path
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    try:
        u = shutil.disk_usage(probe)
        return {
            "path": str(path),
            "exists": path.exists(),
            "free_gb": round(u.free / (1024 ** 3), 2),
            "total_gb": round(u.total / (1024 ** 3), 2),
        }
    except Exception:
        return {"path": str(path), "exists": path.exists(), "free_gb": None, "total_gb": None}


def _read_ram_gb() -> Optional[float]:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None
    try:
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                return round(kb / (1024 ** 2), 2)
    except Exception:
        return None
    return None


def resolve_hpc_storage_paths(env: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """
    Resolve HPC storage directories strictly from OCULENS_* environment variables
    (never hardcoding cluster-specific paths such as /scratch or /work).
    """
    e = dict(os.environ) if env is None else dict(env)
    project_root = Path(e.get("OCULENS_PROJECT_ROOT", Path.cwd())).resolve()
    data_root = Path(e["OCULENS_DATA_ROOT"]).resolve() if e.get("OCULENS_DATA_ROOT") else None
    scratch_root = Path(e["OCULENS_SCRATCH_ROOT"]).resolve() if e.get("OCULENS_SCRATCH_ROOT") else None
    checkpoint_dir = Path(e.get("OCULENS_CHECKPOINT_DIR", project_root / "artifacts" / "checkpoints")).resolve()
    log_dir = Path(e.get("OCULENS_LOG_DIR", project_root / "artifacts" / "logs")).resolve()
    report_dir = Path(e.get("OCULENS_REPORT_DIR", project_root / "reports")).resolve()

    home_dir = Path(e.get("HOME", str(Path.home()))).resolve()
    node_local_raw = e.get("SLURM_TMPDIR") or e.get("TMPDIR")
    node_local_dir = Path(node_local_raw).resolve() if node_local_raw else None

    return {
        "tiers": {
            "persistent_home": str(home_dir),
            "persistent_project": str(project_root),
            "high_speed_scratch": str(scratch_root) if scratch_root else None,
            "temporary_node_local": str(node_local_dir) if node_local_dir else None,
        },
        "paths": {
            "project_root": project_root,
            "data_root": data_root,
            "scratch_root": scratch_root,
            "checkpoint_dir": checkpoint_dir,
            "log_dir": log_dir,
            "report_dir": report_dir,
            "node_local_dir": node_local_dir,
        },
    }


def _is_inside(child: Path, parent: Optional[Path]) -> bool:
    if parent is None:
        return False
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _default_writable_check(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / f".oculens_write_probe_{os.getpid()}"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return True
    except Exception:
        return False


def validate_hpc_storage(
    env: Optional[Dict[str, str]] = None,
    min_checkpoint_gb: float = 2.0,
    min_scratch_gb: float = 2.0,
    stage_archives_to_local_ssd: bool = False,
    writable_check_fn: Callable[[Path], bool] = _default_writable_check,
    disk_stats_fn: Callable[[Optional[Path]], Dict[str, Any]] = _disk_stats,
) -> Dict[str, Any]:
    """
    Validate HPC storage persistence, permissions, free capacity, and input archives.
    Refuses training if checkpoints are placed exclusively in temporary node-local storage
    or if free space / permissions are insufficient.
    """
    resolved = resolve_hpc_storage_paths(env)
    p = resolved["paths"]

    ckpt_dir: Path = p["checkpoint_dir"]
    node_local_dir: Optional[Path] = p["node_local_dir"]
    scratch_root: Optional[Path] = p["scratch_root"]
    data_root: Optional[Path] = p["data_root"]
    log_dir: Path = p["log_dir"]
    report_dir: Path = p["report_dir"]

    # Never allow checkpoints to be stored exclusively in temporary node-local storage
    if _is_inside(ckpt_dir, node_local_dir) or _is_inside(ckpt_dir, Path("/tmp")):
        raise HPCStorageError(
            f"OCULENS_CHECKPOINT_DIR ({ckpt_dir}) points inside temporary node-local storage "
            f"({node_local_dir or '/tmp'}). Set OCULENS_CHECKPOINT_DIR to persistent project or scratch storage."
        )

    for label, dpath in (("checkpoint_dir", ckpt_dir), ("log_dir", log_dir), ("report_dir", report_dir)):
        if not writable_check_fn(dpath):
            raise HPCStorageError(f"HPC directory '{label}' is not writable: {dpath}")

    ckpt_stats = disk_stats_fn(ckpt_dir)
    if ckpt_stats["free_gb"] is not None and ckpt_stats["free_gb"] < min_checkpoint_gb:
        raise HPCStorageError(
            f"Insufficient free space in OCULENS_CHECKPOINT_DIR ({ckpt_dir}): "
            f"{ckpt_stats['free_gb']} GB free < {min_checkpoint_gb} GB required."
        )

    scratch_stats = disk_stats_fn(scratch_root) if scratch_root else None
    if scratch_stats and scratch_stats["free_gb"] is not None and scratch_stats["free_gb"] < min_scratch_gb:
        raise HPCStorageError(
            f"Insufficient free space in OCULENS_SCRATCH_ROOT ({scratch_root}): "
            f"{scratch_stats['free_gb']} GB free < {min_scratch_gb} GB required."
        )

    local_stats = disk_stats_fn(node_local_dir) if node_local_dir else None
    staging_feasible = bool(
        local_stats
        and local_stats["free_gb"] is not None
        and local_stats["free_gb"] >= (CHAKSU_COMPRESSED_GB_ESTIMATE + 3.0)
    )
    if stage_archives_to_local_ssd and not staging_feasible:
        raise HPCStorageError(
            f"Requested node-local SSD staging of Chákṣu archives (~{CHAKSU_COMPRESSED_GB_ESTIMATE} GB compressed), "
            f"but temporary node-local storage ({node_local_dir}) has insufficient space ({local_stats})."
        )

    archives_found: List[str] = []
    if data_root is not None:
        if not data_root.exists():
            raise HPCStorageError(f"OCULENS_DATA_ROOT does not exist: {data_root}")
        archives_found = sorted(x.name for x in data_root.glob("*.zip"))

    return {
        "status": "OK",
        "tiers": resolved["tiers"],
        "checkpoint_storage": ckpt_stats,
        "scratch_storage": scratch_stats,
        "node_local_storage": local_stats,
        "node_local_archive_staging_feasible": staging_feasible,
        "chaksu_compressed_gb_estimate": CHAKSU_COMPRESSED_GB_ESTIMATE,
        "chaksu_uncompressed_gb_estimate": CHAKSU_UNCOMPRESSED_GB_ESTIMATE,
        "full_extraction_default": False,
        "archives_found_in_data_root": archives_found,
    }


def detect_hpc_hardware(env: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Detect actual HPC GPU, CUDA, driver, PyTorch, CPU, RAM, and storage metrics without assuming GPU models."""
    pkgs: Dict[str, Optional[str]] = {}
    for pkg in ("torch", "torchvision", "timm", "cv2", "numpy", "pandas"):
        try:
            m = importlib.import_module(pkg)
            pkgs[pkg] = getattr(m, "__version__", "installed")
        except ImportError:
            pkgs[pkg] = None

    cuda_avail = False
    cuda_ver = None
    gpu_count = 0
    gpu_models: List[str] = []
    gpu_vram_gb: List[float] = []

    if pkgs["torch"] is not None:
        import torch  # type: ignore
        cuda_avail = bool(torch.cuda.is_available())
        cuda_ver = getattr(torch.version, "cuda", None)
        if cuda_avail:
            gpu_count = int(torch.cuda.device_count())
            for i in range(gpu_count):
                pr = torch.cuda.get_device_properties(i)
                gpu_models.append(str(pr.name))
                gpu_vram_gb.append(round(pr.total_memory / (1024 ** 3), 2))

    smi = _query_nvidia_smi()
    if not gpu_models and smi["gpus"]:
        gpu_count = len(smi["gpus"])
        gpu_models = [g["name"] for g in smi["gpus"]]
        gpu_vram_gb = [g["vram_gb"] for g in smi["gpus"]]

    resolved = resolve_hpc_storage_paths(env)
    paths = resolved["paths"]

    hw = {
        "os": f"{platform.system()} {platform.release()}",
        "python_version": platform.python_version(),
        "cpu_cores": int(os.cpu_count() or 1),
        "ram_gb": _read_ram_gb(),
        "cuda_available": cuda_avail,
        "cuda_version": cuda_ver,
        "nvidia_driver_version": smi["driver_version"],
        "gpu_count": gpu_count,
        "gpu_models": gpu_models,
        "gpu_vram_gb": gpu_vram_gb,
        "packages": pkgs,
        "project_storage": _disk_stats(paths["project_root"]),
        "scratch_storage": _disk_stats(paths["scratch_root"]) if paths["scratch_root"] else None,
        "node_local_storage": _disk_stats(paths["node_local_dir"]) if paths["node_local_dir"] else None,
    }
    hw["recommended_single_gpu_starting_config"] = recommend_hpc_segmentation_config(hw)
    return hw


def recommend_hpc_segmentation_config(hw: Dict[str, Any]) -> Dict[str, Any]:
    """Generate a conservative single-GPU starting configuration based on detected hardware (benchmark before finalizing)."""
    cpus = int(hw.get("cpu_cores") or 2)
    workers = max(0, min(4, cpus - 1))
    vram_list = hw.get("gpu_vram_gb") or []
    min_vram = min(vram_list) if vram_list else 0.0

    if not hw.get("cuda_available", False):
        return {
            "device_mode": "cpu_only_not_for_full_training",
            "gpus": 0,
            "image_size": 256,
            "batch_size": 2,
            "num_workers": min(2, workers),
            "use_amp": False,
            "note": "No live CUDA GPU detected. Request a GPU allocation before running full Chákṣu segmentation training.",
        }

    if min_vram >= 24.0:
        bs = 16
    elif min_vram >= 12.0:
        bs = 8
    else:
        bs = 4

    return {
        "device_mode": "single_gpu_cuda",
        "gpus": 1,
        "image_size": 256,
        "batch_size": bs,
        "num_workers": workers,
        "use_amp": True,
        "note": (
            "Conservative single-GPU starting point derived from detected VRAM/CPUs. "
            "Run a short 1-2 epoch benchmark on your allocated node before finalizing hyperparameters."
        ),
    }


def atomic_torch_save(payload: Any, target_path: Path) -> None:
    """Atomically write a PyTorch checkpoint via temp file + fsync + os.replace so signals never corrupt checkpoints."""
    import torch  # type: ignore

    target_path = Path(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.tmp.{os.getpid()}")
    try:
        with tmp_path.open("wb") as fh:
            torch.save(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass
        raise
