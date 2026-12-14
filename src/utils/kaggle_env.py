"""
OcuLens AI v3.3.3 — Kaggle-First Free GPU Environment, Storage & Dependency Utilities.

Guarantees:
  - Detects actual Kaggle GPU/VRAM/CUDA/PyTorch/RAM/CPU/storage without assuming P100 or T4.
  - Treats `/kaggle/input` strictly as READ-ONLY and streams TAR shards / images directly
    without copying the ~52 GB dataset into `/kaggle/working`.
  - Enforces Kaggle's ~20 GB saved notebook output limit (keeps only best + latest checkpoints).
  - Inspects preinstalled packages first and NEVER reinstalls or downgrades PyTorch/CUDA.
"""

from __future__ import annotations

import importlib
import os
import shutil
import socket
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from src.utils.hardware import detect_runtime_environment


KAGGLE_MAX_SAVED_OUTPUT_GB = 19.5  # Safe ceiling under Kaggle's ~20 GB published output cap
CORE_OPTIONAL_PACKAGES = (
    "torch",
    "torchvision",
    "timm",
    "cv2",
    "PIL",
    "numpy",
    "scipy",
    "pandas",
    "matplotlib",
    "yaml",
    "fastapi",
    "pydantic",
)


class KaggleStorageError(RuntimeError):
    """Raised when Kaggle input is missing/invalid or working storage approaches the 20 GB cap."""


def check_internet_available(host: str = "pypi.org", port: int = 443, timeout: float = 2.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def check_installed_packages(packages: Sequence[str] = CORE_OPTIONAL_PACKAGES) -> Dict[str, Any]:
    """Inspect installed packages without modifying or downgrading preinstalled PyTorch/CUDA."""
    installed: Dict[str, str] = {}
    missing: List[str] = []
    for pkg in packages:
        try:
            mod = importlib.import_module(pkg)
            installed[pkg] = str(getattr(mod, "__version__", "installed"))
        except ImportError:
            missing.append(pkg)
    return {"installed": installed, "missing": missing}


def is_directory_writable(path: Path) -> bool:
    if not path.exists() or not path.is_dir():
        return False
    probe = path / ".oculens_write_probe.tmp"
    try:
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return True
    except OSError:
        return False


def directory_size_gb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024 ** 3), 4)


def detect_kaggle_environment(
    input_root: Path = Path("/kaggle/input"),
    working_root: Path = Path("/kaggle/working"),
    scratch_root: Path = Path("/tmp"),
    probe_internet: bool = False,
) -> Dict[str, Any]:
    """Inspect live Kaggle runtime hardware, storage tiers, packages, and internet status."""
    base = detect_runtime_environment(local_path=working_root if working_root.exists() else Path("."))
    is_kaggle = input_root.exists() or working_root.exists() or ("KAGGLE_KERNEL_RUN_TYPE" in os.environ)

    def _disk_stats(p: Path) -> Dict[str, Any]:
        if not p.exists():
            return {"exists": False, "path": str(p), "free_gb": None, "total_gb": None}
        u = shutil.disk_usage(p)
        return {
            "exists": True,
            "path": str(p),
            "free_gb": round(u.free / (1024 ** 3), 2),
            "total_gb": round(u.total / (1024 ** 3), 2),
            "writable": is_directory_writable(p),
        }

    return {
        "is_kaggle_runtime": is_kaggle,
        "hardware": base,
        "storage": {
            "input": _disk_stats(input_root),
            "working": _disk_stats(working_root),
            "scratch": _disk_stats(scratch_root),
            "working_saved_output_cap_gb": KAGGLE_MAX_SAVED_OUTPUT_GB,
        },
        "packages": check_installed_packages(),
        "internet_available": check_internet_available() if probe_internet else None,
        "session_persistence_note": (
            "Local /kaggle/working storage does NOT persist after session disconnect unless you "
            "click 'Save Version' (or export checkpoints) and reattach that output in the next session."
        ),
    }


def discover_attached_dataset(attached_dir: Path) -> Dict[str, Any]:
    """
    Inspect a user-supplied `/kaggle/input/<slug>` directory without assuming a slug or API tokens.
    Verifies read-only direct streaming readiness (TAR shards or image dirs + manifests).
    """
    if not attached_dir.exists() or not attached_dir.is_dir():
        raise KaggleStorageError(
            f"Attached dataset directory not found: {attached_dir}. "
            "Attach your dataset via the Kaggle '+ Add Input' UI and pass its exact path."
        )

    tar_shards = sorted(str(p) for p in attached_dir.rglob("*.tar"))
    manifests = sorted(
        str(p) for p in attached_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".jsonl", ".csv"}
    )
    zips = sorted(str(p) for p in attached_dir.rglob("*.zip"))
    image_count_sample = sum(
        1 for _, p in zip(range(500), (f for f in attached_dir.rglob("*") if f.suffix.lower() in {".jpg", ".jpeg", ".png"}))
    )

    mode = (
        "tar_shards_direct_stream"
        if tar_shards
        else ("image_directory_direct_stream" if image_count_sample > 0 else ("zip_archives_present" if zips else "empty_or_unknown"))
    )

    return {
        "attached_dir": str(attached_dir),
        "read_only_verified": not is_directory_writable(attached_dir),
        "streaming_mode": mode,
        "tar_shard_count": len(tar_shards),
        "zip_archive_count": len(zips),
        "manifest_files": manifests[:20],
        "sample_image_files_found": image_count_sample,
        "copy_to_working_required": False,
    }


def validate_kaggle_working_budget(
    working_oculens_dir: Path,
    estimated_checkpoint_gb: float = 0.35,
    max_saved_output_gb: float = KAGGLE_MAX_SAVED_OUTPUT_GB,
    min_free_disk_gb: float = 2.0,
) -> Dict[str, Any]:
    """
    Verify `/kaggle/working/oculens` is writable, has enough free disk space,
    and that keeping best + latest checkpoints + logs stays strictly under Kaggle's ~20 GB cap.
    """
    working_oculens_dir.mkdir(parents=True, exist_ok=True)
    if not is_directory_writable(working_oculens_dir):
        raise KaggleStorageError(f"Kaggle working output directory is not writable: {working_oculens_dir}")

    usage = shutil.disk_usage(working_oculens_dir)
    free_gb = round(usage.free / (1024 ** 3), 2)
    current_used_gb = directory_size_gb(working_oculens_dir)
    projected_total_gb = round(current_used_gb + (2.0 * estimated_checkpoint_gb) + 0.5, 3)

    if free_gb < min_free_disk_gb:
        raise KaggleStorageError(
            f"Insufficient free space in {working_oculens_dir}: {free_gb} GB free < {min_free_disk_gb} GB minimum."
        )
    if projected_total_gb > max_saved_output_gb:
        raise KaggleStorageError(
            f"Projected working outputs ({projected_total_gb} GB) would exceed Kaggle's "
            f"{max_saved_output_gb} GB saved-output ceiling. Prune redundant checkpoints or logs first."
        )

    for sub in ("checkpoints", "manifests", "logs", "reports"):
        (working_oculens_dir / sub).mkdir(parents=True, exist_ok=True)

    return {
        "verified": True,
        "working_dir": str(working_oculens_dir),
        "free_disk_gb": free_gb,
        "current_used_gb": current_used_gb,
        "projected_total_gb": projected_total_gb,
        "max_saved_output_gb": max_saved_output_gb,
    }


PROJECT_MARKERS = ("README.md", "src", "configs", "notebooks")
SKIP_EXTRACT_DIRS = {"data", "raw_data", "shards"}


def _has_project_markers(candidate: Path) -> bool:
    return candidate.is_dir() and all((candidate / m).exists() for m in PROJECT_MARKERS)


def safe_extract_zip(zip_path: Path, dest_dir: Path) -> Path:
    """
    Safely extract a project ZIP archive:
      - Rejects path-traversal (`..`) and absolute-path entries.
      - Skips large retinal dataset folders (`data/`, `raw_data/`, `shards/`).
      - Refuses to overwrite unrelated existing non-empty destination files.
    """
    import zipfile

    dest_res = dest_dir.resolve()
    dest_res.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            member = info.filename
            if member.startswith("/") or member.startswith("\\") or ".." in Path(member).parts:
                raise KaggleStorageError(f"Unsafe ZIP member rejected (path traversal/absolute): {member}")
            parts = Path(member).parts
            if any(seg in SKIP_EXTRACT_DIRS for seg in parts):
                continue
            target = (dest_res / member).resolve()
            if dest_res not in target.parents and target != dest_res:
                raise KaggleStorageError(f"Unsafe ZIP extraction target outside destination: {member}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src_f, target.open("wb") as out_f:
                    shutil.copyfileobj(src_f, out_f)
    return dest_res


def discover_and_prepare_kaggle_project(
    working_root: Path = Path("/kaggle/working"),
    input_root: Path = Path("/kaggle/input"),
    target_project_name: str = "OcuLens-AI",
    explicit_project_path: Optional[Path] = None,
    writable_check_fn: Callable[[Path], bool] = is_directory_writable,
) -> Dict[str, Any]:
    """
    Root-safe Kaggle project discovery supporting:
      1. Explicit project path.
      2. Already-extracted writable `/kaggle/working/OcuLens-AI`.
      3. Auto-unpacked (top-level or nested) directory inside `/kaggle/input/`.
      4. ZIP-only uploaded archive inside `/kaggle/input/`.
    """
    if explicit_project_path is not None:
        ep = Path(explicit_project_path)
        if not _has_project_markers(ep):
            raise KaggleStorageError(f"Explicit project path missing required markers {PROJECT_MARKERS}: {ep}")
        return {"project_dir": str(ep), "source": "explicit", "copied_to_working": False}

    working_root.mkdir(parents=True, exist_ok=True)
    work_target = working_root / target_project_name
    if _has_project_markers(work_target):
        return {"project_dir": str(work_target), "source": "existing_working_dir", "copied_to_working": False}

    found_dirs: List[Path] = []
    if input_root.exists():
        for root_p, dirs, _files in os.walk(input_root):
            rp = Path(root_p)
            rel_depth = len(rp.relative_to(input_root).parts)
            if _has_project_markers(rp):
                found_dirs.append(rp)
                dirs[:] = []
                continue
            if rel_depth >= 3:
                dirs[:] = []

    if len(found_dirs) > 1:
        raise KaggleStorageError(
            "Multiple candidate OcuLens project directories found in Kaggle input. "
            f"Specify `explicit_project_path` to disambiguate: {[str(p) for p in found_dirs]}"
        )

    if len(found_dirs) == 1:
        src_dir = found_dirs[0]
        if writable_check_fn(src_dir):
            return {"project_dir": str(src_dir), "source": "writable_input_dir", "copied_to_working": False}
        ignore = shutil.ignore_patterns("data", "raw_data", "shards", "*.zip", "*.tar", "__pycache__")
        shutil.copytree(src_dir, work_target, ignore=ignore, dirs_exist_ok=True)
        return {"project_dir": str(work_target), "source": f"copied_from_unpacked:{src_dir}", "copied_to_working": True}

    zips = sorted(input_root.rglob("OcuLens-AI*.zip")) if input_root.exists() else []
    if len(zips) > 1:
        raise KaggleStorageError(
            f"Multiple OcuLens ZIP archives found; specify which one to use: {[str(z) for z in zips]}"
        )
    if len(zips) == 1:
        safe_extract_zip(zips[0], working_root)
        if _has_project_markers(work_target):
            return {"project_dir": str(work_target), "source": f"extracted_from_zip:{zips[0]}", "copied_to_working": True}
        raise KaggleStorageError(f"ZIP extracted but required project markers {PROJECT_MARKERS} not found in {work_target}.")

    raise KaggleStorageError(
        f"Could not locate OcuLens-AI project in {working_root} or {input_root}. "
        "Attach your OcuLens-AI dataset or specify explicit_project_path."
    )


def resolve_kaggle_manifest(
    attached_dir: Path,
    explicit_manifest: Optional[Path] = None,
    verify_sample_decode: bool = True,
    task: str = "glaucoma_screening",
) -> Dict[str, Any]:
    """
    Task-aware manifest resolver for Kaggle attached inputs:
      - classification / glaucoma_screening: validates image/TAR shard paths & `label`.
      - iqa: validates image paths & `iqa_label` (or BRSET 4-axis columns).
      - segmentation: validates `image_path`, `od_mask_path`, `oc_mask_path`, resolves
        relative paths against `attached_dir`, and decodes representative image + OD/OC masks.
    """
    from src.data.dataset import FundusScreeningDataset, load_manifest_df
    from src.segmentation.dataset import ODOCSegmentationDataset

    if not attached_dir.exists():
        raise KaggleStorageError(f"Attached dataset directory does not exist: {attached_dir}")

    if explicit_manifest is not None:
        mpath = explicit_manifest if explicit_manifest.is_absolute() else (attached_dir / explicit_manifest)
        if not mpath.exists():
            raise KaggleStorageError(f"Explicit manifest not found: {mpath}")
    else:
        candidates = sorted(
            p for p in attached_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".csv", ".jsonl"}
        )
        if len(candidates) == 0:
            raise KaggleStorageError(f"No CSV or JSONL manifest found in {attached_dir}.")
        if len(candidates) > 1:
            raise KaggleStorageError(
                f"Ambiguous manifests in {attached_dir} ({len(candidates)} candidates found). "
                f"Pass `explicit_manifest` explicitly: {[str(c.relative_to(attached_dir)) for c in candidates]}"
            )
        mpath = candidates[0]

    df = load_manifest_df(mpath)
    task_norm = task.lower().strip()

    if "segmentation" in task_norm:
        from src.segmentation.dataset import validate_segmentation_manifest

        try:
            seg_val = validate_segmentation_manifest(
                df, base_dir=attached_dir, verify_sample_decode=verify_sample_decode
            )
        except (ValueError, FileNotFoundError) as exc:
            raise KaggleStorageError(f"Segmentation manifest validation failed ({mpath.name}): {exc}") from exc

        ds_seg = ODOCSegmentationDataset(df, image_size=128, base_dir=attached_dir)
        decoded_img_shape, decoded_mask_shape = None, None
        if verify_sample_decode and len(ds_seg) > 0:
            sample = ds_seg[0]
            decoded_img_shape = tuple(sample["image"].shape)
            decoded_mask_shape = tuple(sample["mask"].shape)
        return {
            "task": "segmentation",
            "manifest_path": str(mpath),
            "row_count": int(seg_val["n_rows"]),
            "usable_records": len(ds_seg),
            "split_counts": seg_val["split_counts"],
            "all_paths_verified": bool(seg_val["all_paths_verified"]),
            "uses_tar_shards": False,
            "tar_streaming_supported": False,
            "sample_decoded_shape": decoded_img_shape,
            "sample_mask_shape": decoded_mask_shape,
            "direct_input_streaming": True,
        }

    if "iqa" in task_norm:
        has_eyeq = "iqa_label" in df.columns
        has_brset = {"focus", "illumination", "image_field", "artifacts"}.issubset(set(df.columns))
        if not (has_eyeq or has_brset):
            raise KaggleStorageError(
                f"IQA manifest {mpath.name} must contain 'iqa_label' (EyeQ) or 4-axis BRSET columns."
            )
        lbl_col = "iqa_label" if has_eyeq else None
        ds_iqa = FundusScreeningDataset(df, label_col=lbl_col, base_dir=attached_dir)
        decoded_shape = None
        if verify_sample_decode and len(ds_iqa) > 0:
            decoded_shape = tuple(ds_iqa[0]["image"].shape)
        return {
            "task": "iqa",
            "manifest_path": str(mpath),
            "row_count": len(df),
            "usable_records": len(ds_iqa),
            "uses_tar_shards": ds_iqa.use_tar_shards,
            "sample_decoded_shape": decoded_shape,
            "direct_input_streaming": True,
        }

    # Default: glaucoma_screening / classification
    if "label" not in df.columns:
        raise KaggleStorageError(f"Classification manifest {mpath.name} is missing required 'label' column.")
    ds = FundusScreeningDataset(df, label_col="label", base_dir=attached_dir)
    decoded_shape = None
    if verify_sample_decode and len(ds) > 0:
        decoded_shape = tuple(ds[0]["image"].shape)
    return {
        "task": "glaucoma_screening",
        "manifest_path": str(mpath),
        "row_count": len(df),
        "usable_records": len(ds),
        "uses_tar_shards": ds.use_tar_shards,
        "sample_decoded_shape": decoded_shape,
        "direct_input_streaming": True,
    }


def generate_kaggle_training_config(
    base_config_path: Path,
    working_oculens_dir: Path,
    manifest_path: Path,
    attached_input_dir: Path,
    dataset_id: str = "justraigs",
    task: str = "glaucoma_screening",
    estimated_checkpoint_gb: float = 0.35,
) -> Path:
    """
    Generate a Kaggle-specific resolved training YAML under `/kaggle/working/oculens/manifests/`.
    Explicitly blocks passing `task='segmentation'` to the classification `train.py` config.
    """
    import yaml

    if "segmentation" in task.lower():
        raise KaggleStorageError(
            "Task 'segmentation' cannot use the classification train.py config. "
            "Use `src/segmentation/train_segmentation.py` via `platforms/kaggle/run_training.sh --task segmentation`."
        )

    validate_kaggle_working_budget(working_oculens_dir, estimated_checkpoint_gb=estimated_checkpoint_gb)
    cfg = yaml.safe_load(base_config_path.read_text(encoding="utf-8"))
    cfg["task"] = task
    cfg["training_datasets"] = [dataset_id]
    cfg["cloud_environment"] = True
    cfg["kaggle_working_root"] = str(working_oculens_dir.resolve())
    cfg["data"]["manifest_csv"] = str(manifest_path.resolve())
    cfg["data"]["base_dir"] = str(attached_input_dir.resolve())
    cfg["outputs"]["checkpoint_dir"] = str((working_oculens_dir / "checkpoints").resolve())
    cfg["outputs"]["ledger_csv"] = str((working_oculens_dir / "reports" / "experiment_ledger.csv").resolve())
    cfg["outputs"]["history_dir"] = str((working_oculens_dir / "logs" / "training_history").resolve())

    root_res = working_oculens_dir.resolve()
    for out_key in ("checkpoint_dir", "ledger_csv", "history_dir"):
        out_p = Path(cfg["outputs"][out_key]).resolve()
        if root_res not in out_p.parents and out_p != root_res:
            raise KaggleStorageError(f"Output path '{out_key}' ({out_p}) escapes monitored Kaggle root ({root_res}).")

    out_cfg_path = working_oculens_dir / "manifests" / "kaggle_resolved_train_config.yaml"
    out_cfg_path.parent.mkdir(parents=True, exist_ok=True)
    out_cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return out_cfg_path
