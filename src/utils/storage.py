"""
OcuLens AI v3.3.2 — Portable Persistent Storage Verifier & Metadata-Driven Storage Estimator.

Works seamlessly across RunPod (Network Volume at /workspace/oculens) and Google Colab.
Never assumes a directory named `/workspace` is persistent — verifies actual mount
points (rejecting ephemeral container overlayfs/tmpfs for real training runs).
"""

from __future__ import annotations

import os
import shutil
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


EPHEMERAL_FS_TYPES = {"overlay", "overlayfs", "tmpfs", "ramfs", "aufs", "squashfs"}


class PersistentStorageError(RuntimeError):
    """Raised when persistent storage is missing, ephemeral, unwritable, or below capacity."""


@dataclass(frozen=True)
class PersistentLayout:
    root: Path
    data: Path
    checkpoints: Path
    logs: Path
    reports: Path
    manifests: Path
    cache: Path
    scratch: Path


def resolve_storage_layout(
    default_root: str = "/workspace/oculens",
    default_scratch: str = "/tmp/oculens_scratch",
    env: Optional[Dict[str, str]] = None,
) -> PersistentLayout:
    """Resolve configurable persistent and scratch paths from environment variables."""
    e = os.environ if env is None else env
    root = Path(e.get("OCULENS_PERSISTENT_ROOT", default_root))
    return PersistentLayout(
        root=root,
        data=Path(e.get("OCULENS_DATA_DIR", str(root / "data"))),
        checkpoints=Path(e.get("OCULENS_CHECKPOINTS_DIR", str(root / "checkpoints"))),
        logs=Path(e.get("OCULENS_LOGS_DIR", str(root / "logs"))),
        reports=Path(e.get("OCULENS_REPORTS_DIR", str(root / "reports"))),
        manifests=Path(e.get("OCULENS_MANIFESTS_DIR", str(root / "manifests"))),
        cache=Path(e.get("OCULENS_CACHE_DIR", str(root / "cache"))),
        scratch=Path(e.get("OCULENS_SCRATCH_DIR", default_scratch)),
    )


def parse_proc_mounts(mounts_text: str) -> List[Tuple[str, str, str]]:
    """Parse Linux `/proc/mounts` lines into `(device, mount_point, fs_type)` tuples."""
    entries: List[Tuple[str, str, str]] = []
    for line in mounts_text.splitlines():
        parts = line.split()
        if len(parts) >= 3:
            entries.append((parts[0], parts[1], parts[2].lower()))
    return entries


def detect_mount_for_path(target: Path, mounts: List[Tuple[str, str, str]]) -> Dict[str, Any]:
    """Find the longest-prefix mount entry governing `target` and classify persistence."""
    resolved = str(target.resolve()) if target.exists() else os.path.abspath(str(target))
    best: Optional[Tuple[str, str, str]] = None
    best_len = -1
    for dev, mp, fstype in mounts:
        if resolved == mp or resolved.startswith(mp.rstrip("/") + "/") or mp == "/":
            if len(mp) > best_len:
                best = (dev, mp, fstype)
                best_len = len(mp)

    if best is None:
        return {"mount_point": None, "device": None, "fs_type": "unknown", "is_persistent_mount": False}

    dev, mp, fstype = best
    # Root `/` overlayfs or tmpfs is container-ephemeral; a dedicated non-root mount (e.g., /workspace NFS/ext4/xfs) is persistent
    is_ephemeral = (fstype in EPHEMERAL_FS_TYPES) or (mp == "/" and fstype in {"overlay", "tmpfs"})
    is_persistent = (not is_ephemeral) and (mp != "/")
    return {
        "mount_point": mp,
        "device": dev,
        "fs_type": fstype,
        "is_persistent_mount": is_persistent,
    }


def verify_persistent_storage(
    layout: PersistentLayout,
    min_free_gb: float = 20.0,
    require_separate_mount: bool = True,
    mounts_override: Optional[List[Tuple[str, str, str]]] = None,
) -> Dict[str, Any]:
    """
    Verify persistent root exists, sits on a real persistent mount (not container overlayfs),
    has sufficient free capacity, and passes a write-read-delete sentinel test.
    Refuses to proceed for real training if checkpoints would land on temporary storage.
    """
    if not layout.root.exists():
        raise PersistentStorageError(f"Persistent storage root does not exist: {layout.root}")

    if mounts_override is not None:
        mounts = mounts_override
    else:
        proc_mounts = Path("/proc/mounts")
        mounts = parse_proc_mounts(proc_mounts.read_text(encoding="utf-8")) if proc_mounts.exists() else []

    mount_info = detect_mount_for_path(layout.root, mounts)
    if require_separate_mount and not mount_info["is_persistent_mount"]:
        raise PersistentStorageError(
            f"REFUSED: '{layout.root}' resolves to mount='{mount_info['mount_point']}' "
            f"(fs_type='{mount_info['fs_type']}'), which is ephemeral container storage, NOT a persistent Network Volume."
        )

    for p in (layout.data, layout.checkpoints, layout.logs, layout.reports, layout.manifests, layout.cache):
        p.mkdir(parents=True, exist_ok=True)

    usage = shutil.disk_usage(layout.root)
    free_gb = round(usage.free / (1024 ** 3), 2)
    total_gb = round(usage.total / (1024 ** 3), 2)
    if free_gb < min_free_gb:
        raise PersistentStorageError(
            f"Insufficient persistent disk capacity at {layout.root}: {free_gb} GB free < {min_free_gb} GB required."
        )

    # Sentinel write/read verification
    token = f"oculens-sentinel-{uuid.uuid4().hex}"
    sentinel = layout.checkpoints / ".oculens_persistence_test.tmp"
    sentinel.write_text(token, encoding="utf-8")
    read_back = sentinel.read_text(encoding="utf-8")
    sentinel.unlink()
    if read_back != token:
        raise PersistentStorageError(f"Sentinel read-back mismatch at {sentinel}")

    return {
        "verified": True,
        "root": str(layout.root),
        "mount_info": mount_info,
        "free_gb": free_gb,
        "total_gb": total_gb,
        "sentinel_verified": True,
        "layout": {k: str(v) for k, v in asdict(layout).items()},
    }


def estimate_dataset_storage_requirements(
    archive_size_gb: float,
    num_images: int,
    measured_kb_per_processed_image: float = 85.0,
    largest_single_archive_gb: float = 10.0,
    num_checkpoints: int = 6,
    checkpoint_gb_each: float = 0.35,
    safety_margin_ratio: float = 0.20,
    extraction_expansion_ratio: float = 2.0,
) -> Dict[str, Any]:
    """
    Metadata-driven storage estimator (never hardcodes 200 GB).
    Computes persistent vs sequential-scratch capacity with explicit safety margin.
    """
    est_extracted_gb = round(archive_size_gb * extraction_expansion_ratio, 2)
    shard_gb = round((num_images * measured_kb_per_processed_image) / (1024 ** 2), 2)
    manifest_gb = round((num_images * 600) / (1024 ** 3), 3)
    preprocess_cache_gb = round(shard_gb * 0.25, 2)
    temp_extract_gb = round(largest_single_archive_gb * (extraction_expansion_ratio + 0.2), 2)
    checkpoints_gb = round(num_checkpoints * checkpoint_gb_each, 2)

    persistent_raw_plus_shards = archive_size_gb + shard_gb + manifest_gb + preprocess_cache_gb + checkpoints_gb
    recommended_persistent_gb = round(persistent_raw_plus_shards * (1.0 + safety_margin_ratio), 2)
    recommended_scratch_gb = round(temp_extract_gb * (1.0 + safety_margin_ratio), 2)

    return {
        "original_archive_gb": round(archive_size_gb, 2),
        "estimated_full_extracted_gb": est_extracted_gb,
        "projected_tar_shards_gb": shard_gb,
        "projected_manifest_gb": manifest_gb,
        "preprocessing_cache_gb": preprocess_cache_gb,
        "temp_sequential_extraction_gb": temp_extract_gb,
        "checkpoints_gb": checkpoints_gb,
        "safety_margin_ratio": safety_margin_ratio,
        "recommended_persistent_volume_gb": recommended_persistent_gb,
        "recommended_local_scratch_gb": recommended_scratch_gb,
    }
