"""
OcuLens AI v3 — Direct TAR-Shard & Filesystem PyTorch Dataset Loader (Issue B).

Features:
  - Reads directly from `.tar` shards produced by Phase 1 using cached member
    byte offsets (`TarInfo.offset_data`, `TarInfo.size`) for O(1) lazy seeking.
  - 100% multiprocess `DataLoader` worker-safe (opens file handles lazily per PID).
  - Supports both TAR-shard manifests (`shard_path` + `shard_member`) and
    ordinary filesystem `image_path` manifests seamlessly.
  - Epoch-varying reproducible augmentation via `set_epoch(epoch)` so the same
    image never receives identical augmentations across epochs.
"""

from __future__ import annotations

import json
import os
import tarfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

from src.data.augmentations import AugmentationPolicy, apply_fundus_augmentation
from src.data.preprocessing import PreprocessConfig, preprocess_fundus_rgb, to_model_tensor_np

try:
    import torch
    from torch.utils.data import Dataset, WeightedRandomSampler
except ImportError:
    torch = None
    Dataset = object  # type: ignore
    WeightedRandomSampler = None


def load_manifest_df(manifest_path: Path) -> pd.DataFrame:
    """Load either a streaming JSONL manifest or a CSV manifest into a DataFrame."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")
    if manifest_path.suffix.lower() == ".jsonl":
        rows = []
        with manifest_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rows.append(json.loads(line))
        return pd.DataFrame(rows)
    return pd.read_csv(manifest_path)


class TarShardIndex:
    """Lazy per-worker byte-offset reader for TAR shards (zero full-RAM loading)."""

    def __init__(self, shard_paths: List[str]) -> None:
        self._offsets: Dict[Tuple[str, str], Tuple[int, int]] = {}
        self._pid: Optional[int] = None
        self._handles: Dict[str, Any] = {}

        for sp in sorted(set(shard_paths)):
            p = Path(sp)
            if not p.exists():
                raise FileNotFoundError(f"Missing TAR shard referenced in manifest: {sp}")
            with tarfile.open(p, "r") as tf:
                for m in tf.getmembers():
                    if m.isfile():
                        self._offsets[(sp, m.name)] = (m.offset_data, m.size)

    def _get_handle(self, shard_path: str):
        pid = os.getpid()
        if self._pid != pid:
            self.close()
            self._pid = pid
        if shard_path not in self._handles:
            self._handles[shard_path] = open(shard_path, "rb")
        return self._handles[shard_path]

    def read_bytes(self, shard_path: str, member_name: str) -> bytes:
        key = (shard_path, member_name)
        if key not in self._offsets:
            raise KeyError(f"Member '{member_name}' not found in TAR shard '{shard_path}'")
        offset, size = self._offsets[key]
        fh = self._get_handle(shard_path)
        fh.seek(offset)
        return fh.read(size)

    def close(self) -> None:
        for fh in self._handles.values():
            try:
                fh.close()
            except Exception:
                pass
        self._handles.clear()

    def __del__(self) -> None:
        self.close()


class FundusScreeningDataset(Dataset):  # type: ignore[misc]
    """Unified lazy-loading dataset supporting direct TAR shards AND filesystem paths."""

    def __init__(
        self,
        df: pd.DataFrame,
        image_col: str = "image_path",
        label_col: Optional[str] = "label",
        preprocess_cfg: Optional[PreprocessConfig] = None,
        aug_policy: Optional[AugmentationPolicy] = None,
        seed: int = 42,
        pre_cropped_in_shard: bool = True,
        base_dir: Optional[Path] = None,
    ) -> None:
        if "processing_status" in df.columns:
            df = df[df["processing_status"] == "ok"]
        self.df = df.reset_index(drop=True)
        self.image_col = image_col
        self.label_col = label_col
        self.preprocess_cfg = preprocess_cfg or PreprocessConfig()
        self.aug_policy = aug_policy
        self.seed = seed
        self.epoch = 0
        self.pre_cropped_in_shard = pre_cropped_in_shard

        self.base_dir = Path(base_dir) if base_dir is not None else None
        self.use_tar_shards = (
            "shard_path" in self.df.columns
            and "shard_member" in self.df.columns
            and len(self.df) > 0
            and bool(str(self.df.iloc[0]["shard_path"]).strip())
        )
        if self.use_tar_shards and self.base_dir is not None:
            resolved_shards = [
                str(Path(sp) if Path(sp).is_absolute() else (self.base_dir / sp))
                for sp in self.df["shard_path"].astype(str).tolist()
            ]
            self.df["shard_path"] = resolved_shards
        self._tar_index = (
            TarShardIndex(self.df["shard_path"].astype(str).tolist())
            if self.use_tar_shards
            else None
        )

    def set_epoch(self, epoch: int) -> None:
        """Advance epoch seed so augmentations vary reproducibly every epoch."""
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.df)

    def _load_rgb(self, row: pd.Series) -> np.ndarray:
        if self.use_tar_shards and self._tar_index is not None:
            raw = self._tar_index.read_bytes(str(row["shard_path"]), str(row["shard_member"]))
            arr = np.frombuffer(raw, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f"Corrupt image bytes in shard {row['shard_path']}::{row['shard_member']}")
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        raw_p = Path(str(row[self.image_col]))
        img_path = raw_p if (raw_p.is_absolute() or self.base_dir is None) else (self.base_dir / raw_p)
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read fundus image: {img_path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        rgb = self._load_rgb(row)
        cfg = self.preprocess_cfg
        if self.use_tar_shards and self.pre_cropped_in_shard:
            cfg = PreprocessConfig(
                image_size=cfg.image_size,
                crop_fov=False,
                apply_clahe=cfg.apply_clahe,
                clahe_clip_limit=cfg.clahe_clip_limit,
                clahe_tile_grid=cfg.clahe_tile_grid,
                normalize_imagenet=cfg.normalize_imagenet,
            )
        rgb = preprocess_fundus_rgb(rgb, cfg)

        if self.aug_policy is not None:
            rng = np.random.default_rng(self.seed + self.epoch * 1_000_003 + idx)
            rgb = apply_fundus_augmentation(rgb, self.aug_policy, rng)

        chw = to_model_tensor_np(rgb, normalize_imagenet=self.preprocess_cfg.normalize_imagenet)
        tensor = torch.from_numpy(chw) if torch is not None else chw

        image_id = str(row["image_id"]) if "image_id" in self.df.columns else str(row.get(self.image_col, idx))
        sample: Dict[str, Any] = {
            "image": tensor,
            "image_id": image_id,
            "source_archive": str(row.get("source_archive", "")),
            "index": idx,
        }
        if self.label_col and self.label_col in self.df.columns:
            label_val = float(row[self.label_col])
            sample["label"] = torch.tensor(label_val, dtype=torch.float32) if torch is not None else label_val
        return sample


def build_class_balanced_sampler(labels: np.ndarray):
    """Build a PyTorch WeightedRandomSampler (note: replacement sampling may repeat/skip examples)."""
    if WeightedRandomSampler is None or torch is None:
        raise RuntimeError("PyTorch is required for WeightedRandomSampler.")
    labels_int = np.asarray(labels, dtype=np.int64)
    class_counts = np.bincount(labels_int, minlength=2).astype(np.float64)
    class_weights = np.where(class_counts > 0, 1.0 / class_counts, 0.0)
    sample_weights = class_weights[labels_int]
    return WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights).double(),
        num_samples=len(labels_int),
        replacement=True,
    )
