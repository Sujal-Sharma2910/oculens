"""
OcuLens AI v3.3.8 — Anatomical Optic Disc / Optic Cup Segmentation Dataset & Metrics.

Supports both:
  1. Extracted file-path manifests (`image_path`, `od_mask_path`, `oc_mask_path`, `split`).
  2. Archive-backed ZIP streaming manifests (`image_archive`, `image_member`,
     `od_mask_archive`, `od_mask_member`, `oc_mask_archive`, `oc_mask_member`, `split`)
     that stream individual members directly from read-only ZIP archives (e.g., official
     Chákṣu Train.zip / Test.zip) without full extraction, using process-local ZipFile
     handles safe across forked PyTorch DataLoader workers.
"""

from __future__ import annotations

import os
import zipfile
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

from src.data.preprocessing import PreprocessConfig, preprocess_fundus_rgb, to_model_tensor_np

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:
    torch = None
    Dataset = object  # type: ignore


REQUIRED_SEGMENTATION_FILE_COLUMNS = ("image_path", "od_mask_path", "oc_mask_path", "split")
REQUIRED_SEGMENTATION_ARCHIVE_COLUMNS = (
    "image_archive",
    "image_member",
    "od_mask_archive",
    "od_mask_member",
    "oc_mask_archive",
    "oc_mask_member",
    "split",
)
# Backwards-compatible alias
REQUIRED_SEGMENTATION_COLUMNS = REQUIRED_SEGMENTATION_FILE_COLUMNS


def detect_segmentation_manifest_mode(df: pd.DataFrame) -> str:
    """Return 'archive' if ZIP-backed columns are present, else 'file'."""
    cols = set(df.columns)
    if set(REQUIRED_SEGMENTATION_ARCHIVE_COLUMNS).issubset(cols):
        return "archive"
    if set(REQUIRED_SEGMENTATION_FILE_COLUMNS).issubset(cols):
        return "file"
    missing_file = [c for c in REQUIRED_SEGMENTATION_FILE_COLUMNS if c not in cols]
    missing_arch = [c for c in REQUIRED_SEGMENTATION_ARCHIVE_COLUMNS if c not in cols]
    raise ValueError(
        f"Segmentation manifest missing required columns. "
        f"File-mode missing={missing_file}; archive-mode missing={missing_arch}."
    )


def compute_dice_iou(pred_mask: np.ndarray, true_mask: np.ndarray, eps: float = 1e-6) -> Dict[str, float]:
    """Compute binary Dice coefficient, IoU, precision, and recall."""
    p = (np.asarray(pred_mask) > 0).astype(np.float64)
    t = (np.asarray(true_mask) > 0).astype(np.float64)
    tp = float(np.sum(p * t))
    fp = float(np.sum(p * (1.0 - t)))
    fn = float(np.sum((1.0 - p) * t))
    union = float(np.sum((p + t) > 0))
    dice = (2.0 * tp + eps) / (float(p.sum() + t.sum()) + eps)
    iou = (tp + eps) / (union + eps)
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    return {
        "dice": round(dice, 5),
        "iou": round(iou, 5),
        "precision": round(precision, 5),
        "recall": round(recall, 5),
    }


class _WorkerSafeZipCache:
    """
    Process-local ZipFile handle cache.
    Tracks os.getpid() so forked PyTorch DataLoader workers never share a parent ZipFile handle.
    """

    def __init__(self) -> None:
        self._pid: int = os.getpid()
        self._handles: Dict[str, zipfile.ZipFile] = {}

    def _reset_if_forked(self) -> None:
        cur_pid = os.getpid()
        if cur_pid != self._pid:
            # Do NOT close parent's fd in child; drop references and start fresh
            self._handles = {}
            self._pid = cur_pid

    def read_member(self, archive_path: Path, member: str) -> bytes:
        self._reset_if_forked()
        key = str(archive_path.resolve())
        zf = self._handles.get(key)
        if zf is None:
            if not archive_path.is_file():
                raise FileNotFoundError(f"Missing ZIP archive: {archive_path}")
            zf = zipfile.ZipFile(archive_path, "r")
            self._handles[key] = zf
        try:
            return zf.read(member)
        except KeyError as exc:
            raise FileNotFoundError(f"Missing member '{member}' inside archive '{archive_path}'") from exc

    def close(self) -> None:
        for zf in self._handles.values():
            try:
                zf.close()
            except Exception:
                pass
        self._handles.clear()

    def __getstate__(self) -> Dict[str, object]:
        # Never pickle open ZipFile handles across multiprocessing boundaries
        return {}

    def __setstate__(self, _state: Dict[str, object]) -> None:
        self._pid = os.getpid()
        self._handles = {}

    def __del__(self) -> None:
        self.close()


def _resolve_seg_path(raw: object, base_dir: Optional[Path]) -> Path:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        raise ValueError("Segmentation manifest contains a null/NaN file path (refusing to drop malformed record).")
    s = str(raw).strip()
    if not s or s.lower() == "nan":
        raise ValueError("Segmentation manifest contains an empty file path (refusing to drop malformed record).")
    p = Path(s)
    return p if (p.is_absolute() or base_dir is None) else (Path(base_dir) / p)


def _decode_color_bytes(raw: bytes, label: str) -> np.ndarray:
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Failed to decode fundus image from bytes: {label}")
    return bgr


def _decode_mask_bytes(raw: bytes, label: str) -> np.ndarray:
    arr = np.frombuffer(raw, dtype=np.uint8)
    mask = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Failed to decode anatomical mask from bytes: {label}")
    return mask


class ODOCSegmentationDataset(Dataset):  # type: ignore[misc]
    """Lazy-loading dataset returning image tensor and 2-channel [OD, OC] binary mask tensor (file or ZIP-backed)."""

    def __init__(
        self,
        df: pd.DataFrame,
        image_col: str = "image_path",
        od_mask_col: str = "od_mask_path",
        oc_mask_col: str = "oc_mask_path",
        image_size: int = 256,
        base_dir: Optional[Path] = None,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.image_col = image_col
        self.od_mask_col = od_mask_col
        self.oc_mask_col = oc_mask_col
        self.image_size = int(image_size)
        self.base_dir = Path(base_dir) if base_dir is not None else None
        self.pp_cfg = PreprocessConfig(image_size=self.image_size, crop_fov=False, normalize_imagenet=True)
        self.archive_mode = set(REQUIRED_SEGMENTATION_ARCHIVE_COLUMNS[:-1]).issubset(set(self.df.columns))
        self._zip_cache = _WorkerSafeZipCache()

    def __len__(self) -> int:
        return len(self.df)

    def close(self) -> None:
        self._zip_cache.close()

    def _resolve_path(self, raw: str) -> Path:
        p = Path(str(raw))
        return p if (p.is_absolute() or self.base_dir is None) else (self.base_dir / p)

    def _resize_binary_mask(self, mask: np.ndarray) -> np.ndarray:
        resized = cv2.resize(mask, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)
        return (resized > 127).astype(np.float32)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        row = self.df.iloc[idx]
        if self.archive_mode:
            img_arc = self._resolve_path(str(row["image_archive"]))
            img_mem = str(row["image_member"])
            bgr = _decode_color_bytes(self._zip_cache.read_member(img_arc, img_mem), f"{img_arc.name}::{img_mem}")

            od_arc = self._resolve_path(str(row["od_mask_archive"]))
            od_mem = str(row["od_mask_member"])
            od_raw = _decode_mask_bytes(self._zip_cache.read_member(od_arc, od_mem), f"{od_arc.name}::{od_mem}")

            oc_arc = self._resolve_path(str(row["oc_mask_archive"]))
            oc_mem = str(row["oc_mask_member"])
            oc_raw = _decode_mask_bytes(self._zip_cache.read_member(oc_arc, oc_mem), f"{oc_arc.name}::{oc_mem}")
            sample_ref = f"{row['image_archive']}::{img_mem}"
        else:
            img_p = self._resolve_path(str(row[self.image_col]))
            bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"Missing fundus image: {img_p}")
            od_p = self._resolve_path(str(row[self.od_mask_col]))
            od_raw = cv2.imread(str(od_p), cv2.IMREAD_GRAYSCALE)
            if od_raw is None:
                raise FileNotFoundError(f"Missing anatomical mask: {od_p}")
            oc_p = self._resolve_path(str(row[self.oc_mask_col]))
            oc_raw = cv2.imread(str(oc_p), cv2.IMREAD_GRAYSCALE)
            if oc_raw is None:
                raise FileNotFoundError(f"Missing anatomical mask: {oc_p}")
            sample_ref = str(row[self.image_col])

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = preprocess_fundus_rgb(rgb, self.pp_cfg)
        chw = to_model_tensor_np(rgb, normalize_imagenet=True)
        masks = np.stack([self._resize_binary_mask(od_raw), self._resize_binary_mask(oc_raw)], axis=0)

        return {
            "image": torch.from_numpy(chw) if torch is not None else chw,
            "mask": torch.from_numpy(masks) if torch is not None else masks,
            "image_path": sample_ref,
        }


def validate_segmentation_manifest(
    df: pd.DataFrame,
    base_dir: Optional[Path] = None,
    verify_sample_decode: bool = True,
    max_decode_checks: int = 5,
    require_train_val: bool = True,
) -> Dict[str, object]:
    """
    Strictly validate a file-backed or archive-backed segmentation manifest DataFrame
    without silently dropping malformed rows and without extracting ZIP archives.
    """
    if len(df) == 0:
        raise ValueError("Segmentation manifest is empty.")
    mode = detect_segmentation_manifest_mode(df)

    splits = df["split"].astype(str).str.strip().str.lower()
    if (df["split"].isna() | (splits == "") | (splits == "nan")).any():
        raise ValueError("Segmentation manifest contains null/empty split values (refusing to drop malformed record).")

    n_train = int((splits == "train").sum())
    n_val = int((splits == "val").sum())
    n_test = int((splits == "test").sum())
    if require_train_val:
        if n_train == 0:
            raise ValueError("Segmentation manifest has an empty 'train' partition.")
        if n_val == 0:
            raise ValueError("Segmentation manifest has an empty 'val' partition.")

    resolved_rows = []
    if mode == "archive":
        archive_members_cache: Dict[str, set] = {}
        for row_idx, row in df.iterrows():
            img_arc = _resolve_seg_path(row["image_archive"], base_dir)
            od_arc = _resolve_seg_path(row["od_mask_archive"], base_dir)
            oc_arc = _resolve_seg_path(row["oc_mask_archive"], base_dir)
            img_mem = str(row["image_member"]).strip()
            od_mem = str(row["od_mask_member"]).strip()
            oc_mem = str(row["oc_mask_member"]).strip()
            if any(pd.isna(row[c]) or not str(row[c]).strip() or str(row[c]).strip().lower() == "nan"
                   for c in ("image_member", "od_mask_member", "oc_mask_member")):
                raise ValueError(f"Segmentation manifest row {row_idx} has empty archive member name.")

            for label, arc_p, mem in (
                ("image", img_arc, img_mem),
                ("od_mask", od_arc, od_mem),
                ("oc_mask", oc_arc, oc_mem),
            ):
                if not arc_p.is_file():
                    raise FileNotFoundError(f"Segmentation manifest row {row_idx} references missing {label} archive: {arc_p}")
                akey = str(arc_p.resolve())
                if akey not in archive_members_cache:
                    with zipfile.ZipFile(arc_p, "r") as zf:
                        archive_members_cache[akey] = set(zf.namelist())
                if mem not in archive_members_cache[akey]:
                    raise FileNotFoundError(
                        f"Segmentation manifest row {row_idx} references missing {label} member '{mem}' in {arc_p.name}"
                    )
            resolved_rows.append((row_idx, str(splits.loc[row_idx]), (img_arc, img_mem), (od_arc, od_mem), (oc_arc, oc_mem)))
    else:
        for row_idx, row in df.iterrows():
            img_p = _resolve_seg_path(row["image_path"], base_dir)
            od_p = _resolve_seg_path(row["od_mask_path"], base_dir)
            oc_p = _resolve_seg_path(row["oc_mask_path"], base_dir)
            for label, path in (("image_path", img_p), ("od_mask_path", od_p), ("oc_mask_path", oc_p)):
                if not path.is_file():
                    raise FileNotFoundError(
                        f"Segmentation manifest row {row_idx} references missing {label}: {path}"
                    )
            resolved_rows.append((row_idx, str(splits.loc[row_idx]), img_p, od_p, oc_p))

    decoded_samples = 0
    sample_image_shape = None
    sample_mask_shape = None
    if verify_sample_decode:
        train_items = [r for r in resolved_rows if r[1] == "train"]
        val_items = [r for r in resolved_rows if r[1] == "val"]
        to_check = []
        if train_items:
            to_check.append(train_items[0])
        if val_items:
            to_check.append(val_items[0])
        for item in resolved_rows:
            if len(to_check) >= max_decode_checks:
                break
            if item not in to_check:
                to_check.append(item)

        zcache = _WorkerSafeZipCache()
        try:
            for row_idx, _sp, img_ref, od_ref, oc_ref in to_check:
                if mode == "archive":
                    img = _decode_color_bytes(zcache.read_member(img_ref[0], img_ref[1]), f"row {row_idx} image")
                    od = _decode_mask_bytes(zcache.read_member(od_ref[0], od_ref[1]), f"row {row_idx} od_mask")
                    oc = _decode_mask_bytes(zcache.read_member(oc_ref[0], oc_ref[1]), f"row {row_idx} oc_mask")
                else:
                    img = cv2.imread(str(img_ref), cv2.IMREAD_COLOR)
                    if img is None:
                        raise ValueError(f"Failed to decode fundus image at row {row_idx}: {img_ref}")
                    od = cv2.imread(str(od_ref), cv2.IMREAD_GRAYSCALE)
                    if od is None:
                        raise ValueError(f"Failed to decode OD mask at row {row_idx}: {od_ref}")
                    oc = cv2.imread(str(oc_ref), cv2.IMREAD_GRAYSCALE)
                    if oc is None:
                        raise ValueError(f"Failed to decode OC mask at row {row_idx}: {oc_ref}")
                if od.shape[:2] != img.shape[:2]:
                    raise ValueError(
                        f"Image/OD mask dimension mismatch at row {row_idx}: image={img.shape[:2]} vs od_mask={od.shape[:2]}"
                    )
                if oc.shape[:2] != img.shape[:2]:
                    raise ValueError(
                        f"Image/OC mask dimension mismatch at row {row_idx}: image={img.shape[:2]} vs oc_mask={oc.shape[:2]}"
                    )
                if sample_image_shape is None:
                    sample_image_shape = list(img.shape)
                    sample_mask_shape = [2, int(od.shape[0]), int(od.shape[1])]
                decoded_samples += 1
        finally:
            zcache.close()

    return {
        "manifest_mode": mode,
        "n_rows": int(len(df)),
        "split_counts": {"train": n_train, "val": n_val, "test": n_test},
        "all_paths_verified": True,
        "decoded_samples_checked": decoded_samples,
        "sample_image_shape": sample_image_shape,
        "sample_mask_shape": sample_mask_shape,
    }
