"""
OcuLens AI v3.2 — Scalable Near-Duplicate Detection (Multi-Index Hashing) & Integrity Audit.

Replaces O(N^2) all-pairs search with exact Multi-Index Hashing (MIH):
  - Splits each 64-bit perceptual hash into m = max_hamming + 1 disjoint bit blocks.
  - By the Pigeonhole Principle, any two hashes with Hamming distance <= max_hamming
    MUST share at least one identical block -> zero false negatives, sub-quadratic runtime.
  - Verifies candidate pairs with exact 64-bit XOR popcount (`(a ^ b).bit_count()`).
  - Builds connected-component clusters preserving image IDs and archive provenance.

Note: Perceptual similarity flags candidates for review; it NEVER proves patient identity.
"""

from __future__ import annotations

import hashlib
import time
import tracemalloc
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image


def compute_sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash64_rgb(rgb: np.ndarray) -> int:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(val)
    return bits


def hamming_distance64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def compute_basic_image_quality(rgb: np.ndarray) -> Dict[str, float]:
    """Heuristic optical diagnostics (distinct from a trained RIQA model)."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    fg = gray[gray > 10]
    if fg.size == 0:
        return {"laplacian_var": 0.0, "fg_mean_luma": 0.0, "fg_fraction": 0.0}
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return {
        "laplacian_var": round(lap_var, 2),
        "fg_mean_luma": round(float(fg.mean()), 2),
        "fg_fraction": round(float(fg.size / gray.size), 4),
    }


def _mih_block_specs(max_hamming: int, n_bits: int = 64) -> List[Tuple[int, int]]:
    """Return (bit_shift, bit_mask) for m = max_hamming + 1 disjoint blocks covering n_bits."""
    if max_hamming < 0 or max_hamming >= n_bits:
        raise ValueError(f"max_hamming must be in [0, {n_bits - 1}], got {max_hamming}")
    m = max_hamming + 1
    base = n_bits // m
    rem = n_bits % m
    specs: List[Tuple[int, int]] = []
    shift = 0
    for b in range(m):
        width = base + (1 if b < rem else 0)
        mask = (1 << width) - 1
        specs.append((shift, mask))
        shift += width
    return specs


def find_near_duplicate_clusters_with_stats(
    hashes: Dict[str, int],
    max_hamming: int = 4,
) -> Tuple[List[List[str]], Dict[str, Any]]:
    """
    Exact Multi-Index Hashing (MIH) near-duplicate clustering for 64-bit hashes.
    Returns (clusters, benchmark_stats).
    """
    t0 = time.perf_counter()
    by_hash: Dict[int, List[str]] = defaultdict(list)
    for img_id, h in hashes.items():
        by_hash[int(h)].append(img_id)

    unique_hashes = list(by_hash.keys())
    n_unique = len(unique_hashes)
    parent = list(range(n_unique))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    candidate_pairs_checked = 0
    verified_matches = 0

    if max_hamming > 0 and n_unique > 1:
        specs = _mih_block_specs(max_hamming, n_bits=64)
        tables: List[Dict[int, List[int]]] = [defaultdict(list) for _ in specs]

        for idx, h in enumerate(unique_hashes):
            seen_neighbors = set()
            for b_idx, (shift, mask) in enumerate(specs):
                key = (h >> shift) & mask
                bucket = tables[b_idx][key]
                for other_idx in bucket:
                    if other_idx in seen_neighbors:
                        continue
                    seen_neighbors.add(other_idx)
                    candidate_pairs_checked += 1
                    if (h ^ unique_hashes[other_idx]).bit_count() <= max_hamming:
                        verified_matches += 1
                        union(idx, other_idx)
                bucket.append(idx)

    clusters_by_root: Dict[int, List[str]] = defaultdict(list)
    for idx, h in enumerate(unique_hashes):
        clusters_by_root[find(idx)].extend(by_hash[h])

    clusters = [sorted(members) for members in clusters_by_root.values() if len(members) > 1]
    elapsed = time.perf_counter() - t0
    stats = {
        "method": "multi_index_hashing_exact",
        "max_hamming": max_hamming,
        "total_images": len(hashes),
        "unique_hashes": n_unique,
        "exact_hash_collisions": len(hashes) - n_unique,
        "candidate_pairs_checked": candidate_pairs_checked,
        "verified_hash_matches": verified_matches,
        "cluster_count": len(clusters),
        "runtime_sec": round(elapsed, 4),
        "scalability_note": (
            "MIH is exact and fast for max_hamming <= 6 (block width >= 9 bits). "
            "At max_hamming >= 8, block width shrinks <= 7 bits and bucket collisions increase rapidly."
        ),
    }
    return clusters, stats


def find_near_duplicate_clusters(hashes: Dict[str, int], max_hamming: int = 4) -> List[List[str]]:
    """Backward-compatible wrapper returning connected-component near-duplicate clusters."""
    clusters, _ = find_near_duplicate_clusters_with_stats(hashes, max_hamming=max_hamming)
    return clusters


def benchmark_near_duplicate_100k(n_hashes: int = 100_000, max_hamming: int = 4, seed: int = 42) -> Dict[str, Any]:
    """Benchmark MIH on N synthetic 64-bit hashes including planted near-duplicates."""
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, np.uint64(1 << 63), size=n_hashes, dtype=np.uint64)
    # Plant 50 exact duplicates and 50 near-duplicates (1 to max_hamming bit flips)
    for i in range(50):
        raw[n_hashes - 100 + i] = raw[i]
    for i in range(50):
        flip_mask = np.uint64(0)
        for bit in rng.choice(64, size=min(max_hamming, 3), replace=False):
            flip_mask |= np.uint64(1) << np.uint64(int(bit))
        raw[n_hashes - 50 + i] = raw[100 + i] ^ flip_mask

    hashes = {f"SYNTH_{i:06d}": int(raw[i]) for i in range(n_hashes)}
    tracemalloc.start()
    _, stats = find_near_duplicate_clusters_with_stats(hashes, max_hamming=max_hamming)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    stats["peak_memory_mb"] = round(peak_bytes / (1024 ** 2), 2)
    return stats


def build_duplicate_cluster_manifest(
    df: pd.DataFrame,
    image_id_col: str = "image_id",
    dhash_col: str = "dhash64",
    source_col: str = "source_archive",
    max_hamming: int = 4,
) -> Dict[str, Any]:
    hashes: Dict[str, int] = {}
    provenance: Dict[str, str] = {}
    for row in df.itertuples(index=False):
        img_id = str(getattr(row, image_id_col))
        dh_raw = str(getattr(row, dhash_col, "") or "").strip()
        if not dh_raw:
            continue
        hashes[img_id] = int(dh_raw, 16) if len(dh_raw) == 16 else int(dh_raw)
        provenance[img_id] = str(getattr(row, source_col, "")) if hasattr(row, source_col) else ""

    clusters, stats = find_near_duplicate_clusters_with_stats(hashes, max_hamming=max_hamming)
    records = [
        {
            "cluster_id": f"dup_cluster_{idx:05d}",
            "size": len(members),
            "members": [{"image_id": m, "source_archive": provenance.get(m, "")} for m in members],
            "review_note": "Visually similar dHash candidates; NOT proof of same patient.",
        }
        for idx, members in enumerate(clusters, start=1)
    ]
    return {
        "max_hamming": max_hamming,
        "images_hashed": len(hashes),
        "cluster_count": len(records),
        "indexing_stats": stats,
        "clusters": records,
    }


def audit_cross_partition_duplicates(
    df: pd.DataFrame,
    image_id_col: str = "image_id",
    dhash_col: str = "dhash64",
    split_col: str = "split",
    max_hamming: int = 4,
) -> Dict[str, Any]:
    manifest = build_duplicate_cluster_manifest(
        df, image_id_col=image_id_col, dhash_col=dhash_col, max_hamming=max_hamming
    )
    id_to_split = dict(zip(df[image_id_col].astype(str), df[split_col].astype(str)))
    cross_leaks = []
    for c in manifest["clusters"]:
        splits = sorted({id_to_split.get(m["image_id"], "unknown") for m in c["members"]})
        if len(splits) > 1:
            cross_leaks.append({"cluster_id": c["cluster_id"], "splits": splits, "members": c["members"]})
    return {
        "max_hamming": max_hamming,
        "total_clusters": manifest["cluster_count"],
        "cross_partition_leak_count": len(cross_leaks),
        "cross_partition_leaks": cross_leaks,
        "clean": len(cross_leaks) == 0,
    }


def verify_image_file(path: Path) -> Tuple[bool, str]:
    try:
        with Image.open(path) as im:
            im.verify()
        return True, "ok"
    except Exception as exc:
        return False, str(exc)
