"""
OcuLens AI v3.1 — Leakage-Proof Group Splitting, Pre/Post-Split Auditing & External Contamination Detection.

Canonical splitting module (`src/data/splits.py`).

Core guarantees & safety rules:
  1. One-to-many `(dataset_ns, eye_id) -> List[image_id]` mapping with explicit `same_eye_id` grouping.
  2. `fellow_eye_id` resolved against ALL matching images (never creating phantom Union-Find nodes).
  3. Sentinel/generic `patient_id` blacklist + `max_patient_group_size` guard to block mega-group collapse.
  4. Exact byte-identity grouping uses `original_sha256` across dataset namespaces within the internal cohort.
  5. Perceptual hashes (`dhash64`) are NEVER auto-merged; they are strictly reported as unmerged diagnostics.
  6. Unknown IDs in caller-supplied `duplicate_clusters` raise `GroupingValidationError` (never silently dropped).
  7. Transitive percolation across single or overlapping clusters raises `PercolationGuardError`.
  8. Pre-split grouping validation (`validate_leakage_groups`) is strictly separated from post-split leakage
     validation (`validate_post_split_leakage`).
  9. External test contamination (`detect_external_test_contamination`) is strictly separated from internal
     grouping and reports exact SHA-256 byte-identical overlap without claiming proof of zero visual duplication.
 10. `patient_disjoint_verified` is True ONLY when 100.0% of records carry valid, non-sentinel `patient_id`s.
"""

from __future__ import annotations

import hashlib
import math
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class GroupingValidationError(ValueError):
    """Raised when identifier integrity, cluster membership, or pre-split invariants fail."""


class PercolationGuardError(GroupingValidationError):
    """Raised when transitive merging causes a connected component to exceed dataset-informed bounds."""


class PostSplitLeakageError(RuntimeError):
    """Raised when post-split validation detects any cross-split entity or exact-SHA-256 leak."""


class ExternalContaminationError(RuntimeError):
    """Raised when exact byte-identical SHA-256 overlap is detected against an external test set."""


# ---------------------------------------------------------------------------
# Identifier Normalization & Strict Union-Find
# ---------------------------------------------------------------------------

INVALID_ID_TOKENS: Set[str] = {
    "",
    "-",
    "--",
    "nan",
    "none",
    "null",
    "na",
    "n/a",
    "unknown",
    "unk",
    "missing",
    "unassigned",
    "anonymous",
    "anon",
    "default",
    "placeholder",
    "tbd",
    "test",
    "patient",
    "0",
    "-1",
    "000",
    "0000",
}

IMAGE_EXTENSIONS: Set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _is_valid_id(val: Any) -> bool:
    """Return True iff `val` is a non-empty, non-NaN, non-sentinel identifier."""
    if val is None:
        return False
    if isinstance(val, float) and math.isnan(val):
        return False
    s = str(val).strip()
    if not s:
        return False
    return s.lower() not in INVALID_ID_TOKENS


def _is_present_raw(val: Any) -> bool:
    """Return True if a raw value is non-empty and non-NaN (even if it is a sentinel token)."""
    if val is None:
        return False
    if isinstance(val, float) and math.isnan(val):
        return False
    s = str(val).strip()
    return bool(s) and s.lower() not in {"nan", "none", "null"}


def _norm_id(val: Any) -> str:
    return str(val).strip()


def _infer_dataset_namespace(image_id: str, dataset_val: Any = None) -> str:
    if _is_valid_id(dataset_val):
        return _norm_id(dataset_val).lower()
    if "::" in image_id:
        prefix = image_id.split("::", 1)[0].strip().lower()
        if prefix:
            return prefix
    return "default"


class UnionFind:
    """Disjoint-set structure with optional strict mode (rejecting unknown/phantom nodes)."""

    def __init__(self, items: Iterable[str], strict: bool = False) -> None:
        self.strict = bool(strict)
        self.parent: Dict[str, str] = {}
        self.size: Dict[str, int] = {}
        for x in items:
            sx = str(x)
            self.parent[sx] = sx
            self.size[sx] = 1

    def __contains__(self, x: object) -> bool:
        return str(x) in self.parent

    def find(self, x: str) -> str:
        sx = str(x)
        if sx not in self.parent:
            if self.strict:
                raise GroupingValidationError(
                    f"Strict UnionFind refused unknown/phantom node '{sx}'. "
                    "All union endpoints must be registered image_ids."
                )
            self.parent[sx] = sx
            self.size[sx] = 1
        root = sx
        while self.parent[root] != root:
            root = self.parent[root]
        curr = sx
        while self.parent[curr] != root:
            nxt = self.parent[curr]
            self.parent[curr] = root
            curr = nxt
        return root

    def union(self, a: str, b: str) -> bool:
        """Union `a` and `b`; return True iff two distinct components were merged."""
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        # Deterministic union by size (tie-break lexicographically for reproducibility)
        if self.size[ra] < self.size[rb] or (self.size[ra] == self.size[rb] and rb < ra):
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        return True

    def component_size(self, x: str) -> int:
        return self.size[self.find(x)]


# ---------------------------------------------------------------------------
# Identifier Coverage Auditing
# ---------------------------------------------------------------------------

def inspect_identifier_coverage(
    df: pd.DataFrame,
    patient_id_col: Optional[str] = "patient_id",
    eye_id_col: Optional[str] = "eye_id",
    fellow_eye_col: Optional[str] = "fellow_eye_id",
    site_id_col: Optional[str] = "site_id",
    camera_col: Optional[str] = "camera",
) -> Dict[str, Any]:
    """Calculate exact valid (non-sentinel) identifier coverage percentages across the dataset."""
    n = max(len(df), 1)
    stats: Dict[str, Any] = {"total_records": len(df)}
    for label, col in (
        ("patient_id", patient_id_col),
        ("eye_id", eye_id_col),
        ("fellow_eye_id", fellow_eye_col),
        ("site_id", site_id_col),
        ("camera", camera_col),
    ):
        if col and col in df.columns:
            valid_mask = df[col].map(_is_valid_id)
            raw_present_mask = df[col].map(_is_present_raw)
            cnt = int(valid_mask.sum())
            sentinel_cnt = int((raw_present_mask & ~valid_mask).sum())
            stats[f"{label}_present_count"] = cnt
            stats[f"{label}_sentinel_rejected_count"] = sentinel_cnt
            stats[f"{label}_coverage_pct"] = round(100.0 * cnt / n, 2)
            stats[f"{label}_unique_count"] = int(df.loc[valid_mask, col].astype(str).str.strip().nunique())
        else:
            stats[f"{label}_present_count"] = 0
            stats[f"{label}_sentinel_rejected_count"] = 0
            stats[f"{label}_coverage_pct"] = 0.0
            stats[f"{label}_unique_count"] = 0
    stats["patient_disjoint_verified"] = stats["patient_id_coverage_pct"] == 100.0 and len(df) > 0
    return stats


# ---------------------------------------------------------------------------
# Perceptual Hash Diagnostic (NEVER auto-merged)
# ---------------------------------------------------------------------------

def _audit_dhash_diagnostic(
    df: pd.DataFrame,
    image_id_col: str,
    dhash_col: Optional[str],
) -> Dict[str, Any]:
    """Report exact 64-bit dHash collisions strictly as an unmerged diagnostic."""
    if not dhash_col or dhash_col not in df.columns:
        return {
            "dhash_column_present": False,
            "auto_merged": False,
            "valid_dhash_rows": 0,
            "exact_dhash_collision_buckets": 0,
            "exact_dhash_candidate_rows": 0,
            "exact_dhash_candidate_pct": 0.0,
            "max_exact_dhash_bucket_size": 0,
            "note": "dHash column absent; perceptual hashes are never auto-merged.",
        }

    buckets: Dict[str, List[str]] = defaultdict(list)
    valid_rows = 0
    for img_id, dh in zip(df[image_id_col].astype(str), df[dhash_col]):
        if _is_valid_id(dh):
            valid_rows += 1
            buckets[_norm_id(dh).lower()].append(img_id)

    collided = {h: members for h, members in buckets.items() if len(members) > 1}
    cand_rows = sum(len(m) for m in collided.values())
    max_bucket = max((len(m) for m in collided.values()), default=0)
    return {
        "dhash_column_present": True,
        "auto_merged": False,
        "valid_dhash_rows": valid_rows,
        "exact_dhash_collision_buckets": len(collided),
        "exact_dhash_candidate_rows": cand_rows,
        "exact_dhash_candidate_pct": round(100.0 * cand_rows / max(len(df), 1), 2),
        "max_exact_dhash_bucket_size": max_bucket,
        "note": (
            "Perceptual dHash64 collisions are diagnostic ONLY and NEVER auto-merged; "
            "identical dHash64 values are not proof of image identity."
        ),
    }


# ---------------------------------------------------------------------------
# v3.1 Canonical Leakage Grouping
# ---------------------------------------------------------------------------

def _compute_effective_cap(
    n_rows: int,
    max_final_component_size: int,
    max_final_component_frac: float,
) -> int:
    return min(int(max_final_component_size), max(2, int(max_final_component_frac * n_rows)))


def build_leakage_groups_v3(
    df: pd.DataFrame,
    image_id_col: str = "image_id",
    patient_id_col: Optional[str] = "patient_id",
    eye_id_col: Optional[str] = "eye_id",
    fellow_eye_col: Optional[str] = "fellow_eye_id",
    sha256_col: Optional[str] = "original_sha256",
    dhash_col: Optional[str] = "dhash64",
    dataset_col: Optional[str] = "dataset",
    duplicate_clusters: Optional[Sequence[Sequence[str]]] = None,
    max_patient_group_size: int = 50,
    max_eye_group_size: int = 25,
    max_sha256_group_size: int = 20,
    max_cluster_size: int = 20,
    max_final_component_size: int = 50,
    max_final_component_frac: float = 0.05,
    record_edge_provenance: bool = False,
    max_recorded_edges: int = 10000,
) -> Tuple[pd.Series, str, Dict[str, Any]]:
    """
    Build leakage-proof connected components (v3.1) with full provenance and axis-level audits.

    Returns:
      - groups: pd.Series of canonical component IDs aligned to `df.index` (name='leakage_group')
      - provenance_statement: human-readable scientific provenance & limitation statement
      - grouping_report: structured dict with independent axis audits, union edge counts,
        component-size histogram/percentiles, and singleton reconciliation.
    """
    if image_id_col not in df.columns:
        raise GroupingValidationError(f"Required image_id column '{image_id_col}' not found in DataFrame.")
    if len(df) == 0:
        empty_series = pd.Series([], dtype=str, index=df.index, name="leakage_group")
        return empty_series, "Empty dataset (0 records).", {"total_records": 0, "patient_disjoint_verified": False}

    ids = df[image_id_col].astype(str).str.strip().tolist()
    if len(set(ids)) != len(ids):
        dups = [k for k, v in Counter(ids).items() if v > 1][:5]
        raise GroupingValidationError(f"Duplicate image_id values detected in DataFrame: {dups}")

    id_set = set(ids)
    n_rows = len(ids)
    effective_cap = _compute_effective_cap(n_rows, max_final_component_size, max_final_component_frac)

    ds_vals = df[dataset_col].tolist() if (dataset_col and dataset_col in df.columns) else [None] * n_rows
    namespaces = [_infer_dataset_namespace(img_id, ds_val) for img_id, ds_val in zip(ids, ds_vals)]

    uf = UnionFind(ids, strict=True)
    union_edge_counts: Dict[str, int] = defaultdict(int)
    recorded_edges: List[Dict[str, str]] = []
    basis: List[str] = []

    def _union_with_provenance(a: str, b: str, reason: str, key: str = "") -> bool:
        merged = uf.union(a, b)
        if merged:
            union_edge_counts[reason] += 1
            if record_edge_provenance and len(recorded_edges) < max_recorded_edges:
                recorded_edges.append({"a": a, "b": b, "reason": reason, "key": key})
        return merged

    cov = inspect_identifier_coverage(
        df,
        patient_id_col=patient_id_col,
        eye_id_col=eye_id_col,
        fellow_eye_col=fellow_eye_col,
    )

    # ------------------------------------------------------------------
    # Axis 1: Patient ID grouping (namespaced, sentinel-filtered, bounded)
    # ------------------------------------------------------------------
    patient_audit: Dict[str, Any] = {
        "column": patient_id_col,
        "valid_rows": cov["patient_id_present_count"],
        "missing_rows": n_rows - cov["patient_id_present_count"] - cov["patient_id_sentinel_rejected_count"],
        "sentinel_rejected_rows": cov["patient_id_sentinel_rejected_count"],
        "coverage_pct": cov["patient_id_coverage_pct"],
        "unique_valid_patients": cov["patient_id_unique_count"],
        "patient_disjoint_verified": cov["patient_disjoint_verified"],
        "max_patient_group_size_observed": 0,
        "unions_added": 0,
    }
    if patient_id_col and patient_id_col in df.columns and cov["patient_id_present_count"] > 0:
        by_pat: Dict[Tuple[str, str], List[str]] = defaultdict(list)
        for img_id, ns, pat in zip(ids, namespaces, df[patient_id_col]):
            if _is_valid_id(pat):
                by_pat[(ns, _norm_id(pat))].append(img_id)
        max_pat_sz = max((len(v) for v in by_pat.values()), default=0)
        patient_audit["max_patient_group_size_observed"] = max_pat_sz
        if max_pat_sz > max_patient_group_size:
            offenders = [(k, len(v)) for k, v in by_pat.items() if len(v) > max_patient_group_size][:5]
            raise GroupingValidationError(
                f"Generic or corrupted patient_id exceeded max_patient_group_size={max_patient_group_size}: {offenders}"
            )
        for (ns, pat_key), members in by_pat.items():
            for m in members[1:]:
                if _union_with_provenance(members[0], m, "patient_id", f"{ns}::{pat_key}"):
                    patient_audit["unions_added"] += 1
        basis.append(f"patient column '{patient_id_col}' ({cov['patient_id_coverage_pct']}% coverage)")

    # ------------------------------------------------------------------
    # Axis 2: One-to-many eye_id map & explicit same_eye_id grouping
    # ------------------------------------------------------------------
    eye_map: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    eye_audit: Dict[str, Any] = {
        "column": eye_id_col,
        "valid_rows": cov["eye_id_present_count"],
        "missing_rows": n_rows - cov["eye_id_present_count"] - cov["eye_id_sentinel_rejected_count"],
        "sentinel_rejected_rows": cov["eye_id_sentinel_rejected_count"],
        "coverage_pct": cov["eye_id_coverage_pct"],
        "unique_valid_eyes": 0,
        "multi_image_eyes": 0,
        "max_eye_group_size_observed": 0,
        "unions_added": 0,
    }
    if eye_id_col and eye_id_col in df.columns and cov["eye_id_present_count"] > 0:
        for img_id, ns, eye in zip(ids, namespaces, df[eye_id_col]):
            if _is_valid_id(eye):
                eye_map[(ns, _norm_id(eye))].append(img_id)
        eye_audit["unique_valid_eyes"] = len(eye_map)
        eye_audit["multi_image_eyes"] = sum(1 for v in eye_map.values() if len(v) > 1)
        max_eye_sz = max((len(v) for v in eye_map.values()), default=0)
        eye_audit["max_eye_group_size_observed"] = max_eye_sz
        if max_eye_sz > max_eye_group_size:
            offenders = [(k, len(v)) for k, v in eye_map.items() if len(v) > max_eye_group_size][:5]
            raise GroupingValidationError(
                f"eye_id group exceeded max_eye_group_size={max_eye_group_size}: {offenders}"
            )
        for (ns, eye_key), members in eye_map.items():
            for m in members[1:]:
                if _union_with_provenance(members[0], m, "same_eye_id", f"{ns}::{eye_key}"):
                    eye_audit["unions_added"] += 1
        if eye_audit["unions_added"] > 0:
            basis.append(f"same-eye column '{eye_id_col}' ({eye_audit['multi_image_eyes']} multi-image eyes)")

    # ------------------------------------------------------------------
    # Axis 3: fellow_eye_id resolved against ALL matching images (0 phantom nodes)
    # ------------------------------------------------------------------
    row_fellow_status: List[str] = []  # "missing" | "resolved" | "unresolved" | "self_ref"
    incoming_fellow_targets: Set[str] = set()
    fellow_eye_audit: Dict[str, Any] = {
        "column": fellow_eye_col,
        "valid_rows": cov["fellow_eye_id_present_count"],
        "missing_rows": 0,
        "sentinel_rejected_rows": cov["fellow_eye_id_sentinel_rejected_count"],
        "coverage_pct": cov["fellow_eye_id_coverage_pct"],
        "resolved_rows": 0,
        "unresolved_refs": 0,
        "self_referential_refs": 0,
        "unions_added": 0,
    }
    if fellow_eye_col and fellow_eye_col in df.columns:
        for img_id, ns, fellow in zip(ids, namespaces, df[fellow_eye_col]):
            if not _is_valid_id(fellow):
                fellow_eye_audit["missing_rows"] += 1
                row_fellow_status.append("missing")
                continue
            f_norm = _norm_id(fellow)
            targets: List[str] = []
            if (ns, f_norm) in eye_map:
                targets = eye_map[(ns, f_norm)]
            elif f_norm in id_set:
                targets = [f_norm]

            if not targets:
                fellow_eye_audit["unresolved_refs"] += 1
                row_fellow_status.append("unresolved")
                continue

            non_self_targets = [t for t in targets if t != img_id]
            if not non_self_targets:
                fellow_eye_audit["self_referential_refs"] += 1
                row_fellow_status.append("self_ref")
                continue

            fellow_eye_audit["resolved_rows"] += 1
            row_fellow_status.append("resolved")
            for target_id in non_self_targets:
                incoming_fellow_targets.add(target_id)
                if _union_with_provenance(img_id, target_id, "fellow_eye_id", f"{ns}::{f_norm}"):
                    fellow_eye_audit["unions_added"] += 1
        if fellow_eye_audit["resolved_rows"] > 0:
            basis.append(
                f"fellow-eye column '{fellow_eye_col}' ({cov['fellow_eye_id_coverage_pct']}% present, "
                f"{fellow_eye_audit['resolved_rows']} resolved, {fellow_eye_audit['unresolved_refs']} unresolved)"
            )
    else:
        fellow_eye_audit["missing_rows"] = n_rows
        row_fellow_status = ["missing"] * n_rows

    # ------------------------------------------------------------------
    # Axis 4: Internal exact original_sha256 duplicate grouping (cross-namespace)
    # ------------------------------------------------------------------
    sha256_audit: Dict[str, Any] = {
        "column": sha256_col,
        "valid_rows": 0,
        "duplicate_hashes": 0,
        "duplicate_rows": 0,
        "cross_namespace_duplicate_hashes": 0,
        "max_sha256_group_size_observed": 0,
        "unions_added": 0,
    }
    if sha256_col and sha256_col in df.columns:
        by_sha: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        for img_id, ns, sha in zip(ids, namespaces, df[sha256_col]):
            if _is_valid_id(sha):
                sha256_audit["valid_rows"] += 1
                by_sha[_norm_id(sha).lower()].append((img_id, ns))
        dup_shas = {h: members for h, members in by_sha.items() if len(members) > 1}
        sha256_audit["duplicate_hashes"] = len(dup_shas)
        sha256_audit["duplicate_rows"] = sum(len(v) for v in dup_shas.values())
        sha256_audit["cross_namespace_duplicate_hashes"] = sum(
            1 for v in dup_shas.values() if len({ns for _, ns in v}) > 1
        )
        max_sha_sz = max((len(v) for v in dup_shas.values()), default=0)
        sha256_audit["max_sha256_group_size_observed"] = max_sha_sz
        if max_sha_sz > max_sha256_group_size:
            offenders = [(h[:12], len(v)) for h, v in dup_shas.items() if len(v) > max_sha256_group_size][:5]
            raise GroupingValidationError(
                f"Exact SHA-256 duplicate bucket exceeded max_sha256_group_size={max_sha256_group_size}: {offenders}"
            )
        for h, members in dup_shas.items():
            anchor = members[0][0]
            for m_id, _ in members[1:]:
                if _union_with_provenance(anchor, m_id, "exact_sha256", h[:16]):
                    sha256_audit["unions_added"] += 1
        if sha256_audit["unions_added"] > 0:
            basis.append(f"exact SHA-256 duplicates ({len(dup_shas)} hashes)")

    # ------------------------------------------------------------------
    # Axis 5: Caller-supplied explicit verified duplicate_clusters (strict)
    # ------------------------------------------------------------------
    explicit_cluster_audit: Dict[str, Any] = {
        "clusters_provided": len(duplicate_clusters) if duplicate_clusters else 0,
        "unions_added": 0,
    }
    if duplicate_clusters:
        for c_idx, cluster in enumerate(duplicate_clusters):
            cleaned = [str(m).strip() for m in cluster]
            unknown = [m for m in cleaned if m not in id_set]
            if unknown:
                raise GroupingValidationError(
                    f"duplicate_clusters[{c_idx}] contains unknown image_id(s) not in DataFrame: {unknown[:5]}"
                )
            if len(cleaned) > max_cluster_size:
                raise PercolationGuardError(
                    f"duplicate_clusters[{c_idx}] size {len(cleaned)} exceeds max_cluster_size={max_cluster_size}."
                )
            if len(cleaned) >= 2:
                anchor = cleaned[0]
                for m in cleaned[1:]:
                    if _union_with_provenance(anchor, m, "explicit_duplicate_cluster", f"cluster_{c_idx}"):
                        explicit_cluster_audit["unions_added"] += 1
                    comp_sz = uf.component_size(anchor)
                    if comp_sz > effective_cap:
                        raise PercolationGuardError(
                            f"Transitive percolation detected while merging duplicate_clusters[{c_idx}]: "
                            f"component size {comp_sz} exceeded effective_cap={effective_cap}."
                        )
        if explicit_cluster_audit["unions_added"] > 0:
            basis.append(f"verified duplicate clusters ({len(duplicate_clusters)} clusters)")

    # ------------------------------------------------------------------
    # Axis 6: Perceptual dHash diagnostic (strictly unmerged)
    # ------------------------------------------------------------------
    perceptual_audit = _audit_dhash_diagnostic(df, image_id_col=image_id_col, dhash_col=dhash_col)

    # ------------------------------------------------------------------
    # Axis 7: Final connected-component audit & singleton reconciliation
    # ------------------------------------------------------------------
    roots = [uf.find(i) for i in ids]
    groups = pd.Series(roots, index=df.index, name="leakage_group")
    comp_sizes = Counter(roots)
    sizes_arr = np.array(list(comp_sizes.values()), dtype=np.int64)
    max_comp_size = int(sizes_arr.max())
    if max_comp_size > effective_cap:
        largest_root, largest_sz = comp_sizes.most_common(1)[0]
        raise PercolationGuardError(
            f"Final connected component '{largest_root}' has size {largest_sz}, exceeding "
            f"effective_cap={effective_cap} (max_final_component_size={max_final_component_size}, "
            f"max_final_component_frac={max_final_component_frac}, n_rows={n_rows})."
        )

    size_histogram = {str(k): int(v) for k, v in sorted(Counter(comp_sizes.values()).items())}
    singleton_roots = {r for r, sz in comp_sizes.items() if sz == 1}

    singleton_missing = 0
    singleton_unresolved = 0
    singleton_self_ref = 0
    singleton_other_discrepancy = 0
    for img_id, root, f_status in zip(ids, roots, row_fellow_status):
        if root not in singleton_roots:
            continue
        if f_status == "missing":
            singleton_missing += 1
        elif f_status == "unresolved":
            singleton_unresolved += 1
        elif f_status == "self_ref":
            singleton_self_ref += 1
        else:
            singleton_other_discrepancy += 1

    component_audit: Dict[str, Any] = {
        "total_connected_components": len(comp_sizes),
        "effective_cap": effective_cap,
        "max_component_size": max_comp_size,
        "component_size_histogram": size_histogram,
        "component_size_percentiles": {
            "p50": float(np.percentile(sizes_arr, 50)),
            "p90": float(np.percentile(sizes_arr, 90)),
            "p99": float(np.percentile(sizes_arr, 99)),
            "p99_9": float(np.percentile(sizes_arr, 99.9)),
        },
        "singleton_reconciliation": {
            "unlinked_singleton_components": len(singleton_roots),
            "singleton_missing_fellow_eye_count": singleton_missing,
            "singleton_unresolved_fellow_eye_count": singleton_unresolved,
            "singleton_self_ref_fellow_eye_count": singleton_self_ref,
            "singleton_other_discrepancy_count": singleton_other_discrepancy,
            "missing_plus_unresolved_total": singleton_missing + singleton_unresolved,
            "reconciles_cleanly": singleton_other_discrepancy == 0,
        },
    }

    if cov["patient_disjoint_verified"]:
        statement = f"Patient-disjoint grouping verified (100.0% patient_id coverage): {', '.join(basis)}."
    elif cov["patient_id_present_count"] > 0:
        statement = (
            f"LIMITATION (PARTIAL PATIENT IDs): Only {cov['patient_id_coverage_pct']}% of records have "
            f"valid patient IDs. Unlinked images CANNOT be assumed independent subjects; do NOT claim full "
            f"patient-disjoint validation. Basis: {', '.join(basis)}."
        )
    elif basis:
        statement = (
            f"LIMITATION (NO PATIENT IDs): 0.0% patient_id coverage. Proxy grouping built from "
            f"{', '.join(basis)} ONLY — unlinked singletons ({len(singleton_roots)}) cannot be verified "
            f"as independent patients; perceptual hashes were NOT auto-merged; block claims of "
            f"patient-disjoint internal validation."
        )
    else:
        statement = (
            "LIMITATION (IMAGE-LEVEL ONLY): 0.0% patient_id coverage and no linkage metadata. "
            "MUST NOT be reported as patient-disjoint."
        )

    grouping_report: Dict[str, Any] = {
        "algorithm_version": "build_leakage_groups_v3.1",
        "total_records": n_rows,
        "patient_disjoint_verified": cov["patient_disjoint_verified"],
        "union_edge_counts": dict(union_edge_counts),
        "patient_audit": patient_audit,
        "eye_audit": eye_audit,
        "fellow_eye_audit": fellow_eye_audit,
        "sha256_audit": sha256_audit,
        "explicit_cluster_audit": explicit_cluster_audit,
        "perceptual_audit": perceptual_audit,
        "component_audit": component_audit,
        "provenance_statement": statement,
    }
    if record_edge_provenance:
        grouping_report["recorded_edges"] = recorded_edges

    return groups, statement, grouping_report


def build_leakage_groups(
    df: pd.DataFrame,
    image_id_col: str,
    patient_id_col: Optional[str] = None,
    fellow_eye_col: Optional[str] = None,
    duplicate_clusters: Optional[List[List[str]]] = None,
    eye_id_col: Optional[str] = "eye_id",
    sha256_col: Optional[str] = "original_sha256",
    dhash_col: Optional[str] = "dhash64",
    dataset_col: Optional[str] = "dataset",
) -> Tuple[pd.Series, str]:
    """Backwards-compatible canonical wrapper delegating to `build_leakage_groups_v3`."""
    groups, statement, _ = build_leakage_groups_v3(
        df=df,
        image_id_col=image_id_col,
        patient_id_col=patient_id_col,
        eye_id_col=eye_id_col if (eye_id_col and eye_id_col in df.columns) else None,
        fellow_eye_col=fellow_eye_col,
        sha256_col=sha256_col if (sha256_col and sha256_col in df.columns) else None,
        dhash_col=dhash_col if (dhash_col and dhash_col in df.columns) else None,
        dataset_col=dataset_col if (dataset_col and dataset_col in df.columns) else None,
        duplicate_clusters=duplicate_clusters,
    )
    return groups, statement


# ---------------------------------------------------------------------------
# Separate Pre-Split Grouping Validator
# ---------------------------------------------------------------------------

def validate_leakage_groups(
    df: pd.DataFrame,
    groups: pd.Series,
    image_id_col: str = "image_id",
    patient_id_col: Optional[str] = "patient_id",
    eye_id_col: Optional[str] = "eye_id",
    fellow_eye_col: Optional[str] = "fellow_eye_id",
    sha256_col: Optional[str] = "original_sha256",
    dataset_col: Optional[str] = "dataset",
    max_final_component_size: int = 50,
    max_final_component_frac: float = 0.05,
    raise_on_error: bool = True,
) -> Dict[str, Any]:
    """Validate pre-split leakage-group invariants independently of split assignment."""
    errors: List[str] = []
    if len(groups) != len(df) or not groups.index.equals(df.index):
        errors.append("groups Series index/length does not align 1-to-1 with DataFrame.")
    if groups.isna().any() or (groups.astype(str).str.strip() == "").any():
        errors.append("groups Series contains NaN or empty group identifiers.")

    n_rows = len(df)
    effective_cap = _compute_effective_cap(n_rows, max_final_component_size, max_final_component_frac)
    comp_counts = groups.value_counts()
    max_comp = int(comp_counts.max()) if len(comp_counts) > 0 else 0
    if max_comp > effective_cap:
        errors.append(f"Max component size {max_comp} exceeds effective_cap={effective_cap}.")

    ids = df[image_id_col].astype(str).str.strip().tolist()
    grp_list = groups.astype(str).tolist()
    id_to_grp = dict(zip(ids, grp_list))
    ds_vals = df[dataset_col].tolist() if (dataset_col and dataset_col in df.columns) else [None] * n_rows
    namespaces = [_infer_dataset_namespace(i, d) for i, d in zip(ids, ds_vals)]

    split_patients = 0
    if patient_id_col and patient_id_col in df.columns:
        pat_grps: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
        for ns, pat, g in zip(namespaces, df[patient_id_col], grp_list):
            if _is_valid_id(pat):
                pat_grps[(ns, _norm_id(pat))].add(g)
        split_patients = sum(1 for s in pat_grps.values() if len(s) > 1)
        if split_patients > 0:
            errors.append(f"{split_patients} valid patient_id(s) span multiple leakage_groups.")

    split_eyes = 0
    eye_map: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    if eye_id_col and eye_id_col in df.columns:
        eye_grps: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
        for img_id, ns, eye, g in zip(ids, namespaces, df[eye_id_col], grp_list):
            if _is_valid_id(eye):
                key = (ns, _norm_id(eye))
                eye_map[key].append(img_id)
                eye_grps[key].add(g)
        split_eyes = sum(1 for s in eye_grps.values() if len(s) > 1)
        if split_eyes > 0:
            errors.append(f"{split_eyes} valid eye_id(s) span multiple leakage_groups.")

    split_fellow_pairs = 0
    if fellow_eye_col and fellow_eye_col in df.columns:
        for img_id, ns, fellow, g in zip(ids, namespaces, df[fellow_eye_col], grp_list):
            if not _is_valid_id(fellow):
                continue
            f_norm = _norm_id(fellow)
            targets = eye_map.get((ns, f_norm), [f_norm] if f_norm in id_to_grp else [])
            for t in targets:
                if id_to_grp.get(t) != g:
                    split_fellow_pairs += 1
        if split_fellow_pairs > 0:
            errors.append(f"{split_fellow_pairs} resolved fellow-eye reference(s) span multiple leakage_groups.")

    split_sha256 = 0
    if sha256_col and sha256_col in df.columns:
        sha_grps: Dict[str, Set[str]] = defaultdict(set)
        for sha, g in zip(df[sha256_col], grp_list):
            if _is_valid_id(sha):
                sha_grps[_norm_id(sha).lower()].add(g)
        split_sha256 = sum(1 for s in sha_grps.values() if len(s) > 1)
        if split_sha256 > 0:
            errors.append(f"{split_sha256} exact SHA-256 hash(es) span multiple leakage_groups.")

    report = {
        "valid": len(errors) == 0,
        "total_records": n_rows,
        "total_components": int(len(comp_counts)),
        "max_component_size": max_comp,
        "effective_cap": effective_cap,
        "split_patient_ids": split_patients,
        "split_eye_ids": split_eyes,
        "split_fellow_eye_refs": split_fellow_pairs,
        "split_sha256_hashes": split_sha256,
        "errors": errors,
    }
    if errors and raise_on_error:
        if max_comp > effective_cap:
            raise PercolationGuardError("; ".join(errors))
        raise GroupingValidationError("; ".join(errors))
    return report


# ---------------------------------------------------------------------------
# Separate Post-Split Leakage Validator
# ---------------------------------------------------------------------------

def validate_post_split_leakage(
    split_df: pd.DataFrame,
    image_id_col: str = "image_id",
    group_col: str = "leakage_group",
    split_col: str = "split",
    label_col: Optional[str] = "label",
    patient_id_col: Optional[str] = "patient_id",
    eye_id_col: Optional[str] = "eye_id",
    fellow_eye_col: Optional[str] = "fellow_eye_id",
    sha256_col: Optional[str] = "original_sha256",
    dataset_col: Optional[str] = "dataset",
    expected_record_count: Optional[int] = None,
    raise_on_error: bool = True,
) -> Dict[str, Any]:
    """Verify zero cross-split leakage across groups, patients, eyes, fellow eyes, and exact SHA-256."""
    errors: List[str] = []
    n_rows = len(split_df)
    if expected_record_count is not None and n_rows != expected_record_count:
        errors.append(f"Record count mismatch: expected {expected_record_count}, got {n_rows}.")
    if split_col not in split_df.columns:
        raise PostSplitLeakageError(f"Split column '{split_col}' missing from split_df.")
    if split_df[split_col].isna().any():
        errors.append("Split column contains NaN assignments.")

    ids = split_df[image_id_col].astype(str).str.strip().tolist()
    splits = split_df[split_col].astype(str).tolist()
    id_to_split = dict(zip(ids, splits))
    ds_vals = split_df[dataset_col].tolist() if (dataset_col and dataset_col in split_df.columns) else [None] * n_rows
    namespaces = [_infer_dataset_namespace(i, d) for i, d in zip(ids, ds_vals)]

    # 1. Leakage group overlap
    cross_split_groups = 0
    if group_col in split_df.columns:
        grp_splits: Dict[str, Set[str]] = defaultdict(set)
        for g, sp in zip(split_df[group_col].astype(str), splits):
            grp_splits[g].add(sp)
        cross_split_groups = sum(1 for s in grp_splits.values() if len(s) > 1)
        if cross_split_groups > 0:
            errors.append(f"{cross_split_groups} leakage_group(s) cross split boundaries.")

    # 2. Patient ID overlap
    cross_split_patients = 0
    if patient_id_col and patient_id_col in split_df.columns:
        pat_splits: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
        for ns, pat, sp in zip(namespaces, split_df[patient_id_col], splits):
            if _is_valid_id(pat):
                pat_splits[(ns, _norm_id(pat))].add(sp)
        cross_split_patients = sum(1 for s in pat_splits.values() if len(s) > 1)
        if cross_split_patients > 0:
            errors.append(f"{cross_split_patients} patient_id(s) cross split boundaries.")

    # 3. Eye ID overlap + map for fellow eyes
    cross_split_eyes = 0
    eye_map: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    if eye_id_col and eye_id_col in split_df.columns:
        eye_splits: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
        for img_id, ns, eye, sp in zip(ids, namespaces, split_df[eye_id_col], splits):
            if _is_valid_id(eye):
                key = (ns, _norm_id(eye))
                eye_map[key].append(img_id)
                eye_splits[key].add(sp)
        cross_split_eyes = sum(1 for s in eye_splits.values() if len(s) > 1)
        if cross_split_eyes > 0:
            errors.append(f"{cross_split_eyes} eye_id(s) cross split boundaries.")

    # 4. Fellow-eye cross-split leaks (counting unordered leaked image pairs)
    leaked_fellow_pairs: Set[Tuple[str, str]] = set()
    if fellow_eye_col and fellow_eye_col in split_df.columns:
        for img_id, ns, fellow, sp in zip(ids, namespaces, split_df[fellow_eye_col], splits):
            if not _is_valid_id(fellow):
                continue
            f_norm = _norm_id(fellow)
            targets = eye_map.get((ns, f_norm), [f_norm] if f_norm in id_to_split else [])
            for t in targets:
                if t != img_id and id_to_split.get(t) != sp:
                    pair = (img_id, t) if img_id < t else (t, img_id)
                    leaked_fellow_pairs.add(pair)
        if leaked_fellow_pairs:
            errors.append(f"{len(leaked_fellow_pairs)} fellow-eye pair(s) cross split boundaries.")

    # 5. Exact SHA-256 overlap
    cross_split_sha256 = 0
    if sha256_col and sha256_col in split_df.columns:
        sha_splits: Dict[str, Set[str]] = defaultdict(set)
        for sha, sp in zip(split_df[sha256_col], splits):
            if _is_valid_id(sha):
                sha_splits[_norm_id(sha).lower()].add(sp)
        cross_split_sha256 = sum(1 for s in sha_splits.values() if len(s) > 1)
        if cross_split_sha256 > 0:
            errors.append(f"{cross_split_sha256} exact SHA-256 hash(es) cross split boundaries.")

    # 6. Split distribution & prevalence summary
    split_summary: Dict[str, Dict[str, Any]] = {}
    for sp_name, sub in split_df.groupby(split_col):
        entry: Dict[str, Any] = {
            "count": int(len(sub)),
            "fraction": round(len(sub) / max(n_rows, 1), 6),
        }
        if label_col and label_col in split_df.columns:
            pos = int(sub[label_col].sum())
            entry["positive_count"] = pos
            entry["positive_prevalence"] = round(pos / max(len(sub), 1), 6)
        split_summary[str(sp_name)] = entry

    report = {
        "clean": len(errors) == 0,
        "total_records": n_rows,
        "cross_split_leakage_groups": cross_split_groups,
        "cross_split_patient_ids": cross_split_patients,
        "cross_split_eye_ids": cross_split_eyes,
        "cross_split_fellow_eye_pairs": len(leaked_fellow_pairs),
        "cross_split_exact_sha256": cross_split_sha256,
        "split_summary": split_summary,
        "errors": errors,
    }
    if errors and raise_on_error:
        raise PostSplitLeakageError("; ".join(errors))
    return report


# ---------------------------------------------------------------------------
# External Test Contamination Detection (Strictly Separate from Internal Splits)
# ---------------------------------------------------------------------------

def _hash_zip_image_members(zip_path: Path) -> Dict[str, List[str]]:
    """Compute exact SHA-256 for every image member inside a ZIP archive."""
    by_hash: Dict[str, List[str]] = defaultdict(list)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            ext = Path(info.filename).suffix.lower()
            if ext not in IMAGE_EXTENSIONS:
                continue
            h = hashlib.sha256(zf.read(info.filename)).hexdigest().lower()
            by_hash[h].append(f"{zip_path.name}::{info.filename}")
    return by_hash


def detect_external_test_contamination(
    internal_df: pd.DataFrame,
    external_df: Optional[pd.DataFrame] = None,
    external_zip_paths: Optional[Sequence[Path]] = None,
    internal_image_id_col: str = "image_id",
    internal_sha256_col: str = "original_sha256",
    external_image_id_col: str = "image_id",
    external_sha256_col: str = "original_sha256",
    external_dataset_name: str = "external_test",
    raise_on_contamination: bool = False,
) -> Dict[str, Any]:
    """
    Detect exact byte-identical SHA-256 overlap between an internal cohort and external test dataset(s).

    Explicitly separated from internal split grouping: exact SHA-256 overlap against an external test
    set must trigger a contamination report rather than being silently merged into internal splits.

    IMPORTANT: Zero exact SHA-256 matches proves zero exact byte-identical file overlap ONLY; it is
    NOT proof of zero visual duplication (e.g. re-encoded, cropped, or resized images).
    """
    if internal_sha256_col not in internal_df.columns:
        raise GroupingValidationError(
            f"Internal DataFrame missing SHA-256 column '{internal_sha256_col}' for contamination check."
        )

    internal_hashes: Dict[str, List[str]] = defaultdict(list)
    for img_id, sha in zip(internal_df[internal_image_id_col].astype(str), internal_df[internal_sha256_col]):
        if _is_valid_id(sha):
            internal_hashes[_norm_id(sha).lower()].append(img_id)

    external_hashes: Dict[str, List[str]] = defaultdict(list)
    external_sources: List[str] = []

    if external_df is not None:
        if external_sha256_col not in external_df.columns:
            raise GroupingValidationError(
                f"External DataFrame missing SHA-256 column '{external_sha256_col}'."
            )
        ext_ids = (
            external_df[external_image_id_col].astype(str).tolist()
            if external_image_id_col in external_df.columns
            else [f"row_{i}" for i in range(len(external_df))]
        )
        for ext_id, sha in zip(ext_ids, external_df[external_sha256_col]):
            if _is_valid_id(sha):
                external_hashes[_norm_id(sha).lower()].append(ext_id)
        external_sources.append(f"dataframe:{external_dataset_name}({len(external_df)} rows)")

    if external_zip_paths:
        for zp in external_zip_paths:
            zp_path = Path(zp)
            if not zp_path.exists():
                raise FileNotFoundError(f"External test ZIP not found: {zp_path}")
            zip_hashes = _hash_zip_image_members(zp_path)
            for h, members in zip_hashes.items():
                external_hashes[h].extend(members)
            external_sources.append(f"zip:{zp_path.name}")

    overlap_hashes = sorted(set(internal_hashes.keys()) & set(external_hashes.keys()))
    matches: List[Dict[str, Any]] = [
        {
            "sha256": h,
            "internal_image_ids": internal_hashes[h],
            "external_ids": external_hashes[h],
        }
        for h in overlap_hashes
    ]

    report: Dict[str, Any] = {
        "external_dataset_name": external_dataset_name,
        "external_sources": external_sources,
        "internal_valid_sha256_count": sum(len(v) for v in internal_hashes.values()),
        "external_valid_sha256_count": sum(len(v) for v in external_hashes.values()),
        "exact_sha256_match_count": len(overlap_hashes),
        "clean_exact_byte_identity": len(overlap_hashes) == 0,
        "matches": matches[:200],
        "scope_statement": (
            "Checks exact byte-identical SHA-256 file overlap ONLY. Zero matches confirms zero exact "
            "byte-identical files across datasets, and is NOT proof of zero visual duplication "
            "(re-encoded, resized, or cropped images would have distinct SHA-256 digests)."
        ),
    }
    if overlap_hashes and raise_on_contamination:
        raise ExternalContaminationError(
            f"External test contamination detected against '{external_dataset_name}': "
            f"{len(overlap_hashes)} exact byte-identical SHA-256 match(es)."
        )
    return report


# ---------------------------------------------------------------------------
# Stratified Group Splitting (Train / Val / Test or Calibration)
# ---------------------------------------------------------------------------

def stratified_group_train_val_test_split(
    df: pd.DataFrame,
    label_col: str,
    group_col: str = "leakage_group",
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    third_split_name: str = "test",
    seed: int = 42,
) -> pd.DataFrame:
    if val_frac + test_frac >= 0.9:
        raise ValueError("val_frac + test_frac must be < 0.9")

    splits = ("train", "val", third_split_name)
    rng = np.random.default_rng(seed)
    group_stats = df.groupby(group_col)[label_col].agg(["count", "sum"]).reset_index()
    perm = rng.permutation(len(group_stats))
    group_stats = group_stats.iloc[perm].copy()
    group_stats["has_pos"] = (group_stats["sum"] > 0).astype(int)
    group_stats = group_stats.sort_values(by=["has_pos", "count"], ascending=[False, False])

    total_n = len(df)
    total_pos = float(df[label_col].sum())
    targets = {
        "train": (1.0 - val_frac - test_frac) * total_n,
        "val": val_frac * total_n,
        third_split_name: test_frac * total_n,
    }
    pos_targets = {
        "train": (1.0 - val_frac - test_frac) * total_pos,
        "val": val_frac * total_pos,
        third_split_name: test_frac * total_pos,
    }
    counts = {s: 0.0 for s in splits}
    pos_counts = {s: 0.0 for s in splits}
    assignment: Dict[str, str] = {}

    for row in group_stats.itertuples(index=False):
        grp = getattr(row, group_col)
        cnt = float(row.count)
        pos = float(row.sum)
        best_split = max(
            splits,
            key=lambda s: (
                (pos_targets[s] - pos_counts[s]) / max(pos_targets[s], 1.0)
                if pos > 0
                else (targets[s] - counts[s]) / max(targets[s], 1.0)
            ),
        )
        assignment[grp] = best_split
        counts[best_split] += cnt
        pos_counts[best_split] += pos

    out = df.copy()
    out["split"] = out[group_col].map(assignment)

    split_groups = {s: set(out.loc[out["split"] == s, group_col]) for s in splits}
    assert split_groups["train"].isdisjoint(split_groups["val"]), "Group leakage: train vs val!"
    assert split_groups["train"].isdisjoint(split_groups[third_split_name]), f"Group leakage: train vs {third_split_name}!"
    assert split_groups["val"].isdisjoint(split_groups[third_split_name]), f"Group leakage: val vs {third_split_name}!"
    return out


def stratified_group_train_val_cal_split(
    df: pd.DataFrame,
    label_col: str,
    group_col: str = "leakage_group",
    val_frac: float = 0.15,
    cal_frac: float = 0.10,
    seed: int = 42,
) -> pd.DataFrame:
    return stratified_group_train_val_test_split(
        df=df,
        label_col=label_col,
        group_col=group_col,
        val_frac=val_frac,
        test_frac=cal_frac,
        third_split_name="calibration",
        seed=seed,
    )
