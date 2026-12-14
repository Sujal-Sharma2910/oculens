"""
OcuLens AI v3.3.5 — Non-Bypassable Multi-Task Registry & Automatic Cloud-Runtime Gate.

Enforces:
  - Automatic detection of hosted cloud runtimes (Kaggle, Google Colab, RunPod) via
    `detect_cloud_execution_environment()`.
  - Effective cloud flag = `actual_cloud_runtime OR explicit_cloud_environment_setting`
    so passing `cloud_environment=False` can NEVER disable cloud checks on Kaggle/Colab/RunPod.
  - Third-party cloud permission (`third_party_cloud_processing_permitted is True`) enforced
    on BOTH `training_datasets` AND `external_evaluation_datasets` when in cloud execution.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import yaml


class RegistryValidationError(ValueError):
    """Raised when any dataset or experiment config violates licensing, cloud, or leakage rules."""


RESTRICTED_ACCESS_TIERS = {
    "restricted_institutional_access",
    "credentialed_physionet_dua",
    "registration_required",
    "verify_official_host",
}


def detect_cloud_execution_environment(
    env: Optional[Mapping[str, str]] = None,
    check_filesystem: bool = True,
) -> Dict[str, Any]:
    """
    Detect hosted cloud GPU runtimes (Kaggle, Google Colab, RunPod) reliably.
    Returns `{"is_cloud": bool, "provider": str | None, "markers": list[str]}`.
    """
    e = os.environ if env is None else env
    markers: List[str] = []
    provider: Optional[str] = None

    if e.get("KAGGLE_KERNEL_RUN_TYPE") or e.get("KAGGLE_URL_BASE"):
        provider = "kaggle"
        markers.append("env:KAGGLE_*")
    elif check_filesystem and (Path("/kaggle/input").exists() or Path("/kaggle/working").exists()):
        provider = "kaggle"
        markers.append("fs:/kaggle")

    if e.get("COLAB_GPU") or e.get("COLAB_RELEASE_TAG") or ("google.colab" in sys.modules):
        provider = provider or "google_colab"
        markers.append("env:COLAB_*")

    if e.get("RUNPOD_POD_ID") or e.get("RUNPOD_DC_ID") or e.get("RUNPOD_GPU_COUNT"):
        provider = provider or "runpod"
        markers.append("env:RUNPOD_*")

    return {"is_cloud": provider is not None, "provider": provider, "markers": markers}


def resolve_effective_cloud_status(
    explicit_cloud_environment: bool = False,
    env: Optional[Mapping[str, str]] = None,
    check_filesystem: bool = True,
) -> Dict[str, Any]:
    """Effective cloud status = actual_cloud_runtime OR explicit_cloud_environment."""
    detected = detect_cloud_execution_environment(env=env, check_filesystem=check_filesystem)
    return {
        "effective_cloud": bool(detected["is_cloud"]) or bool(explicit_cloud_environment),
        "actual_cloud_runtime": bool(detected["is_cloud"]),
        "explicit_cloud_setting": bool(explicit_cloud_environment),
        "provider": detected["provider"] or ("explicit_cloud" if explicit_cloud_environment else None),
        "markers": detected["markers"],
    }


def load_dataset_registry(path: Path = Path("configs/datasets.yaml")) -> Dict[str, Any]:
    if not path.exists():
        raise RegistryValidationError(f"Dataset registry file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "datasets" not in data or not isinstance(data["datasets"], dict):
        raise RegistryValidationError(f"Invalid dataset registry schema in {path}: missing 'datasets' mapping.")
    return data


def _check_access_gate(ds_id: str, meta: Dict[str, Any], task: str, enforce_gates: bool) -> None:
    if not enforce_gates:
        return
    if meta.get("excluded", False):
        raise RegistryValidationError(f"Dataset '{ds_id}' is excluded ({meta.get('role')}): {meta.get('license_notes')}")

    if "iqa" in task:
        if not meta.get("enabled_for_iqa", False):
            raise RegistryValidationError(
                f"IQA access/license gate locked for '{ds_id}' (access_tier={meta.get('access_tier')}, "
                f"license={meta.get('license_status')}). Verify credentials/DUA and set enabled_for_iqa: true."
            )
    elif "segmentation" in task:
        if not meta.get("enabled_for_segmentation", False):
            raise RegistryValidationError(
                f"Segmentation access/license gate locked for '{ds_id}'. Set enabled_for_segmentation: true after verification."
            )
    elif task == "external_evaluation":
        if meta.get("access_tier") in RESTRICTED_ACCESS_TIERS and not meta.get("access_verified", False):
            raise RegistryValidationError(
                f"External evaluation access gate locked for '{ds_id}' (access_tier={meta.get('access_tier')}). "
                "Complete registration/DUA and set access_verified: true in configs/datasets.yaml."
            )
    else:
        if not meta.get("enabled_for_training", False):
            raise RegistryValidationError(
                f"Training license gate locked for '{ds_id}' (status={meta.get('license_status')}). "
                "Verify permissions and set enabled_for_training: true in configs/datasets.yaml."
            )


def _check_cloud_gate(ds_id: str, meta: Dict[str, Any], effective_cloud: bool, enforce_gates: bool, role_label: str) -> None:
    if enforce_gates and effective_cloud and meta.get("third_party_cloud_processing_permitted") is not True:
        raise RegistryValidationError(
            f"Third-party cloud processing blocked for {role_label} dataset '{ds_id}': "
            f"third_party_cloud_processing_permitted={meta.get('third_party_cloud_processing_permitted')!r}. "
            "Explicit cloud permission (`true`) is required before processing on Kaggle, Colab, or RunPod."
        )


def validate_experiment_config(
    exp_cfg: Dict[str, Any],
    registry: Dict[str, Any],
    enforce_license_gates: bool = True,
    cloud_environment: bool = False,
    env: Optional[Mapping[str, str]] = None,
    check_filesystem: bool = True,
) -> List[str]:
    datasets = registry["datasets"]
    warnings: List[str] = []
    task = str(exp_cfg.get("task", "glaucoma_screening")).lower()
    train_ids = list(exp_cfg.get("training_datasets", []))
    ext_ids = list(exp_cfg.get("external_evaluation_datasets", []))

    cloud_status = resolve_effective_cloud_status(
        explicit_cloud_environment=bool(cloud_environment) or bool(exp_cfg.get("cloud_environment", False)),
        env=env,
        check_filesystem=check_filesystem,
    )
    eff_cloud = cloud_status["effective_cloud"]

    if not train_ids:
        raise RegistryValidationError("Experiment config must specify at least one dataset in 'training_datasets'.")

    for ds_id in train_ids + ext_ids:
        if ds_id not in datasets:
            raise RegistryValidationError(
                f"Dataset '{ds_id}' in experiment '{exp_cfg.get('experiment_id')}' is missing from configs/datasets.yaml."
            )

    leak = set(train_ids).intersection(set(ext_ids))
    if leak:
        raise RegistryValidationError(
            f"Leakage violation: {sorted(leak)} appear in BOTH training_datasets and external_evaluation_datasets."
        )

    seen_overlap_groups: Dict[str, str] = {}
    for ds_id in train_ids:
        meta = datasets[ds_id]
        if meta.get("excluded", False):
            raise RegistryValidationError(f"Dataset '{ds_id}' is excluded: {meta.get('license_notes')}")
        _check_access_gate(ds_id, meta, task, enforce_gates=enforce_license_gates)
        _check_cloud_gate(ds_id, meta, effective_cloud=eff_cloud, enforce_gates=enforce_license_gates, role_label="training")

        if "iqa" in task and not meta.get("has_iqa_labels", False):
            raise RegistryValidationError(f"IQA experiment cannot use '{ds_id}' (no verified IQA labels).")
        if "segmentation" in task and not meta.get("has_od_oc_masks", False):
            raise RegistryValidationError(f"Segmentation experiment cannot use '{ds_id}' (no OD/OC masks).")
        if "iqa" not in task and "segmentation" not in task:
            if meta.get("modality", "CFP") not in {"CFP", "CFP_cropped_od"}:
                raise RegistryValidationError(f"Modality mismatch for '{ds_id}': {meta.get('modality')}")

        og = meta.get("overlap_group")
        if og and og in seen_overlap_groups:
            raise RegistryValidationError(f"Overlap violation: '{ds_id}' shares '{og}' with '{seen_overlap_groups[og]}'.")
        if og:
            seen_overlap_groups[og] = ds_id

    for ds_id in ext_ids:
        meta = datasets[ds_id]
        if meta.get("excluded", False):
            raise RegistryValidationError(f"External dataset '{ds_id}' is marked excluded.")
        _check_access_gate(ds_id, meta, "external_evaluation", enforce_gates=enforce_license_gates)
        _check_cloud_gate(ds_id, meta, effective_cloud=eff_cloud, enforce_gates=enforce_license_gates, role_label="external evaluation")
        og = meta.get("overlap_group")
        if og and og in seen_overlap_groups:
            raise RegistryValidationError(f"External leakage: '{ds_id}' shares '{og}' with training '{seen_overlap_groups[og]}'.")

    return warnings
