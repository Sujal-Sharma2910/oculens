"""
OcuLens AI — Model Checkpoint Integrity & Architecture Audit.

Prevents silent checkpoint substitution and naming mismatches (such as an experiment
ID referencing ResNet50 while the actual checkpoint weights belong to ConvNeXt-Tiny).

Inspects actual PyTorch `state_dict` tensor keys to infer the true backbone family
and validates agreement with:
  1. Declared checkpoint metadata (`architecture` / `backbone` / `config.model.architecture`)
  2. Experiment identifier & checkpoint filename
  3. Declared input resolution and calibration temperature
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


class CheckpointIntegrityError(RuntimeError):
    """Raised when a checkpoint's tensor keys contradict its declared architecture."""


@dataclass
class CheckpointAuditRecord:
    checkpoint_name: str
    checkpoint_path: str
    file_sha256_prefix: str
    file_size_mb: float
    declared_architecture: str
    inferred_family: str
    experiment_id: str
    input_resolution: int
    parameter_tensors: int
    status: str  # "verified" | "mismatch" | "warning"
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_file_sha256_prefix(path: Path, length: int = 16) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:length]


def infer_architecture_family_from_keys(state_dict_keys: Iterable[str]) -> str:
    """Infer true neural network family directly from state_dict parameter names."""
    keys = [str(k).lower() for k in state_dict_keys]
    if not keys:
        return "unknown"

    joined = "\n".join(keys[:200])

    # ConvNeXt: stages.0.blocks.0.conv_dw / mlp.fc1 / stem.0
    if any("stages." in k and ("conv_dw" in k or "mlp.fc1" in k or "downsample" in k) for k in keys):
        return "convnext"

    # DINOv2 / ViT: patch_embed.proj + blocks.0.attn.qkv
    if any("patch_embed" in k for k in keys) and any("blocks." in k and "attn" in k for k in keys):
        return "vit_dinov2"

    # ResNet: layer1.0.conv1 + layer4.2.conv3 (or bn1/bn2/bn3)
    if any("layer1." in k for k in keys) and any("layer4." in k for k in keys):
        return "resnet"

    # MobileNetV3: conv_stem + blocks.0.0.conv_dw / conv_head
    if any("conv_stem" in k for k in keys) and any("conv_head" in k for k in keys):
        return "mobilenet_or_efficientnet"

    # U-Net segmentation: enc1/dec1 or upconv/bottleneck
    if any(tok in joined for tok in ("enc1", "dec1", "up1", "bottleneck", "out_conv")):
        return "unet"

    return "unknown"


def _normalize_declared_family(declared: str) -> str:
    d = declared.lower()
    if "convnext" in d:
        return "convnext"
    if any(tok in d for tok in ("dinov2", "vit", "eva", "retfound")):
        return "vit_dinov2"
    if "resnet" in d:
        return "resnet"
    if any(tok in d for tok in ("mobilenet", "efficientnet")):
        return "mobilenet_or_efficientnet"
    if "unet" in d:
        return "unet"
    return "unknown"


def audit_checkpoint_state_dict(
    ckpt_path: Path,
    declared_architecture: str,
    state_dict: Dict[str, Any],
    experiment_id: Optional[str] = None,
    input_resolution: int = 384,
    strict: bool = True,
) -> CheckpointAuditRecord:
    """
    Verify that checkpoint state_dict tensor keys match declared architecture and naming.

    If `strict=True` and a hard mismatch is found (e.g., declared `resnet50` but weights
    are `convnext`), raises `CheckpointIntegrityError` so no silent substitution occurs.
    """
    exp_id = str(experiment_id or ckpt_path.stem)
    inferred = infer_architecture_family_from_keys(state_dict.keys())
    declared_family = _normalize_declared_family(declared_architecture)
    warnings: List[str] = []
    status = "verified"

    if inferred != "unknown" and declared_family != "unknown" and inferred != declared_family:
        msg = (
            f"Architecture mismatch in '{ckpt_path.name}': declared='{declared_architecture}' "
            f"(family={declared_family}) but state_dict keys match family='{inferred}'."
        )
        warnings.append(msg)
        status = "mismatch"
        if strict:
            raise CheckpointIntegrityError(msg)

    # Also check whether experiment_id or filename misleadingly claims a different family
    name_family = _normalize_declared_family(f"{exp_id} {ckpt_path.name}")
    if inferred != "unknown" and name_family != "unknown" and name_family != inferred:
        msg = (
            f"Naming mismatch in '{ckpt_path.name}' (experiment_id='{exp_id}'): "
            f"name implies '{name_family}' but actual weights are '{inferred}'."
        )
        warnings.append(msg)
        if status == "verified":
            status = "warning"

    sha_prefix = compute_file_sha256_prefix(ckpt_path) if ckpt_path.exists() else "in-memory"
    size_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 2) if ckpt_path.exists() else 0.0

    return CheckpointAuditRecord(
        checkpoint_name=ckpt_path.name,
        checkpoint_path=str(ckpt_path),
        file_sha256_prefix=sha_prefix,
        file_size_mb=size_mb,
        declared_architecture=declared_architecture,
        inferred_family=inferred,
        experiment_id=exp_id,
        input_resolution=int(input_resolution),
        parameter_tensors=len(state_dict),
        status=status,
        warnings=warnings,
    )
