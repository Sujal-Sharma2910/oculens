"""OcuLens AI Backend — Environment-driven configuration (v2.0 Multi-Center CNN+ViT Ensemble + Stage-0 Gatekeeper)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


RESEARCH_DISCLAIMER = (
    "EXPERIMENTAL RESEARCH PROTOTYPE ONLY: OcuLens AI is an educational and research "
    "ophthalmic analysis platform. Outputs are unvalidated research probabilities and "
    "model-attribution aids—not a clinical diagnosis, medical advice, or regulatory-cleared tool."
)

GRADCAM_DISCLAIMER = (
    "MODEL-ATTRIBUTION AID ONLY: Grad-CAM highlights image regions that influenced the "
    "neural network's logit score. It is NOT proof of biological pathology or a clinical explanation."
)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _default_ensemble_checkpoints() -> List[Path]:
    env_val = os.environ.get("OCULENS_ENSEMBLE_CHECKPOINTS", "").strip()
    if env_val:
        return [Path(p.strip()) for p in env_val.split(",") if p.strip()]
    return [
        Path("artifacts/checkpoints/exp004_joint_multicenter_dg_convnext_tiny_384_best.pt"),
        Path("experiments/exp005/artifacts/exp005d_convnext_multicenter_smdg_dg/exp005d_convnext_multicenter_smdg_dg_best.pt"),
        Path("experiments/exp005/artifacts/exp005e_dinov2_multicenter_smdg_dg/exp005e_dinov2_multicenter_smdg_dg_best.pt"),
    ]


@dataclass(frozen=True)
class Settings:
    app_name: str = "OcuLens AI Research Platform API"
    app_version: str = "4.0.0"
    environment: str = field(default_factory=lambda: os.environ.get("OCULENS_ENV", "development"))
    database_url: str = field(
        default_factory=lambda: os.environ.get(
            "OCULENS_DATABASE_URL",
            "sqlite:///artifacts/oculens_app.db",
        )
    )
    classifier_checkpoint: Optional[Path] = field(
        default_factory=lambda: (
            Path(os.environ["OCULENS_CLASSIFIER_CHECKPOINT"])
            if os.environ.get("OCULENS_CLASSIFIER_CHECKPOINT")
            else Path("artifacts/checkpoints/exp004_joint_multicenter_dg_convnext_tiny_384_best.pt")
        )
    )
    ensemble_checkpoints: List[Path] = field(default_factory=_default_ensemble_checkpoints)
    gatekeeper_checkpoint: Optional[Path] = field(
        default_factory=lambda: (
            Path(os.environ["OCULENS_GATEKEEPER_CHECKPOINT"])
            if os.environ.get("OCULENS_GATEKEEPER_CHECKPOINT")
            else Path("artifacts/checkpoints/stage0_fundus_gatekeeper_best.pt")
        )
    )
    gatekeeper_threshold: float = field(
        default_factory=lambda: float(os.environ.get("OCULENS_GATEKEEPER_THRESHOLD", "0.50"))
    )
    segmentation_checkpoint: Optional[Path] = field(
        default_factory=lambda: (
            Path(os.environ["OCULENS_SEG_CHECKPOINT"])
            if os.environ.get("OCULENS_SEG_CHECKPOINT")
            else Path("artifacts/checkpoints/od_oc_unet_chaksu_best.pt")
        )
    )
    dr_checkpoint: Optional[Path] = field(
        default_factory=lambda: (
            Path(os.environ["OCULENS_DR_CHECKPOINT"])
            if os.environ.get("OCULENS_DR_CHECKPOINT")
            else (
                Path("experiments/exp006/artifacts/exp006b_dr_multicenter_convnext_tiny_512_best.pt")
                if Path("experiments/exp006/artifacts/exp006b_dr_multicenter_convnext_tiny_512_best.pt").is_file()
                else Path("experiments/exp006/artifacts/exp006_dr_convnext_tiny_384_best.pt")
            )
        )
    )
    device: str = field(default_factory=lambda: os.environ.get("OCULENS_DEVICE", "auto"))
    mc_dropout_passes: int = field(default_factory=lambda: int(os.environ.get("OCULENS_MC_PASSES", "6")))
    max_upload_bytes: int = field(
        default_factory=lambda: int(os.environ.get("OCULENS_MAX_UPLOAD_MB", "15")) * 1024 * 1024
    )
    min_image_dim: int = 64
    max_image_dim: int = 8192
    max_image_pixels: int = 40_000_000
    retention_days: int = field(default_factory=lambda: int(os.environ.get("OCULENS_RETENTION_DAYS", "30")))
    store_uploaded_images: bool = field(default_factory=lambda: _env_bool("OCULENS_STORE_IMAGES", False))
    api_key: str = field(default_factory=lambda: os.environ.get("OCULENS_API_KEY", "").strip())
    require_api_key_enabled: Optional[bool] = None
    allow_public_demo: bool = field(default_factory=lambda: _env_bool("OCULENS_ALLOW_PUBLIC_DEMO", False))
    allow_ephemeral_database: bool = field(default_factory=lambda: _env_bool("OCULENS_ALLOW_EPHEMERAL_DB", False))
    rate_limit_per_min: int = field(default_factory=lambda: int(os.environ.get("OCULENS_RATE_LIMIT_PER_MIN", "60")))
    cors_origins: List[str] = field(
        default_factory=lambda: [
            o.strip()
            for o in os.environ.get(
                "OCULENS_CORS_ORIGINS",
                "http://localhost:5173,http://localhost:3000,http://127.0.0.1:5173",
            ).split(",")
            if o.strip()
        ]
    )

    def __post_init__(self) -> None:
        # Respect an explicit constructor value, otherwise derive the default from
        # the effective Settings.environment (not only the process environment).
        if self.require_api_key_enabled is None:
            object.__setattr__(
                self,
                "require_api_key_enabled",
                _env_bool(
                    "OCULENS_REQUIRE_API_KEY",
                    str(self.environment).strip().lower() == "production",
                ),
            )


def load_settings() -> Settings:
    return Settings()
