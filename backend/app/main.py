"""OcuLens AI FastAPI Application Entrypoint with Lifespan Model Management."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.app.api.routes import router
from backend.app.core.config import RESEARCH_DISCLAIMER, Settings, load_settings
from backend.app.core.logging_config import get_logger
from backend.app.core.security import SecurityAndRateLimitMiddleware
from backend.app.database.repository import DatabaseRepository
from backend.app.ml.model_manager import ModelManager
from backend.app.services.inference_service import InferenceService

logger = get_logger("oculens.app")


def create_app(
    settings: Optional[Settings] = None,
    repo: Optional[DatabaseRepository] = None,
    model_manager: Optional[ModelManager] = None,
    load_models_on_startup: bool = True,
) -> FastAPI:
    cfg = settings or load_settings()
    if (
        str(cfg.environment).strip().lower() == "production"
        and str(cfg.database_url).strip().lower().startswith("sqlite:")
        and not bool(getattr(cfg, "allow_ephemeral_database", False))
    ):
        raise RuntimeError(
            "Production deployment requires durable PostgreSQL storage. "
            "Set OCULENS_DATABASE_URL to PostgreSQL; only set OCULENS_ALLOW_EPHEMERAL_DB=true "
            "for a deliberately ephemeral, non-sensitive demo."
        )
    db_repo = repo or DatabaseRepository(cfg.database_url, retention_days=cfg.retention_days)
    mgr = model_manager or ModelManager(cfg)
    svc = InferenceService(cfg, db_repo, mgr)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        purged = db_repo.purge_expired_records()
        if load_models_on_startup:
            load_status = mgr.load_models()
        else:
            load_status = {
                "classifier_loaded": mgr.classifier_loaded,
                "segmentation_loaded": mgr.segmentation_loaded,
            }
        db_repo.log_event(
            "INFO",
            "app_startup",
            "OcuLens AI backend initialized.",
            {"purged_expired_records": purged, **load_status},
        )
        logger.info("OcuLens AI backend started", extra={"extra_data": load_status})
        yield
        db_repo.log_event("INFO", "app_shutdown", "OcuLens AI backend shut down cleanly.")

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description=RESEARCH_DISCLAIMER,
        lifespan=lifespan,
    )
    app.add_middleware(
        SecurityAndRateLimitMiddleware,
        rate_limit_per_min=getattr(cfg, "rate_limit_per_min", 60),
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials="*" not in cfg.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.settings = cfg
    app.state.repo = db_repo
    app.state.models = mgr
    app.state.service = svc
    app.include_router(router)

    # Serve built React production bundle at "/" when frontend/dist exists (single-server mode)
    dist_dir = Path(__file__).resolve().parents[2] / "frontend" / "dist"
    if (dist_dir / "index.html").is_file():
        app.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="frontend")

    return app


app = create_app()
