"""Phase 6 & 7 End-to-End Integration & Verification Suite."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.database.repository import DatabaseRepository
from backend.app.main import create_app


def _client(tmp_path: Path, api_key: str = "") -> TestClient:
    cfg = Settings(
        database_url=f"sqlite:///{tmp_path / 'e2e.db'}",
        api_key=api_key,
        rate_limit_per_min=100,
    )
    repo = DatabaseRepository(cfg.database_url, retention_days=30)
    app = create_app(settings=cfg, repo=repo, load_models_on_startup=False)
    return TestClient(app)


def test_full_e2e_api_contract_and_error_states(tmp_path: Path) -> None:
    client = _client(tmp_path)

    # 1. Health & Overview
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"
    assert h.json()["store_uploaded_images"] is False

    ov = client.get("/api/v1/overview")
    assert ov.status_code == 200
    assert ov.json()["registered_models_count"] >= 5

    # 2. Models, Audit, Evaluations & Curves
    m = client.get("/api/v1/models")
    assert m.status_code == 200
    tags = {x["version_tag"] for x in m.json()["registered_models"]}
    assert {"ens_004_005d_005e", "exp006b_dr_multicenter_convnext_tiny_512_v1", "od-oc-unet-256-chaksu-v1"}.issubset(tags)

    aud = client.get("/api/v1/audit")
    assert aud.status_code == 200
    assert aud.json()["all_live_verified"] is False
    assert aud.json()["lockbox_summary"]["cross_split_exact_overlaps"] == 0

    ev = client.get("/api/v1/evaluations")
    assert ev.status_code == 200
    assert ev.json()["total"] >= 9

    crv = client.get("/api/v1/evaluations/curves")
    assert crv.status_code == 200
    assert "reports" in crv.json()

    # 3. Invalid / Corrupted upload handling (returns 400 / 415 / 503 cleanly, never 500)
    r_bad_mime = client.post(
        "/api/v1/analyze",
        files={"file": ("bad.pdf", b"%PDF-1.4", "application/pdf")},
    )
    assert r_bad_mime.status_code == 415

    r_corrupt = client.post(
        "/api/v1/analyze",
        files={"file": ("corrupt.jpg", b"not-an-image", "image/jpeg")},
    )
    assert r_corrupt.status_code == 400
