"""Automated tests for Phase 4 Backend Security, Rate Limiting, Migrations & Case Management."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.core.security import SlidingWindowRateLimiter
from backend.app.database.repository import DatabaseRepository
from backend.app.main import create_app


def _make_app(tmp_path: Path, api_key: str = "", rate_limit: int = 60):
    db_path = tmp_path / "phase4_test.db"
    cfg = Settings(
        database_url=f"sqlite:///{db_path}",
        api_key=api_key,
        rate_limit_per_min=rate_limit,
    )
    repo = DatabaseRepository(cfg.database_url, retention_days=30)
    app = create_app(settings=cfg, repo=repo, load_models_on_startup=False)
    return app, repo


def test_pseudonymous_case_crud_and_report_snapshot(tmp_path: Path) -> None:
    app, repo = _make_app(tmp_path)
    client = TestClient(app)

    # Create pseudonymous case
    resp = client.post(
        "/api/v1/cases",
        json={"case_id": "OCL-TEST-001", "eye_laterality": "OD", "clinical_notes": "Baseline optic disc check"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["case_id"] == "OCL-TEST-001"
    assert data["status"] == "open"

    # Attach mock analysis output via repository snapshot updater
    updated = repo.update_case_from_analysis(
        "OCL-TEST-001",
        {
            "request_id": "req-123",
            "image_sha256": "deadbeef",
            "image_width": 512,
            "image_height": 512,
            "screening": {
                "model_version": "ens_004_005d_005e",
                "calibrated_probability": 0.74,
                "screening_category": "elevated_screening_score",
                "abstained": False,
                "quality_diagnostics": {"suitable": True, "grade": "good", "issues": []},
                "uncertainty": {"confidence_tier": "moderate", "requires_human_review": True, "review_reasons": ["Elevated score"]},
            },
            "disclaimer": "Research prototype only.",
        },
    )
    assert updated["status"] == "review_required"
    assert updated["report_snapshot"]["case_id"] == "OCL-TEST-001"

    # Search & fetch via API
    lst = client.get("/api/v1/cases", params={"q": "OCL-TEST"})
    assert lst.status_code == 200
    assert lst.json()["total"] == 1

    get_one = client.get("/api/v1/cases/OCL-TEST-001")
    assert get_one.status_code == 200
    assert get_one.json()["requires_human_review"] is True

    # Overview stats reflect real DB state
    ov = client.get("/api/v1/overview")
    assert ov.status_code == 200
    assert ov.json()["total_cases"] == 1
    assert ov.json()["review_required_cases"] == 1

    # Delete case
    d = client.delete("/api/v1/cases/OCL-TEST-001")
    assert d.status_code == 200
    assert client.get("/api/v1/cases/OCL-TEST-001").status_code == 404


def test_api_key_authentication_enforcement(tmp_path: Path) -> None:
    app, _ = _make_app(tmp_path, api_key="secret-oculens-key")
    client = TestClient(app)

    # Public read endpoints remain accessible
    assert client.get("/health").status_code == 200
    assert client.get("/api/v1/overview").json()["auth_enabled"] is True

    # Protected write endpoint rejects missing or wrong key
    r_no_key = client.post("/api/v1/cases", json={"eye_laterality": "OS"})
    assert r_no_key.status_code == 401

    r_bad_key = client.post(
        "/api/v1/cases",
        json={"eye_laterality": "OS"},
        headers={"X-API-Key": "wrong-key"},
    )
    assert r_bad_key.status_code == 401

    # Valid X-API-Key or Bearer token succeeds
    r_ok_1 = client.post(
        "/api/v1/cases",
        json={"eye_laterality": "OS"},
        headers={"X-API-Key": "secret-oculens-key"},
    )
    assert r_ok_1.status_code == 200

    r_ok_2 = client.post(
        "/api/v1/cases",
        json={"eye_laterality": "OD"},
        headers={"Authorization": "Bearer secret-oculens-key"},
    )
    assert r_ok_2.status_code == 200


def test_rate_limiter_blocks_excess_requests(tmp_path: Path) -> None:
    limiter = SlidingWindowRateLimiter(max_requests_per_minute=2)
    assert limiter.check("1.2.3.4")[0] is True
    assert limiter.check("1.2.3.4")[0] is True
    allowed, rem, retry = limiter.check("1.2.3.4")
    assert allowed is False and rem == 0 and retry >= 1

    app, _ = _make_app(tmp_path, rate_limit=2)
    client = TestClient(app)
    assert client.get("/api/v1/overview").status_code == 200
    assert client.get("/api/v1/overview").status_code == 200
    r3 = client.get("/api/v1/overview")
    assert r3.status_code == 429
    assert "Retry-After" in r3.headers
