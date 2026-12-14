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

    # Protected case/history read and write endpoints reject missing credentials.
    assert client.get("/api/v1/cases").status_code == 401
    assert client.get("/api/v1/cases/OCL-DOES-NOT-EXIST").status_code == 401
    assert client.get("/api/v1/history").status_code == 401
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
    assert client.get("/api/v1/cases", headers={"X-API-Key": "secret-oculens-key"}).status_code == 200
    assert client.get(
        f"/api/v1/cases/{r_ok_1.json()['case_id']}",
        headers={"X-API-Key": "secret-oculens-key"},
    ).status_code == 200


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


def test_production_protected_endpoints_fail_closed_without_key(tmp_path: Path) -> None:
    db_path = tmp_path / "production_guard.db"
    cfg = Settings(
        environment="production",
        database_url=f"sqlite:///{db_path}",
        allow_ephemeral_database=True,
        require_api_key_enabled=True,
        allow_public_demo=False,
    )
    repo = DatabaseRepository(cfg.database_url, retention_days=30)
    app = create_app(settings=cfg, repo=repo, load_models_on_startup=False)
    client = TestClient(app)

    assert client.get("/health").status_code == 200
    protected = client.get("/api/v1/cases")
    assert protected.status_code == 503
    assert "OCULENS_API_KEY" in protected.json()["detail"]


def test_empty_live_audit_is_not_reported_as_verified(tmp_path: Path) -> None:
    app, _ = _make_app(tmp_path)
    client = TestClient(app)
    response = client.get("/api/v1/audit")
    assert response.status_code == 200
    body = response.json()
    assert body["live_checkpoint_audits"] == []
    assert body["all_live_verified"] is False
    assert body["live_audit_status"] == "not_audited"


def test_bilateral_case_keeps_independent_eye_snapshots(tmp_path: Path) -> None:
    app, repo = _make_app(tmp_path)
    repo.create_case(case_id="OCL-BILAT-001", eye_laterality="OU")

    def output(request_id: str, probability: float, requires_review: bool) -> dict:
        return {
            "request_id": request_id,
            "image_sha256": request_id * 4,
            "image_width": 512,
            "image_height": 512,
            "screening": {
                "model_version": "test-model",
                "calibrated_probability": probability,
                "screening_category": "elevated_screening_score" if requires_review else "below_threshold_screening_score",
                "abstained": False,
                "quality_diagnostics": {"suitable": True, "grade": "good", "issues": []},
                "uncertainty": {"requires_human_review": requires_review, "review_reasons": []},
            },
            "disclaimer": "Research prototype only.",
        }

    repo.update_case_from_analysis("OCL-BILAT-001", output("OD-REQUEST", 0.72, True), eye_laterality="OD")
    updated = repo.update_case_from_analysis("OCL-BILAT-001", output("OS-REQUEST", 0.18, False), eye_laterality="OS")

    assert updated["eye_laterality"] == "OU"
    assert updated["status"] == "review_required"
    reports = updated["report_snapshot"]["eye_reports"]
    assert reports["OD"]["request_id"] == "OD-REQUEST"
    assert reports["OS"]["request_id"] == "OS-REQUEST"
    assert updated["report_snapshot"]["latest_eye_laterality"] == "OS"


def test_retention_purges_expired_screening_cases(tmp_path: Path) -> None:
    app, repo = _make_app(tmp_path)
    repo.create_case(case_id="OCL-EXPIRED-001")
    with repo._connect() as conn:
        cur = conn.cursor()
        cur.execute("UPDATE screening_cases SET expires_at = ? WHERE case_id = ?", ("2000-01-01T00:00:00+00:00", "OCL-EXPIRED-001"))
        conn.commit()

    assert repo.purge_expired_records() == 1
    assert repo.get_case("OCL-EXPIRED-001") is None


def test_upload_size_is_rejected_before_image_decode(tmp_path: Path) -> None:
    db_path = tmp_path / "upload_limit.db"
    cfg = Settings(database_url=f"sqlite:///{db_path}", max_upload_bytes=128)
    repo = DatabaseRepository(cfg.database_url, retention_days=30)
    app = create_app(settings=cfg, repo=repo, load_models_on_startup=False)
    client = TestClient(app)
    response = client.post("/api/v1/predict", files={"file": ("large.png", b"x" * 129, "image/png")})
    assert response.status_code == 413


def test_existing_seed_metadata_is_updated_with_reproducibility_status(tmp_path: Path) -> None:
    db_path = tmp_path / "seed_refresh.db"
    db_url = f"sqlite:///{db_path}"
    repo = DatabaseRepository(db_url, retention_days=30)
    with repo._connect() as conn:
        conn.execute(
            "UPDATE model_versions SET status = ? WHERE version_tag = ?",
            ("production_champion_glaucoma_ensemble", "ens_004_005d_005e"),
        )
        conn.execute(
            "UPDATE evaluation_runs SET operating_point_note = ? WHERE run_name = ?",
            ("Old note", "ens_004_005d_005e_chaksu_official_test"),
        )
        conn.commit()

    refreshed = DatabaseRepository(db_url, retention_days=30)
    versions = {v["version_tag"]: v for v in refreshed.list_model_versions()}
    assert versions["ens_004_005d_005e"]["status"] == "research_candidate_reproducibility_pending"

    with refreshed._connect() as conn:
        row = conn.execute(
            "SELECT operating_point_note FROM evaluation_runs WHERE run_name = ?",
            ("ens_004_005d_005e_chaksu_official_test",),
        ).fetchone()
    assert "not bundled" in row["operating_point_note"]


def test_production_settings_default_to_api_key_enforcement(monkeypatch) -> None:
    monkeypatch.delenv("OCULENS_REQUIRE_API_KEY", raising=False)
    assert Settings(environment="production").require_api_key_enabled is True
    assert Settings(environment="development").require_api_key_enabled is False
