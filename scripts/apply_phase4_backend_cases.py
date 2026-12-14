#!/usr/bin/env python3
"""
OcuLens AI — Phase 4 Backend Security, Rate Limiting, Migrations & Case Management Patcher.

Upgrades an existing OcuLens AI repository (Phase 2+3 applied) in-place with `.phase4.bak` backups:
  1. `backend/app/core/config.py`: adds `api_key` (`OCULENS_API_KEY`) & `rate_limit_per_min`.
  2. `backend/app/main.py`: adds `SecurityAndRateLimitMiddleware` (rate limiting + security headers).
  3. `backend/app/database/repository.py`: runs `schema_migrations` (`screening_cases` table) and
     adds pseudonymous Case CRUD + `get_overview_stats()`.
  4. `backend/app/schemas/api_schemas.py`: adds Case Management & Overview schemas.
  5. `backend/app/services/inference_service.py`: attaches optional `case_id` & report snapshot.
  6. `backend/app/api/routes.py`: adds `/api/v1/cases*`, `/api/v1/overview`, and `require_api_key` auth.
"""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(".").resolve()


def backup_once(path: Path) -> None:
    bak = path.with_suffix(path.suffix + ".phase4.bak")
    if not bak.exists():
        shutil.copy2(path, bak)


def patch_config() -> None:
    p = ROOT / "backend/app/core/config.py"
    src = p.read_text(encoding="utf-8")
    if "rate_limit_per_min" in src:
        print("[SKIP] backend/app/core/config.py already has Phase 4 security settings.")
        return
    backup_once(p)
    anchor = '    store_uploaded_images: bool = field(default_factory=lambda: _env_bool("OCULENS_STORE_IMAGES", False))'
    repl = (
        anchor
        + '\n    api_key: str = field(default_factory=lambda: os.environ.get("OCULENS_API_KEY", "").strip())'
        + '\n    rate_limit_per_min: int = field(default_factory=lambda: int(os.environ.get("OCULENS_RATE_LIMIT_PER_MIN", "60")))'
    )
    assert anchor in src, "store_uploaded_images anchor not found in config.py"
    p.write_text(src.replace(anchor, repl, 1), encoding="utf-8")
    print("[PATCHED] backend/app/core/config.py")


def patch_main() -> None:
    p = ROOT / "backend/app/main.py"
    src = p.read_text(encoding="utf-8")
    if "SecurityAndRateLimitMiddleware" in src:
        print("[SKIP] backend/app/main.py already has SecurityAndRateLimitMiddleware.")
        return
    backup_once(p)
    src = src.replace(
        "from backend.app.core.logging_config import get_logger",
        "from backend.app.core.logging_config import get_logger\nfrom backend.app.core.security import SecurityAndRateLimitMiddleware",
        1,
    )
    anchor = "    app.add_middleware(\n        CORSMiddleware,"
    repl = (
        "    app.add_middleware(\n"
        "        SecurityAndRateLimitMiddleware,\n"
        "        rate_limit_per_min=getattr(cfg, \"rate_limit_per_min\", 60),\n"
        "    )\n"
        "    app.add_middleware(\n"
        "        CORSMiddleware,"
    )
    assert anchor in src, "CORSMiddleware anchor not found in main.py"
    p.write_text(src.replace(anchor, repl, 1), encoding="utf-8")
    print("[PATCHED] backend/app/main.py")


def patch_repository() -> None:
    p = ROOT / "backend/app/database/repository.py"
    src = p.read_text(encoding="utf-8")
    if "def create_case(" in src:
        print("[SKIP] backend/app/database/repository.py already has Phase 4 case management.")
        return
    backup_once(p)

    # 1. Import run_migrations & uuid/re
    src = src.replace(
        "import threading\n",
        "import re\nimport threading\nimport uuid\n",
        1,
    )
    src = src.replace(
        "from typing import Any, Dict, List, Optional\n",
        "from typing import Any, Dict, List, Optional\n\nfrom backend.app.database.migrations import run_migrations\n",
        1,
    )

    # 2. Run migrations inside _init_schema
    init_anchor = "                for s in stmts:\n                    cur.execute(s)\n                conn.commit()"
    init_repl = (
        "                for s in stmts:\n"
        "                    cur.execute(s)\n"
        "                conn.commit()\n"
        "                run_migrations(conn, self.is_postgres)"
    )
    assert init_anchor in src, "_init_schema commit anchor not found in repository.py"
    src = src.replace(init_anchor, init_repl, 1)

    # 3. Append pseudonymous case CRUD + overview stats methods at end of DatabaseRepository
    case_methods = '''

    @staticmethod
    def _validate_case_id(case_id: Optional[str]) -> str:
        if not case_id or not case_id.strip():
            return f"OCL-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
        cleaned = case_id.strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]{3,40}", cleaned):
            raise ValueError("Pseudonymous case_id must be 3-40 alphanumeric, '_' or '-' characters.")
        return cleaned

    def create_case(
        self,
        case_id: Optional[str] = None,
        eye_laterality: str = "Unspecified",
        clinical_notes: str = "",
    ) -> Dict[str, Any]:
        cid = self._validate_case_id(case_id)
        lat = eye_laterality if eye_laterality in {"OD", "OS", "OU", "Unspecified"} else "Unspecified"
        notes = (clinical_notes or "").strip()[:500]
        now = datetime.now(timezone.utc)
        expires = now + timedelta(days=self.retention_days)
        now_s, exp_s = now.isoformat(), expires.isoformat()

        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(self._q("SELECT * FROM screening_cases WHERE case_id = ?"), (cid,))
                existing = cur.fetchone()
                if existing is not None:
                    return self._case_row_to_dict(dict(existing))
                cur.execute(
                    self._q(
                        f"""INSERT INTO screening_cases
                        (case_id, eye_laterality, status, clinical_notes, requires_human_review,
                         created_at, updated_at, expires_at)
                        VALUES ({self._ph(8)})"""
                    ),
                    (cid, lat, "open", notes, 0, now_s, now_s, exp_s),
                )
                conn.commit()
                cur.execute(self._q("SELECT * FROM screening_cases WHERE case_id = ?"), (cid,))
                row = cur.fetchone()
                return self._case_row_to_dict(dict(row))
            finally:
                conn.close()

    def _case_row_to_dict(self, r: Dict[str, Any]) -> Dict[str, Any]:
        snap = None
        if r.get("report_snapshot_json"):
            try:
                snap = json.loads(r["report_snapshot_json"])
            except Exception:
                snap = None
        return {
            "case_id": r["case_id"],
            "eye_laterality": r["eye_laterality"],
            "status": r["status"],
            "clinical_notes": r.get("clinical_notes") or "",
            "latest_request_id": r.get("latest_request_id"),
            "quality_grade": r.get("quality_grade"),
            "glaucoma_probability": r.get("glaucoma_probability"),
            "dr_grade_label": r.get("dr_grade_label"),
            "requires_human_review": bool(r.get("requires_human_review")),
            "report_snapshot": snap,
            "created_at": r["created_at"],
            "updated_at": r["updated_at"],
            "expires_at": r["expires_at"],
        }

    def update_case_from_analysis(
        self,
        case_id: str,
        analysis_out: Dict[str, Any],
    ) -> Dict[str, Any]:
        cid = self._validate_case_id(case_id)
        self.create_case(case_id=cid)
        screening = analysis_out.get("screening") or {}
        dr = analysis_out.get("diabetic_retinopathy") or {}
        seg = analysis_out.get("segmentation") or {}
        qa = screening.get("quality_diagnostics") or {}
        unc = screening.get("uncertainty") or {}

        requires_review = bool(
            screening.get("abstained")
            or unc.get("requires_human_review")
            or (dr.get("icdr_grade") is not None and int(dr["icdr_grade"]) >= 2)
        )
        status = "review_required" if requires_review else "screened"
        quality_grade = qa.get("grade") or ("good" if qa.get("suitable", True) else "unusable")
        glaucoma_prob = screening.get("calibrated_probability")
        dr_label = dr.get("icdr_grade_label")

        snapshot = {
            "case_id": cid,
            "request_id": analysis_out.get("request_id"),
            "analysis_date": datetime.now(timezone.utc).isoformat(),
            "image_sha256": analysis_out.get("image_sha256"),
            "image_dimensions": f"{analysis_out.get('image_width')}x{analysis_out.get('image_height')}",
            "quality_assessment": {
                "suitable": qa.get("suitable", True),
                "grade": quality_grade,
                "laplacian_var": qa.get("laplacian_var"),
                "fg_mean_luma": qa.get("fg_mean_luma"),
                "rms_contrast": qa.get("rms_contrast"),
                "issues": qa.get("issues", []),
            },
            "glaucoma_screening": {
                "model_version": screening.get("model_version"),
                "calibrated_probability": glaucoma_prob,
                "screening_category": screening.get("screening_category"),
                "abstained": screening.get("abstained"),
                "confidence_tier": unc.get("confidence_tier"),
                "requires_human_review": unc.get("requires_human_review"),
                "review_reasons": unc.get("review_reasons", []),
            } if screening else None,
            "diabetic_retinopathy": {
                "model_version": dr.get("model_version"),
                "icdr_grade": dr.get("icdr_grade"),
                "icdr_grade_label": dr_label,
                "referable_dr_probability": dr.get("referable_dr_probability"),
                "vt_dr_probability": dr.get("vt_dr_probability"),
            } if dr else None,
            "optic_disc_morphology": seg.get("morphology") if seg else None,
            "recommendation": (
                "Refer for qualified ophthalmologist evaluation and repeat imaging if quality flagged."
                if requires_review
                else "No elevated AI screening flag detected; routine clinical follow-up as clinically indicated."
            ),
            "disclaimer": analysis_out.get("disclaimer"),
        }

        now_s = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(
                    self._q(
                        """UPDATE screening_cases
                        SET status = ?, latest_request_id = ?, quality_grade = ?,
                            glaucoma_probability = ?, dr_grade_label = ?,
                            requires_human_review = ?, report_snapshot_json = ?, updated_at = ?
                        WHERE case_id = ?"""
                    ),
                    (
                        status,
                        analysis_out.get("request_id"),
                        quality_grade,
                        glaucoma_prob,
                        dr_label,
                        1 if requires_review else 0,
                        json.dumps(snapshot),
                        now_s,
                        cid,
                    ),
                )
                conn.commit()
                cur.execute(self._q("SELECT * FROM screening_cases WHERE case_id = ?"), (cid,))
                return self._case_row_to_dict(dict(cur.fetchone()))
            finally:
                conn.close()

    def list_cases(
        self,
        search: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[int, List[Dict[str, Any]]]:
        where = []
        params: List[Any] = []
        if status and status.strip():
            where.append("status = ?")
            params.append(status.strip())
        if search and search.strip():
            like = f"%{search.strip()}%"
            where.append("(case_id LIKE ? OR clinical_notes LIKE ? OR dr_grade_label LIKE ?)")
            params.extend([like, like, like])
        clause = f"WHERE {' AND '.join(where)}" if where else ""

        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(self._q(f"SELECT COUNT(*) AS cnt FROM screening_cases {clause}"), tuple(params))
                row = cur.fetchone()
                total = int(row["cnt"] if isinstance(row, dict) else row[0])
                cur.execute(
                    self._q(
                        f"SELECT * FROM screening_cases {clause} ORDER BY updated_at DESC LIMIT ? OFFSET ?"
                    ),
                    tuple(params + [int(limit), int(offset)]),
                )
                items = [self._case_row_to_dict(dict(r)) for r in cur.fetchall()]
                return total, items
            finally:
                conn.close()

    def get_case(self, case_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(self._q("SELECT * FROM screening_cases WHERE case_id = ?"), (case_id,))
                row = cur.fetchone()
                return self._case_row_to_dict(dict(row)) if row is not None else None
            finally:
                conn.close()

    def delete_case(self, case_id: str) -> bool:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(self._q("DELETE FROM screening_cases WHERE case_id = ?"), (case_id,))
                conn.commit()
                return cur.rowcount > 0
            finally:
                conn.close()

    def get_overview_stats(self) -> Dict[str, Any]:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute("SELECT COUNT(*) AS cnt FROM inference_records")
                total_inf = int((cur.fetchone()["cnt"] if self.is_postgres else cur.fetchone()[0]) if False else 0)
                cur.execute("SELECT COUNT(*) AS cnt, SUM(CASE WHEN abstained = 1 THEN 1 ELSE 0 END) AS abs_cnt, AVG(latency_ms) AS avg_lat FROM inference_records")
                inf_row = dict(cur.fetchone())
                cur.execute("SELECT COUNT(*) AS cnt, SUM(CASE WHEN requires_human_review = 1 THEN 1 ELSE 0 END) AS rev_cnt FROM screening_cases")
                case_row = dict(cur.fetchone())
                cur.execute("SELECT COUNT(*) AS cnt FROM model_versions")
                mv_row = dict(cur.fetchone())
                cur.execute("SELECT COUNT(*) AS cnt FROM evaluation_runs")
                ev_row = dict(cur.fetchone())
                return {
                    "total_screenings": int(inf_row.get("cnt") or 0),
                    "abstained_count": int(inf_row.get("abs_cnt") or 0),
                    "avg_db_latency_ms": round(float(inf_row.get("avg_lat") or 0.0), 2),
                    "total_cases": int(case_row.get("cnt") or 0),
                    "review_required_cases": int(case_row.get("rev_cnt") or 0),
                    "registered_models_count": int(mv_row.get("cnt") or 0),
                    "evaluation_runs_count": int(ev_row.get("cnt") or 0),
                }
            finally:
                conn.close()
'''
    src = src.rstrip() + case_methods
    p.write_text(src, encoding="utf-8")
    print("[PATCHED] backend/app/database/repository.py")


def patch_api_schemas() -> None:
    p = ROOT / "backend/app/schemas/api_schemas.py"
    src = p.read_text(encoding="utf-8")
    if "class CaseCreateRequest" in src:
        print("[SKIP] backend/app/schemas/api_schemas.py already has Case schemas.")
        return
    backup_once(p)

    src = src.replace(
        "class AnalyzeResponse(BaseModel):\n    request_id: str",
        "class AnalyzeResponse(BaseModel):\n    request_id: str\n    case_id: Optional[str] = None",
        1,
    )

    extra_schemas = '''

class CaseCreateRequest(BaseModel):
    case_id: Optional[str] = Field(None, description="Optional pseudonymous ID (3-40 chars, alphanumeric/_/-); auto-generated if omitted.")
    eye_laterality: str = Field("Unspecified", pattern="^(OD|OS|OU|Unspecified)$")
    clinical_notes: str = Field("", max_length=500)


class CaseSummarySchema(BaseModel):
    case_id: str
    eye_laterality: str
    status: str
    clinical_notes: str
    latest_request_id: Optional[str] = None
    quality_grade: Optional[str] = None
    glaucoma_probability: Optional[float] = None
    dr_grade_label: Optional[str] = None
    requires_human_review: bool
    report_snapshot: Optional[Dict[str, Any]] = None
    created_at: str
    updated_at: str
    expires_at: str


class CaseListResponse(BaseModel):
    total: int
    items: List[CaseSummarySchema]


class OverviewStatsResponse(BaseModel):
    total_screenings: int
    abstained_count: int
    avg_db_latency_ms: float
    total_cases: int
    review_required_cases: int
    registered_models_count: int
    evaluation_runs_count: int
    auth_enabled: bool
    rate_limit_per_min: int
    disclaimer: str
'''
    src = src.rstrip() + extra_schemas
    p.write_text(src, encoding="utf-8")
    print("[PATCHED] backend/app/schemas/api_schemas.py")


def patch_inference_service() -> None:
    p = ROOT / "backend/app/services/inference_service.py"
    src = p.read_text(encoding="utf-8")
    if "case_id: Optional[str] = None" in src:
        print("[SKIP] backend/app/services/inference_service.py already supports case_id.")
        return
    backup_once(p)

    src = src.replace(
        "        include_gradcam: bool = True,\n    ) -> Dict[str, Any]:",
        "        include_gradcam: bool = True,\n        case_id: Optional[str] = None,\n    ) -> Dict[str, Any]:",
        1,
    )
    anchor = '        return {\n            "request_id": request_id,'
    repl = (
        '        response_payload = {\n'
        '            "request_id": request_id,\n'
        '            "case_id": case_id,'
    )
    assert anchor in src, "return payload anchor not found in inference_service.py"
    src = src.replace(anchor, repl, 1)

    end_anchor = '            "disclaimer": RESEARCH_DISCLAIMER,\n        }'
    end_repl = (
        '            "disclaimer": RESEARCH_DISCLAIMER,\n'
        '        }\n'
        '        if case_id:\n'
        '            updated_case = self.repo.update_case_from_analysis(case_id, response_payload)\n'
        '            response_payload["case_id"] = updated_case["case_id"]\n'
        '        return response_payload'
    )
    assert end_anchor in src, "end_anchor not found in inference_service.py"
    src = src.replace(end_anchor, end_repl, 1)
    p.write_text(src, encoding="utf-8")
    print("[PATCHED] backend/app/services/inference_service.py")


def patch_routes() -> None:
    p = ROOT / "backend/app/api/routes.py"
    src = p.read_text(encoding="utf-8")
    if "/api/v1/cases" in src:
        print("[SKIP] backend/app/api/routes.py already has Phase 4 routes & auth.")
        return
    backup_once(p)

    src = src.replace(
        "from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile",
        "from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile\nfrom backend.app.core.security import require_api_key",
        1,
    )
    src = src.replace(
        "    AnalyzeResponse,\n    DeleteResponse,",
        "    AnalyzeResponse,\n    CaseCreateRequest,\n    CaseListResponse,\n    CaseSummarySchema,\n    DeleteResponse,\n    OverviewStatsResponse,",
        1,
    )

    # Wire case_id into _handle_upload and /api/v1/analyze
    src = src.replace(
        "    include_gradcam: bool,\n) -> AnalyzeResponse:",
        "    include_gradcam: bool,\n    case_id: Optional[str] = None,\n) -> AnalyzeResponse:",
        1,
    )
    src = src.replace(
        "            include_gradcam=include_gradcam,\n        )",
        "            include_gradcam=include_gradcam,\n            case_id=case_id,\n        )",
        1,
    )
    src = src.replace(
        "    except ImageValidationError as exc:\n        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc",
        "    except ValueError as exc:\n        raise HTTPException(status_code=400, detail=str(exc)) from exc\n    except ImageValidationError as exc:\n        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc",
        1,
    )

    # Protect inference & destructive routes with require_api_key
    src = src.replace(
        '@router.post("/api/v1/analyze", response_model=AnalyzeResponse, tags=["Inference"])',
        '@router.post("/api/v1/analyze", response_model=AnalyzeResponse, tags=["Inference"], dependencies=[Depends(require_api_key)])',
        1,
    )
    src = src.replace(
        '    include_segmentation: bool = Query(True, description="Run OD/OC U-Net segmentation if loaded"),\n) -> AnalyzeResponse:',
        '    include_segmentation: bool = Query(True, description="Run OD/OC U-Net segmentation if loaded"),\n    case_id: Optional[str] = Query(None, description="Optional pseudonymous case ID to attach screening report"),\n) -> AnalyzeResponse:',
        1,
    )
    src = src.replace(
        "        include_gradcam=include_gradcam,\n    )\n\n\n@router.post(\"/api/v1/predict\"",
        "        include_gradcam=include_gradcam,\n        case_id=case_id,\n    )\n\n\n@router.post(\"/api/v1/predict\"",
        1,
    )
    src = src.replace(
        '@router.post("/api/v1/predict", response_model=AnalyzeResponse, tags=["Inference"])',
        '@router.post("/api/v1/predict", response_model=AnalyzeResponse, tags=["Inference"], dependencies=[Depends(require_api_key)])',
        1,
    )
    src = src.replace(
        '@router.post("/api/v1/segment", response_model=AnalyzeResponse, tags=["Inference"])',
        '@router.post("/api/v1/segment", response_model=AnalyzeResponse, tags=["Inference"], dependencies=[Depends(require_api_key)])',
        1,
    )
    src = src.replace(
        '@router.delete("/api/v1/history/{request_id}", response_model=DeleteResponse, tags=["History & Privacy"])',
        '@router.delete("/api/v1/history/{request_id}", response_model=DeleteResponse, tags=["History & Privacy"], dependencies=[Depends(require_api_key)])',
        1,
    )
    src = src.replace(
        '@router.delete("/api/v1/history", response_model=DeleteResponse, tags=["History & Privacy"])',
        '@router.delete("/api/v1/history", response_model=DeleteResponse, tags=["History & Privacy"], dependencies=[Depends(require_api_key)])',
        1,
    )

    case_routes = '''

@router.get("/api/v1/overview", response_model=OverviewStatsResponse, tags=["System"])
def get_overview_stats(request: Request) -> OverviewStatsResponse:
    state = request.app.state
    stats = state.repo.get_overview_stats()
    return OverviewStatsResponse(
        **stats,
        auth_enabled=bool((getattr(state.settings, "api_key", "") or "").strip()),
        rate_limit_per_min=int(getattr(state.settings, "rate_limit_per_min", 60)),
        disclaimer=RESEARCH_DISCLAIMER,
    )


@router.post("/api/v1/cases", response_model=CaseSummarySchema, tags=["Case Management"], dependencies=[Depends(require_api_key)])
def create_case(request: Request, body: CaseCreateRequest) -> CaseSummarySchema:
    try:
        rec = request.app.state.repo.create_case(
            case_id=body.case_id,
            eye_laterality=body.eye_laterality,
            clinical_notes=body.clinical_notes,
        )
        return CaseSummarySchema(**rec)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/api/v1/cases", response_model=CaseListResponse, tags=["Case Management"])
def list_cases(
    request: Request,
    q: Optional[str] = Query(None, description="Search by pseudonymous case_id, notes, or DR label"),
    status: Optional[str] = Query(None, pattern="^(open|screened|review_required|closed)$"),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> CaseListResponse:
    total, items = request.app.state.repo.list_cases(search=q, status=status, limit=limit, offset=offset)
    return CaseListResponse(total=total, items=[CaseSummarySchema(**i) for i in items])


@router.get("/api/v1/cases/{case_id}", response_model=CaseSummarySchema, tags=["Case Management"])
def get_case(request: Request, case_id: str) -> CaseSummarySchema:
    rec = request.app.state.repo.get_case(case_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found.")
    return CaseSummarySchema(**rec)


@router.delete("/api/v1/cases/{case_id}", response_model=DeleteResponse, tags=["Case Management"], dependencies=[Depends(require_api_key)])
def delete_case(request: Request, case_id: str) -> DeleteResponse:
    deleted = request.app.state.repo.delete_case(case_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found.")
    return DeleteResponse(deleted=True, deleted_count=1, message=f"Deleted pseudonymous case {case_id}.")
'''
    src = src.rstrip() + case_routes
    p.write_text(src, encoding="utf-8")
    print("[PATCHED] backend/app/api/routes.py")


def main() -> None:
    patch_config()
    patch_main()
    patch_repository()
    patch_api_schemas()
    patch_inference_service()
    patch_routes()
    print("\nPhase 4 Backend Security, Migrations & Case Management applied successfully.")


if __name__ == "__main__":
    main()
