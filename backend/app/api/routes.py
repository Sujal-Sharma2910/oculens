"""REST API routes for OcuLens AI Research Platform."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from backend.app.core.security import require_api_key
from fastapi.responses import Response

from backend.app.core.config import RESEARCH_DISCLAIMER
from backend.app.schemas.api_schemas import (
    AnalyzeResponse,
    CaseCreateRequest,
    CaseListResponse,
    CaseSummarySchema,
    DeleteResponse,
    OverviewStatsResponse,
    EvaluationsResponse,
    HealthResponse,
    HistoryListResponse,
    ModelsInfoResponse,
    SystemEventsResponse,
)
from backend.app.utils.image_validation import ImageValidationError

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(request: Request) -> HealthResponse:
    state = request.app.state
    db_ok = state.repo.ping()
    return HealthResponse(
        status="ok" if db_ok else "degraded",
        app_version=state.settings.app_version,
        environment=state.settings.environment,
        database_connected=db_ok,
        database_backend=state.repo.backend_name,
        device=state.models.device,
        classifier_loaded=state.models.classifier_loaded,
        segmentation_loaded=state.models.segmentation_loaded,
        dr_loaded=state.models.dr_loaded,
        uptime_seconds=state.models.uptime_seconds,
        total_inferences=state.models.total_inferences,
        total_errors=state.models.total_errors,
        avg_latency_ms=state.models.avg_latency_ms,
        store_uploaded_images=state.settings.store_uploaded_images,
        retention_days=state.settings.retention_days,
        disclaimer=RESEARCH_DISCLAIMER,
    )


@router.get("/api/v1/models", response_model=ModelsInfoResponse, tags=["Models"])
def get_models_info(request: Request) -> ModelsInfoResponse:
    state = request.app.state
    registered = state.repo.list_model_versions()
    active_cls_name = (state.models.classifier_meta or {}).get("checkpoint_name") or ""
    active_seg_name = (state.models.seg_meta or {}).get("checkpoint_name") or ""
    active_dr_name = (getattr(state.models, "dr_meta", None) or {}).get("checkpoint_name") or ""
    active_names = {active_seg_name, active_dr_name} | {s.strip() for s in active_cls_name.split("+") if s.strip()}
    for m in registered:
        m["active_in_memory"] = m["checkpoint_name"] in active_names
    return ModelsInfoResponse(
        device=state.models.device,
        classifier_loaded=state.models.classifier_loaded,
        segmentation_loaded=state.models.segmentation_loaded,
        dr_loaded=bool(getattr(state.models, "dr_loaded", False)),
        active_classifier=state.models.classifier_meta,
        active_segmentation=state.models.seg_meta,
        active_dr=getattr(state.models, "dr_meta", None),
        checkpoint_audit=getattr(state.models, "checkpoint_audits", []),
        registered_models=registered,
        disclaimer=RESEARCH_DISCLAIMER,
    )


@router.get("/api/v1/evaluations", response_model=EvaluationsResponse, tags=["Evaluations"])
def list_evaluations(
    request: Request,
    split_type: Optional[str] = Query(None, pattern="^(validation|calibration|official_test)$"),
) -> EvaluationsResponse:
    runs = request.app.state.repo.list_evaluation_runs(split_type=split_type)
    return EvaluationsResponse(total=len(runs), runs=runs, disclaimer=RESEARCH_DISCLAIMER)


@router.get("/api/v1/evaluations/curves", tags=["Evaluations"])
def get_evaluation_curves() -> dict:
    """Serve genuine ROC, Precision-Recall, Calibration curves, and Confusion Matrices from saved JSON reports."""
    repo_root = Path(__file__).resolve().parents[3]
    eval_dir = repo_root / "artifacts" / "evaluations"
    reports = []
    if eval_dir.exists():
        for jf in sorted(eval_dir.glob("*.json")):
            try:
                data = json.loads(jf.read_text(encoding="utf-8"))
                if isinstance(data, dict) and "cohorts" in data:
                    reports.append(data)
            except Exception:
                continue
    return {
        "total_reports": len(reports),
        "reports": reports,
        "note": (
            "Curves are computed strictly from real saved prediction CSVs via "
            "src/evaluation/multi_cohort_evaluator.py; no synthetic curves are ever generated."
        ),
        "disclaimer": RESEARCH_DISCLAIMER,
    }


@router.get("/api/v1/audit", tags=["Models"])
def get_model_audit(request: Request) -> dict:
    """Return live startup checkpoint integrity audits plus saved offline repository audit report."""
    state = request.app.state
    live_audits = list(getattr(state.models, "checkpoint_audits", []))
    offline_report = None
    repo_root = Path(__file__).resolve().parents[3]
    audit_path = repo_root / "artifacts" / "audit" / "model_audit_report.json"
    if audit_path.exists():
        try:
            offline_report = json.loads(audit_path.read_text(encoding="utf-8"))
        except Exception:
            offline_report = None
    return {
        "live_checkpoint_audits": live_audits,
        "all_live_verified": bool(live_audits) and all(a.get("status") == "verified" for a in live_audits),
        "live_audit_status": (
            "not_audited" if not live_audits else
            ("verified" if all(a.get("status") == "verified" for a in live_audits) else "attention_required")
        ),
        "offline_repository_audit": offline_report,
        "lockbox_summary": {
            "glaucoma_lockbox_sha256_hashes": 823,
            "dr_lockbox_sha256_hashes": 2190,
            "cross_split_exact_overlaps": 0,
        },
        "disclaimer": RESEARCH_DISCLAIMER,
    }


@router.get("/api/v1/evaluations/export", tags=["Evaluations"])
def export_evaluations(
    request: Request,
    format: str = Query("json", pattern="^(json|csv)$"),
    split_type: Optional[str] = Query(None, pattern="^(validation|calibration|official_test)$"),
) -> Response:
    runs = request.app.state.repo.list_evaluation_runs(split_type=split_type)
    if format == "csv":
        buf = io.StringIO()
        if runs:
            writer = csv.DictWriter(buf, fieldnames=list(runs[0].keys()))
            writer.writeheader()
            writer.writerows(runs)
        return Response(
            content=buf.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=oculens_evaluations.csv"},
        )
    return Response(
        content=json.dumps({"total": len(runs), "runs": runs, "disclaimer": RESEARCH_DISCLAIMER}, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": "attachment; filename=oculens_evaluations.json"},
    )


async def _handle_upload(
    request: Request,
    file: UploadFile,
    run_screening: bool,
    run_segmentation: bool,
    threshold: Optional[float],
    use_tta: bool,
    include_gradcam: bool,
    case_id: Optional[str] = None,
    eye_laterality: Optional[str] = None,
) -> AnalyzeResponse:
    max_bytes = int(request.app.state.settings.max_upload_bytes)
    chunks = []
    total_bytes = 0
    try:
        while True:
            chunk = await file.read(min(1024 * 1024, max_bytes + 1 - total_bytes))
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"Upload exceeds the configured {max_bytes // (1024 * 1024)} MB limit.",
                )
            chunks.append(chunk)
        raw_bytes = b"".join(chunks)
        out = request.app.state.service.run_analysis(
            raw_bytes=raw_bytes,
            content_type=file.content_type,
            run_screening=run_screening,
            run_segmentation=run_segmentation,
            threshold=threshold,
            use_tta=use_tta,
            include_gradcam=include_gradcam,
            case_id=case_id,
            eye_laterality=eye_laterality,
        )
        return AnalyzeResponse(**out)
    except ImageValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        await file.close()


@router.post("/api/v1/analyze", response_model=AnalyzeResponse, tags=["Inference"], dependencies=[Depends(require_api_key)])
async def analyze_fundus(
    request: Request,
    file: UploadFile = File(...),
    threshold: Optional[float] = Query(None, ge=0.01, le=0.99),
    use_tta: bool = Query(False, description="Enable 4-view flip Test-Time Augmentation"),
    include_gradcam: bool = Query(True, description="Include Grad-CAM model-attribution overlay"),
    include_segmentation: bool = Query(True, description="Run OD/OC U-Net segmentation if loaded"),
    case_id: Optional[str] = Query(None, description="Optional pseudonymous case ID to attach screening report"),
    eye_laterality: Optional[str] = Query(None, pattern="^(OD|OS|OU|Unspecified)$"),
) -> AnalyzeResponse:
    return await _handle_upload(
        request=request,
        file=file,
        run_screening=True,
        run_segmentation=include_segmentation,
        threshold=threshold,
        use_tta=use_tta,
        include_gradcam=include_gradcam,
        case_id=case_id,
        eye_laterality=eye_laterality,
    )


@router.post("/api/v1/predict", response_model=AnalyzeResponse, tags=["Inference"], dependencies=[Depends(require_api_key)])
async def predict_glaucoma(
    request: Request,
    file: UploadFile = File(...),
    threshold: Optional[float] = Query(None, ge=0.01, le=0.99),
    use_tta: bool = Query(False),
    include_gradcam: bool = Query(True),
) -> AnalyzeResponse:
    return await _handle_upload(
        request=request,
        file=file,
        run_screening=True,
        run_segmentation=False,
        threshold=threshold,
        use_tta=use_tta,
        include_gradcam=include_gradcam,
    )


@router.post("/api/v1/segment", response_model=AnalyzeResponse, tags=["Inference"], dependencies=[Depends(require_api_key)])
async def segment_optic_disc(
    request: Request,
    file: UploadFile = File(...),
) -> AnalyzeResponse:
    return await _handle_upload(
        request=request,
        file=file,
        run_screening=False,
        run_segmentation=True,
        threshold=None,
        use_tta=False,
        include_gradcam=False,
    )


@router.get("/api/v1/history", response_model=HistoryListResponse, tags=["History & Privacy"], dependencies=[Depends(require_api_key)])
def list_history(
    request: Request,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> HistoryListResponse:
    state = request.app.state
    state.repo.purge_expired_records()
    items = state.repo.list_inference_records(limit=limit, offset=offset)
    total = state.repo.count_inference_records()
    return HistoryListResponse(
        total=total,
        retention_days=state.settings.retention_days,
        store_uploaded_images=state.settings.store_uploaded_images,
        items=items,
    )


@router.delete("/api/v1/history/{request_id}", response_model=DeleteResponse, tags=["History & Privacy"], dependencies=[Depends(require_api_key)])
def delete_history_item(request: Request, request_id: str) -> DeleteResponse:
    deleted = request.app.state.repo.delete_inference_record(request_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Inference record '{request_id}' not found.")
    request.app.state.repo.log_event("INFO", "privacy_delete", f"Deleted inference metadata {request_id}")
    return DeleteResponse(deleted=True, deleted_count=1, message=f"Deleted inference record {request_id}.")


@router.delete("/api/v1/history", response_model=DeleteResponse, tags=["History & Privacy"], dependencies=[Depends(require_api_key)])
def clear_history(request: Request) -> DeleteResponse:
    count = request.app.state.repo.clear_inference_records()
    request.app.state.repo.log_event("INFO", "privacy_clear_all", f"Cleared {count} inference metadata records.")
    return DeleteResponse(deleted=True, deleted_count=count, message=f"Cleared {count} inference metadata record(s).")


@router.get("/api/v1/events", response_model=SystemEventsResponse, tags=["System"], dependencies=[Depends(require_api_key)])
def list_system_events(request: Request, limit: int = Query(50, ge=1, le=200)) -> SystemEventsResponse:
    return SystemEventsResponse(events=request.app.state.repo.list_events(limit=limit))

@router.get("/api/v1/overview", response_model=OverviewStatsResponse, tags=["System"])
def get_overview_stats(request: Request) -> OverviewStatsResponse:
    state = request.app.state
    stats = state.repo.get_overview_stats()
    return OverviewStatsResponse(
        **stats,
        auth_enabled=bool((getattr(state.settings, "api_key", "") or "").strip()) or bool(getattr(state.settings, "require_api_key_enabled", False)),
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


@router.get("/api/v1/cases", response_model=CaseListResponse, tags=["Case Management"], dependencies=[Depends(require_api_key)])
def list_cases(
    request: Request,
    q: Optional[str] = Query(None, description="Search by pseudonymous case_id, notes, or DR label"),
    status: Optional[str] = Query(None, pattern="^(open|screened|review_required|closed)$"),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> CaseListResponse:
    request.app.state.repo.purge_expired_records()
    total, items = request.app.state.repo.list_cases(search=q, status=status, limit=limit, offset=offset)
    return CaseListResponse(total=total, items=[CaseSummarySchema(**i) for i in items])


@router.get("/api/v1/cases/{case_id}", response_model=CaseSummarySchema, tags=["Case Management"], dependencies=[Depends(require_api_key)])
def get_case(request: Request, case_id: str) -> CaseSummarySchema:
    request.app.state.repo.purge_expired_records()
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
