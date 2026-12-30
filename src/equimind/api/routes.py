"""REST API routes for multi-turn support pipeline, dual-branch models, audit, feedback, and eval."""

from __future__ import annotations

import csv
import io
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import PlainTextResponse
from sqlalchemy import func, select, text

from equimind import __version__
from equimind.api.deps import AppContainer, get_container, verify_api_key
from equimind.api.schemas import (
    AuditSummaryResponse,
    AuditTraceListResponse,
    AuditTraceSummaryItem,
    EvaluationReportResponse,
    HealthResponse,
    ModelListResponse,
)
from equimind.db.models import AuditTraceRecord
from equimind.db.repository import (
    build_session_history,
    compute_audit_summary,
    compute_feedback_summary,
    get_audit_trace,
    get_session_traces,
    list_audit_traces,
    list_evaluation_reports,
    list_feedback,
    list_sessions,
    save_audit_trace,
    save_feedback,
    upsert_model_metadata,
)
from equimind.domain.schemas import (
    FeedbackSubmission,
    HeterogeneousInput,
    InputAgentResult,
    PipelineTrace,
)
from equimind.eval.benchmark import analyze_routing_shift

router = APIRouter(prefix="/api/v1")


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health_check(container: AppContainer = Depends(get_container)) -> HealthResponse:
    db_status = "ok"
    try:
        with container.db.session() as session:
            session.execute(text("SELECT 1"))
    except Exception as exc:
        db_status = f"error: {type(exc).__name__}"

    active = container.input_agent.artifact
    active_phys = container.input_agent.phys_artifact
    return HealthResponse(
        status="ok" if db_status == "ok" else "degraded",
        version=__version__,
        environment=container.settings.env,
        database=db_status,
        classifier_loaded=(active is not None or active_phys is not None),
        active_model_id=active.metadata.model_id if active else None,
        active_phys_model_id=active_phys.metadata.model_id if active_phys else None,
        active_model_sha256=active.metadata.artifact_sha256 if active else None,
        llm_provider=container.settings.llm_provider,
        llm_configured=container.llm_configured,
        judge_model=container.settings.resolved_judge_model,
        output_model=container.settings.resolved_output_model,
        auth_required=container.settings.api_key is not None,
    )


@router.post(
    "/support/analyze",
    response_model=PipelineTrace,
    dependencies=[Depends(verify_api_key)],
    tags=["pipeline"],
)
async def analyze_support_turn(
    payload: HeterogeneousInput,
    container: AppContainer = Depends(get_container),
) -> PipelineTrace:
    """Execute the full hybrid pipeline (auto-loading session history when session_id is set)."""
    turn_index: int | None = None
    if payload.session_id:
        with container.db.session() as session:
            stored_history, turn_index = build_session_history(session, payload.session_id)
        if not payload.history and stored_history:
            payload = payload.model_copy(update={"history": stored_history})

    trace = await container.orchestrator.process(payload, turn_index=turn_index)
    with container.db.session() as session:
        save_audit_trace(session, trace)
    return trace


@router.post(
    "/input-agent/classify",
    response_model=InputAgentResult,
    dependencies=[Depends(verify_api_key)],
    tags=["agents"],
)
def classify_input_only(
    payload: HeterogeneousInput,
    container: AppContainer = Depends(get_container),
) -> InputAgentResult:
    """Independently run Agent 1 (single or dual-branch) without calling an LLM."""
    return container.input_agent.run(payload)


@router.get(
    "/sessions",
    dependencies=[Depends(verify_api_key)],
    tags=["sessions"],
)
def get_sessions(
    limit: int = Query(default=50, ge=1, le=200),
    container: AppContainer = Depends(get_container),
) -> list[dict[str, Any]]:
    with container.db.session() as session:
        return list_sessions(session, limit=limit)


@router.get(
    "/sessions/{session_id}/turns",
    dependencies=[Depends(verify_api_key)],
    tags=["sessions"],
)
def get_session_turns(
    session_id: str,
    container: AppContainer = Depends(get_container),
) -> list[dict[str, Any]]:
    with container.db.session() as session:
        rows = get_session_traces(session, session_id)
    return [dict(r.trace_json) for r in rows]


@router.post(
    "/feedback",
    dependencies=[Depends(verify_api_key)],
    tags=["feedback"],
)
def submit_feedback(
    submission: FeedbackSubmission,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    with container.db.session() as session:
        record = save_feedback(session, submission)
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Trace '{submission.trace_id}' not found.",
            )
        return {
            "feedback_id": record.feedback_id,
            "trace_id": record.trace_id,
            "routing_mode": record.routing_mode,
            "satisfaction_score": record.satisfaction_score,
            "helpfulness_score": record.helpfulness_score,
            "empathy_score": record.empathy_score,
            "perceived_relevance": record.perceived_relevance,
        }


@router.get(
    "/feedback/summary",
    dependencies=[Depends(verify_api_key)],
    tags=["feedback"],
)
def get_feedback_summary(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    with container.db.session() as session:
        return compute_feedback_summary(session)


@router.get(
    "/feedback/export.csv",
    response_class=PlainTextResponse,
    dependencies=[Depends(verify_api_key)],
    tags=["feedback"],
)
def export_feedback_csv(container: AppContainer = Depends(get_container)) -> PlainTextResponse:
    with container.db.session() as session:
        rows = list_feedback(session)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "feedback_id",
            "trace_id",
            "created_at",
            "session_id",
            "routing_mode",
            "selected_strategy",
            "satisfaction_score",
            "helpfulness_score",
            "empathy_score",
            "perceived_relevance",
            "comment",
        ]
    )
    for r in rows:
        writer.writerow(
            [
                r.feedback_id,
                r.trace_id,
                r.created_at.isoformat(),
                r.session_id or "",
                r.routing_mode,
                r.selected_strategy or "",
                r.satisfaction_score,
                r.helpfulness_score,
                r.empathy_score,
                r.perceived_relevance,
                r.comment or "",
            ]
        )
    return PlainTextResponse(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="equimind_feedback.csv"'},
    )


@router.get(
    "/models",
    response_model=ModelListResponse,
    dependencies=[Depends(verify_api_key)],
    tags=["models"],
)
def list_models(container: AppContainer = Depends(get_container)) -> ModelListResponse:
    models = container.registry.list_models()
    active = container.input_agent.artifact
    active_phys = container.input_agent.phys_artifact
    return ModelListResponse(
        active_model_id=active.metadata.model_id if active else None,
        active_phys_model_id=active_phys.metadata.model_id if active_phys else None,
        models=models,
    )


@router.post(
    "/models/{model_id}/activate",
    response_model=ModelListResponse,
    dependencies=[Depends(verify_api_key)],
    tags=["models"],
)
def activate_model(
    model_id: str,
    branch: str = Query(default="auto", pattern="^(auto|text|physiological)$"),
    container: AppContainer = Depends(get_container),
) -> ModelListResponse:
    artifact = container.registry.load_model(model_id)
    if artifact is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model '{model_id}' not found.",
        )

    target = branch
    if target == "auto":
        target = "physiological" if artifact.metadata.feature_mode == "tabular_only" else "text"

    if target == "physiological":
        container.input_agent.set_phys_artifact(artifact)
    else:
        container.input_agent.set_artifact(artifact)

    with container.db.session() as session:
        upsert_model_metadata(session, artifact.metadata)

    active = container.input_agent.artifact
    active_phys = container.input_agent.phys_artifact
    return ModelListResponse(
        active_model_id=active.metadata.model_id if active else None,
        active_phys_model_id=active_phys.metadata.model_id if active_phys else None,
        models=container.registry.list_models(),
    )


@router.get(
    "/audit/traces",
    response_model=AuditTraceListResponse,
    dependencies=[Depends(verify_api_key)],
    tags=["audit"],
)
def get_traces(
    limit: int = Query(default=25, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    routing_mode: str | None = Query(default=None),
    strategy: str | None = Query(default=None),
    session_id: str | None = Query(default=None),
    container: AppContainer = Depends(get_container),
) -> AuditTraceListResponse:
    with container.db.session() as session:
        rows, total = list_audit_traces(
            session,
            limit=limit,
            offset=offset,
            routing_mode=routing_mode,
            strategy=strategy,
            session_id=session_id,
        )
    items = [
        AuditTraceSummaryItem(
            trace_id=row.trace_id,
            created_at=row.created_at,
            session_id=row.session_id,
            routing_mode=row.routing_mode,
            status=row.status,
            classifier_model_id=row.classifier_model_id,
            predicted_label=row.predicted_label,
            predicted_tier=row.predicted_tier,
            classifier_confidence=row.classifier_confidence,
            judge_provider=row.judge_provider,
            judge_model=row.judge_model,
            judge_risk_level=row.judge_risk_level,
            classifier_agreement=row.classifier_agreement,
            selected_strategy=row.selected_strategy,
            safety_flagged=bool(row.safety_flagged),
            total_latency_ms=row.total_latency_ms,
            total_tokens=row.total_tokens,
        )
        for row in rows
    ]
    return AuditTraceListResponse(items=items, total=total, limit=limit, offset=offset)


@router.get(
    "/audit/traces/{trace_id}",
    dependencies=[Depends(verify_api_key)],
    tags=["audit"],
)
def get_trace_detail(
    trace_id: str,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    with container.db.session() as session:
        row = get_audit_trace(session, trace_id)
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Audit trace '{trace_id}' not found.",
        )
    return dict(row.trace_json)


@router.get(
    "/audit/summary",
    response_model=AuditSummaryResponse,
    dependencies=[Depends(verify_api_key)],
    tags=["audit"],
)
def get_audit_summary(container: AppContainer = Depends(get_container)) -> AuditSummaryResponse:
    with container.db.session() as session:
        data = compute_audit_summary(session)
    return AuditSummaryResponse(**data)


@router.get(
    "/eval/reports",
    response_model=list[EvaluationReportResponse],
    dependencies=[Depends(verify_api_key)],
    tags=["evaluation"],
)
def get_eval_reports(
    limit: int = Query(default=50, ge=1, le=200),
    container: AppContainer = Depends(get_container),
) -> list[EvaluationReportResponse]:
    with container.db.session() as session:
        rows = list_evaluation_reports(session, limit=limit)
    return [
        EvaluationReportResponse(
            report_id=r.report_id,
            created_at=r.created_at,
            report_type=r.report_type,
            title=r.title,
            dataset_sha256=r.dataset_sha256,
            summary_text=r.summary_text,
            report_json=dict(r.report_json),
        )
        for r in rows
    ]


@router.get(
    "/eval/routing-shift",
    dependencies=[Depends(verify_api_key)],
    tags=["evaluation"],
)
def get_routing_shift(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    """Compare real persisted strategy distributions across conditioned vs. unconditioned runs."""
    with container.db.session() as session:
        rows = session.execute(
            select(
                AuditTraceRecord.routing_mode,
                AuditTraceRecord.selected_strategy,
                func.count(),
            ).group_by(AuditTraceRecord.routing_mode, AuditTraceRecord.selected_strategy)
        ).all()

    conditioned: dict[str, int] = {}
    unconditioned: dict[str, int] = {}
    for mode, strat, count in rows:
        if strat is None:
            continue
        if mode == "conditioned":
            conditioned[str(strat)] = int(count)
        elif mode == "unconditioned":
            unconditioned[str(strat)] = int(count)

    return analyze_routing_shift(conditioned, unconditioned)
