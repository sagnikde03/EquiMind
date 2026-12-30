"""Repository functions for audit traces, sessions, feedback, models, and evaluation reports."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from sqlalchemy import asc, desc, func, select
from sqlalchemy.orm import Session

from equimind.db.models import (
    AuditTraceRecord,
    EvaluationReportRecord,
    FeedbackRecord,
    ModelRegistryRecord,
)
from equimind.domain.schemas import (
    ConversationTurn,
    FeedbackSubmission,
    ModelMetadata,
    PipelineTrace,
    RoutingStrategy,
    StressTier,
)


def save_audit_trace(db: Session, trace: PipelineTrace) -> AuditTraceRecord:
    """Persist a full EquiMind pipeline trace with indexed summary columns."""
    total_tokens = 0
    has_token_data = False
    if trace.judge_agent and trace.judge_agent.usage.total_tokens is not None:
        total_tokens += trace.judge_agent.usage.total_tokens
        has_token_data = True
    if trace.output_agent and trace.output_agent.usage.total_tokens is not None:
        total_tokens += trace.output_agent.usage.total_tokens
        has_token_data = True

    record = AuditTraceRecord(
        trace_id=trace.trace_id,
        created_at=trace.created_at,
        session_id=trace.session_id,
        routing_mode=trace.routing_mode,
        status=trace.status,
        input_text_sha256=trace.input_text_sha256,
        classifier_model_id=trace.input_agent.model_id if trace.input_agent else None,
        predicted_label=trace.input_agent.predicted_label if trace.input_agent else None,
        predicted_tier=trace.input_agent.stress_tier.value if trace.input_agent else None,
        classifier_confidence=trace.input_agent.confidence if trace.input_agent else None,
        judge_provider=trace.judge_agent.provider if trace.judge_agent else None,
        judge_model=trace.judge_agent.model_name if trace.judge_agent else None,
        judge_risk_level=trace.judge_agent.assessment.risk_level.value
        if trace.judge_agent
        else None,
        classifier_agreement=(
            trace.judge_agent.assessment.classifier_agreement if trace.judge_agent else None
        ),
        selected_strategy=(
            trace.judge_agent.routing_decision.strategy.value
            if trace.judge_agent
            else ("crisis_escalation" if trace.status == "crisis_escalated" else None)
        ),
        safety_flagged=1 if trace.safety_screen.flagged else 0,
        total_latency_ms=trace.total_latency_ms,
        total_tokens=total_tokens if has_token_data else None,
        trace_json=trace.model_dump(mode="json"),
    )
    db.add(record)
    db.flush()
    return record


def list_audit_traces(
    db: Session,
    *,
    limit: int = 25,
    offset: int = 0,
    routing_mode: str | None = None,
    strategy: str | None = None,
    session_id: str | None = None,
) -> tuple[list[AuditTraceRecord], int]:
    """Return paginated audit traces and total count."""
    filters = []
    if routing_mode:
        filters.append(AuditTraceRecord.routing_mode == routing_mode)
    if strategy:
        filters.append(AuditTraceRecord.selected_strategy == strategy)
    if session_id:
        filters.append(AuditTraceRecord.session_id == session_id)

    count_stmt = select(func.count()).select_from(AuditTraceRecord).where(*filters)
    total = int(db.execute(count_stmt).scalar_one())

    stmt = (
        select(AuditTraceRecord)
        .where(*filters)
        .order_by(desc(AuditTraceRecord.created_at))
        .limit(limit)
        .offset(offset)
    )
    rows = list(db.execute(stmt).scalars().all())
    return rows, total


def get_audit_trace(db: Session, trace_id: str) -> AuditTraceRecord | None:
    """Fetch a single persisted audit trace by ID."""
    stmt = select(AuditTraceRecord).where(AuditTraceRecord.trace_id == trace_id)
    return db.execute(stmt).scalar_one_or_none()


def list_sessions(db: Session, *, limit: int = 50) -> list[dict[str, Any]]:
    """Return persisted conversational sessions with turn counts and latest stress state."""
    stmt = (
        select(AuditTraceRecord)
        .where(AuditTraceRecord.session_id.is_not(None))
        .order_by(desc(AuditTraceRecord.created_at))
        .limit(500)
    )
    rows = list(db.execute(stmt).scalars().all())
    grouped: dict[str, dict[str, Any]] = {}
    for r in rows:
        sid = r.session_id
        if not sid:
            continue
        if sid not in grouped:
            payload = dict(r.trace_json)
            grouped[sid] = {
                "session_id": sid,
                "turn_count": 0,
                "last_updated": r.created_at.isoformat(),
                "latest_stress_tier": r.predicted_tier,
                "latest_strategy": r.selected_strategy,
                "latest_routing_mode": r.routing_mode,
                "preview": (payload.get("user_text") or "")[:100],
            }
        grouped[sid]["turn_count"] += 1
        if len(grouped) >= limit and sid not in grouped:
            break
    return list(grouped.values())[:limit]


def get_session_traces(db: Session, session_id: str) -> list[AuditTraceRecord]:
    """Return ordered traces for a multi-turn session oldest-first."""
    stmt = (
        select(AuditTraceRecord)
        .where(AuditTraceRecord.session_id == session_id)
        .order_by(asc(AuditTraceRecord.created_at))
    )
    return list(db.execute(stmt).scalars().all())


def build_session_history(
    db: Session,
    session_id: str,
    *,
    max_turns: int = 6,
) -> tuple[list[ConversationTurn], int]:
    """Build recent conversation history turns from persisted traces for a session."""
    rows = get_session_traces(db, session_id)
    next_index = len(rows) + 1
    turns: list[ConversationTurn] = []
    recent = rows[-max_turns:]
    for r in recent:
        payload = dict(r.trace_json)
        user_text = payload.get("user_text")
        assistant_text = payload.get("final_response")
        tier_raw = r.predicted_tier
        strat_raw = r.selected_strategy
        tier = (
            StressTier(tier_raw)
            if tier_raw is not None and tier_raw in StressTier._value2member_map_
            else None
        )
        strat = (
            RoutingStrategy(strat_raw)
            if strat_raw is not None and strat_raw in RoutingStrategy._value2member_map_
            else None
        )
        if user_text:
            turns.append(
                ConversationTurn(role="user", content=str(user_text)[:2000], stress_tier=tier)
            )
        if assistant_text:
            turns.append(
                ConversationTurn(
                    role="assistant",
                    content=str(assistant_text)[:2000],
                    stress_tier=tier,
                    strategy=strat,
                )
            )
    return turns[-20:], next_index


def save_feedback(db: Session, submission: FeedbackSubmission) -> FeedbackRecord | None:
    """Create or update pilot study feedback for a persisted trace."""
    trace = get_audit_trace(db, submission.trace_id)
    if trace is None:
        return None

    existing = db.execute(
        select(FeedbackRecord).where(FeedbackRecord.trace_id == submission.trace_id)
    ).scalar_one_or_none()
    if existing:
        existing.satisfaction_score = submission.satisfaction_score
        existing.helpfulness_score = submission.helpfulness_score
        existing.empathy_score = submission.empathy_score
        existing.perceived_relevance = submission.perceived_relevance
        existing.comment = submission.comment
        db.flush()
        return existing

    record = FeedbackRecord(
        feedback_id=str(uuid4()),
        trace_id=trace.trace_id,
        session_id=trace.session_id,
        routing_mode=trace.routing_mode,
        selected_strategy=trace.selected_strategy,
        satisfaction_score=submission.satisfaction_score,
        helpfulness_score=submission.helpfulness_score,
        empathy_score=submission.empathy_score,
        perceived_relevance=submission.perceived_relevance,
        comment=submission.comment,
    )
    db.add(record)
    db.flush()
    return record


def list_feedback(db: Session) -> list[FeedbackRecord]:
    stmt = select(FeedbackRecord).order_by(desc(FeedbackRecord.created_at))
    return list(db.execute(stmt).scalars().all())


def compute_feedback_summary(db: Session) -> dict[str, Any]:
    """Compute real aggregate satisfaction ratings overall and by routing mode."""
    rows = list_feedback(db)
    if not rows:
        return {"total_ratings": 0, "overall": None, "by_routing_mode": {}}

    def _agg(items: list[FeedbackRecord]) -> dict[str, float | int]:
        n = len(items)
        return {
            "count": n,
            "satisfaction_mean": round(sum(r.satisfaction_score for r in items) / n, 3),
            "helpfulness_mean": round(sum(r.helpfulness_score for r in items) / n, 3),
            "empathy_mean": round(sum(r.empathy_score for r in items) / n, 3),
            "relevance_mean": round(sum(r.perceived_relevance for r in items) / n, 3),
        }

    by_mode: dict[str, dict[str, float | int]] = {}
    for mode in ("conditioned", "unconditioned"):
        subset = [r for r in rows if r.routing_mode == mode]
        if subset:
            by_mode[mode] = _agg(subset)

    return {"total_ratings": len(rows), "overall": _agg(rows), "by_routing_mode": by_mode}


def compute_audit_summary(db: Session) -> dict[str, Any]:
    """Compute real aggregate audit statistics from persisted pipeline traces."""
    total = int(db.execute(select(func.count()).select_from(AuditTraceRecord)).scalar_one())
    if total == 0:
        return {
            "total_traces": 0,
            "crisis_escalations": 0,
            "avg_latency_ms": None,
            "strategy_distribution": {},
            "routing_mode_distribution": {},
            "agreement_distribution": {},
        }

    crisis_count = int(
        db.execute(
            select(func.count())
            .select_from(AuditTraceRecord)
            .where(AuditTraceRecord.status == "crisis_escalated")
        ).scalar_one()
    )
    avg_latency: Any = db.execute(select(func.avg(AuditTraceRecord.total_latency_ms))).scalar_one()

    def _group_counts(column: Any) -> dict[str, int]:
        rows: list[Any] = list(db.execute(select(column, func.count()).group_by(column)).all())
        return {str(k): int(v) for k, v in rows if k is not None}

    return {
        "total_traces": total,
        "crisis_escalations": crisis_count,
        "avg_latency_ms": round(float(avg_latency), 2) if avg_latency is not None else None,
        "strategy_distribution": _group_counts(AuditTraceRecord.selected_strategy),
        "routing_mode_distribution": _group_counts(AuditTraceRecord.routing_mode),
        "agreement_distribution": _group_counts(AuditTraceRecord.classifier_agreement),
    }


def upsert_model_metadata(db: Session, meta: ModelMetadata) -> ModelRegistryRecord:
    """Register or update a trained model metadata entry."""
    test_macro_f1 = meta.test_metrics.get("macro_f1")
    existing = db.get(ModelRegistryRecord, meta.model_id)
    if existing:
        existing.artifact_sha256 = meta.artifact_sha256
        existing.test_macro_f1 = float(test_macro_f1) if test_macro_f1 is not None else None
        existing.metadata_json = meta.model_dump(mode="json")
        db.flush()
        return existing

    record = ModelRegistryRecord(
        model_id=meta.model_id,
        created_at=meta.created_at,
        algorithm=meta.algorithm,
        dataset_name=meta.dataset_name,
        dataset_sha256=meta.dataset_sha256,
        feature_mode=meta.feature_mode,
        artifact_sha256=meta.artifact_sha256,
        test_macro_f1=float(test_macro_f1) if test_macro_f1 is not None else None,
        metadata_json=meta.model_dump(mode="json"),
    )
    db.add(record)
    db.flush()
    return record


def save_evaluation_report(
    db: Session,
    *,
    report_id: str,
    report_type: str,
    title: str,
    dataset_sha256: str | None,
    summary_text: str,
    report_json: dict[str, Any],
) -> EvaluationReportRecord:
    """Persist an evaluation report generated by a real CLI evaluation run."""
    record = EvaluationReportRecord(
        report_id=report_id,
        report_type=report_type,
        title=title,
        dataset_sha256=dataset_sha256,
        summary_text=summary_text,
        report_json=report_json,
    )
    db.add(record)
    db.flush()
    return record


def list_evaluation_reports(db: Session, *, limit: int = 50) -> list[EvaluationReportRecord]:
    """Return persisted evaluation reports ordered newest first."""
    stmt = (
        select(EvaluationReportRecord)
        .order_by(desc(EvaluationReportRecord.created_at))
        .limit(limit)
    )
    return list(db.execute(stmt).scalars().all())
