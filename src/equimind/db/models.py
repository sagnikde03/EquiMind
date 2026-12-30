"""SQLAlchemy 2.0 ORM models for independent agent auditing and evaluation records."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """SQLAlchemy declarative base."""


class AuditTraceRecord(Base):
    """Persisted record of one end-to-end EquiMind pipeline execution."""

    __tablename__ = "audit_traces"

    trace_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC), index=True
    )
    session_id: Mapped[str | None] = mapped_column(String(128), index=True, nullable=True)
    routing_mode: Mapped[str] = mapped_column(String(32), index=True)
    status: Mapped[str] = mapped_column(String(32), index=True)
    input_text_sha256: Mapped[str] = mapped_column(String(64), index=True)

    # Indexed summary columns for fast auditing and routing analytics
    classifier_model_id: Mapped[str | None] = mapped_column(String(128), index=True, nullable=True)
    predicted_label: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    predicted_tier: Mapped[str | None] = mapped_column(String(32), index=True, nullable=True)
    classifier_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    judge_provider: Mapped[str | None] = mapped_column(String(64), nullable=True)
    judge_model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    judge_risk_level: Mapped[str | None] = mapped_column(String(32), index=True, nullable=True)
    classifier_agreement: Mapped[str | None] = mapped_column(String(32), index=True, nullable=True)
    selected_strategy: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    safety_flagged: Mapped[int] = mapped_column(Integer, default=0)
    total_latency_ms: Mapped[float] = mapped_column(Float)
    total_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # Complete structured trace payload for exact audit replay
    trace_json: Mapped[dict[str, Any]] = mapped_column(JSON)


class FeedbackRecord(Base):
    """Optional pilot study participant feedback linked to a pipeline trace."""

    __tablename__ = "trace_feedback"

    feedback_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    trace_id: Mapped[str] = mapped_column(String(64), index=True, unique=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC), index=True
    )
    session_id: Mapped[str | None] = mapped_column(String(128), index=True, nullable=True)
    routing_mode: Mapped[str] = mapped_column(String(32), index=True)
    selected_strategy: Mapped[str | None] = mapped_column(String(64), nullable=True)
    satisfaction_score: Mapped[int] = mapped_column(Integer)
    helpfulness_score: Mapped[int] = mapped_column(Integer)
    empathy_score: Mapped[int] = mapped_column(Integer)
    perceived_relevance: Mapped[int] = mapped_column(Integer)
    comment: Mapped[str | None] = mapped_column(Text, nullable=True)


class ModelRegistryRecord(Base):
    """Persisted metadata record for trained classifier artifacts."""

    __tablename__ = "model_registry"

    model_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    algorithm: Mapped[str] = mapped_column(String(64))
    dataset_name: Mapped[str] = mapped_column(String(128))
    dataset_sha256: Mapped[str] = mapped_column(String(64))
    feature_mode: Mapped[str] = mapped_column(String(32))
    artifact_sha256: Mapped[str] = mapped_column(String(64))
    test_macro_f1: Mapped[float | None] = mapped_column(Float, nullable=True)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON)


class EvaluationReportRecord(Base):
    """Persisted record of real CLI evaluation runs (classifier vs zero-shot LLM, routing shift)."""

    __tablename__ = "evaluation_reports"

    report_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC), index=True
    )
    report_type: Mapped[str] = mapped_column(String(64), index=True)
    title: Mapped[str] = mapped_column(String(256))
    dataset_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    summary_text: Mapped[str] = mapped_column(Text)
    report_json: Mapped[dict[str, Any]] = mapped_column(JSON)
