"""API response models for health, audit pagination, and routing analytics."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel

from equimind.domain.schemas import ModelMetadata, PipelineTrace


class HealthResponse(BaseModel):
    status: str
    version: str
    environment: str
    database: str
    classifier_loaded: bool
    active_model_id: str | None
    active_phys_model_id: str | None = None
    active_model_sha256: str | None
    llm_provider: str
    llm_configured: bool
    judge_model: str
    output_model: str
    auth_required: bool


class AuditTraceSummaryItem(BaseModel):
    trace_id: str
    created_at: datetime
    session_id: str | None
    routing_mode: str
    status: str
    classifier_model_id: str | None
    predicted_label: str | None
    predicted_tier: str | None
    classifier_confidence: float | None
    judge_provider: str | None
    judge_model: str | None
    judge_risk_level: str | None
    classifier_agreement: str | None
    selected_strategy: str | None
    safety_flagged: bool
    total_latency_ms: float
    total_tokens: int | None


class AuditTraceListResponse(BaseModel):
    items: list[AuditTraceSummaryItem]
    total: int
    limit: int
    offset: int


class AuditSummaryResponse(BaseModel):
    total_traces: int
    crisis_escalations: int
    avg_latency_ms: float | None
    strategy_distribution: dict[str, int]
    routing_mode_distribution: dict[str, int]
    agreement_distribution: dict[str, int]


class ModelListResponse(BaseModel):
    active_model_id: str | None
    active_phys_model_id: str | None = None
    models: list[ModelMetadata]


class EvaluationReportResponse(BaseModel):
    report_id: str
    created_at: datetime
    report_type: str
    title: str
    dataset_sha256: str | None
    summary_text: str
    report_json: dict[str, Any]


class AnalyzeResponse(PipelineTrace):
    """Returned by /api/v1/support/analyze."""
