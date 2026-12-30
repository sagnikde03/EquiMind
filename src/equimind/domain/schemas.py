"""Pydantic v2 domain models representing all data flowing between EquiMind agents."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator


class StressTier(StrEnum):
    """Normalized stress tier used by the routing policy."""

    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    UNKNOWN = "unknown"


class RoutingStrategy(StrEnum):
    """Conversational response strategy chosen after Judge assessment."""

    REFLECTIVE_SUPPORT = "reflective_support"
    STRUCTURED_COPING = "structured_coping"
    DE_ESCALATION = "de_escalation"
    CLARIFYING_INQUIRY = "clarifying_inquiry"
    PROFESSIONAL_REFERRAL = "professional_referral"
    CRISIS_ESCALATION = "crisis_escalation"


class RiskLevel(StrEnum):
    """Contextual risk severity assessed by safety screening and Judge Agent."""

    NONE = "none"
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    CRISIS = "crisis"


class PhysiologicalFeatures(BaseModel):
    """Optional physiological measurements with physiologically plausible validation bounds."""

    model_config = ConfigDict(extra="forbid")

    heart_rate_bpm: float | None = Field(default=None, ge=25.0, le=240.0)
    hrv_rmssd_ms: float | None = Field(default=None, ge=1.0, le=300.0)
    eda_microsiemens: float | None = Field(default=None, ge=0.0, le=100.0)
    skin_temp_celsius: float | None = Field(default=None, ge=20.0, le=45.0)
    respiration_rate_bpm: float | None = Field(default=None, ge=4.0, le=60.0)
    spo2_percent: float | None = Field(default=None, ge=50.0, le=100.0)
    blood_pressure_systolic_mmhg: float | None = Field(default=None, ge=50.0, le=260.0)
    blood_pressure_diastolic_mmhg: float | None = Field(default=None, ge=30.0, le=160.0)
    extra: dict[str, float] = Field(default_factory=dict)

    def has_any_value(self) -> bool:
        core_values = [
            self.heart_rate_bpm,
            self.hrv_rmssd_ms,
            self.eda_microsiemens,
            self.skin_temp_celsius,
            self.respiration_rate_bpm,
            self.spo2_percent,
            self.blood_pressure_systolic_mmhg,
            self.blood_pressure_diastolic_mmhg,
        ]
        return any(v is not None for v in core_values) or bool(self.extra)


class BehavioralFeatures(BaseModel):
    """Optional behavioral and lifestyle context features."""

    model_config = ConfigDict(extra="forbid")

    sleep_duration_hours: float | None = Field(default=None, ge=0.0, le=24.0)
    sleep_quality_score: float | None = Field(default=None, ge=0.0, le=10.0)
    steps_count: int | None = Field(default=None, ge=0, le=150000)
    moderate_vigorous_activity_min: float | None = Field(default=None, ge=0.0, le=1440.0)
    screen_time_hours: float | None = Field(default=None, ge=0.0, le=24.0)
    work_hours: float | None = Field(default=None, ge=0.0, le=24.0)
    caffeine_mg: float | None = Field(default=None, ge=0.0, le=2000.0)
    social_interaction_min: float | None = Field(default=None, ge=0.0, le=1440.0)
    extra: dict[str, float | str] = Field(default_factory=dict)

    def has_any_value(self) -> bool:
        core_values = [
            self.sleep_duration_hours,
            self.sleep_quality_score,
            self.steps_count,
            self.moderate_vigorous_activity_min,
            self.screen_time_hours,
            self.work_hours,
            self.caffeine_mg,
            self.social_interaction_min,
        ]
        return any(v is not None for v in core_values) or bool(self.extra)


class ConversationTurn(BaseModel):
    """Compact conversation turn passed to Judge and Output agents for multi-turn context."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)
    stress_tier: StressTier | None = None
    strategy: RoutingStrategy | None = None


class HeterogeneousInput(BaseModel):
    """Input payload combining text with optional physiological/behavioral signals and history."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=8000)
    physiological: PhysiologicalFeatures | None = None
    behavioral: BehavioralFeatures | None = None
    context_tags: list[str] = Field(default_factory=list, max_length=20)
    session_id: str | None = Field(default=None, max_length=128)
    user_id_hash: str | None = Field(default=None, max_length=128)
    routing_mode: Literal["conditioned", "unconditioned"] = "conditioned"
    history: list[ConversationTurn] = Field(default_factory=list, max_length=20)

    @field_validator("text")
    @classmethod
    def _strip_text(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("text must not be empty or whitespace only")
        return stripped

    @field_validator("context_tags")
    @classmethod
    def _clean_tags(cls, tags: list[str]) -> list[str]:
        return [t.strip().lower()[:64] for t in tags if t.strip()]


class SerializedObservation(BaseModel):
    """Single structured natural-language observation converted from a raw feature."""

    group: Literal["physiological", "behavioral", "context"]
    feature_name: str
    raw_value: float | int | str
    unit: str | None = None
    reference_note: str
    clause: str


class SerializedFeatureBundle(BaseModel):
    """Deterministic NL representation of heterogeneous non-text inputs."""

    serializer_version: str
    observations: list[SerializedObservation] = Field(default_factory=list)
    missing_groups: list[str] = Field(default_factory=list)
    structured_description: str
    combined_input_text: str


class FeatureAttribution(BaseModel):
    """Exact signed feature contribution from an interpretable model."""

    feature_name: str
    source: Literal["text", "physiological", "behavioral", "context"]
    raw_value: float | int | str | None = None
    contribution: float
    direction: Literal["increases_stress", "decreases_stress", "neutral"]


class BranchPrediction(BaseModel):
    """Individual classifier branch output inside a dual-branch late-fusion Input Agent."""

    branch: Literal["text", "physiological", "multimodal"]
    model_id: str
    algorithm: str
    status: Literal["executed", "skipped_missing_features"]
    skip_reason: str | None = None
    predicted_label: str | None = None
    stress_tier: StressTier | None = None
    probabilities: dict[str, float] = Field(default_factory=dict)
    confidence: float | None = None
    entropy: float | None = None
    weight: float | None = None
    top_attributions: list[FeatureAttribution] = Field(default_factory=list)
    latency_ms: float = 0.0


class InputAgentResult(BaseModel):
    """Output of Agent 1 (Input Agent): interpretable classification, fusion & attributions."""

    model_id: str
    model_version: str
    model_sha256: str
    algorithm: str
    predicted_label: str
    stress_tier: StressTier
    probabilities: dict[str, float]
    confidence: float = Field(ge=0.0, le=1.0)
    entropy: float = Field(ge=0.0)
    is_uncertain: bool
    uncertainty_reason: str | None = None
    top_attributions: list[FeatureAttribution] = Field(default_factory=list)
    serialized_features: SerializedFeatureBundle
    fusion_applied: bool = False
    fusion_method: str | None = None
    branch_results: list[BranchPrediction] = Field(default_factory=list)
    latency_ms: float = Field(ge=0.0)


class CrisisResource(BaseModel):
    """Verified crisis helpline resource metadata."""

    region: str
    name: str
    contact: str
    description: str
    url: str | None = None


class SafetyScreenResult(BaseModel):
    """Deterministic safety guardrail outcome executed before/after LLM calls."""

    flagged: bool
    severity: Literal["none", "caution", "crisis"]
    matched_rule_ids: list[str] = Field(default_factory=list)
    recommended_resources: list[CrisisResource] = Field(default_factory=list)


class TokenUsage(BaseModel):
    """Reported token accounting from an LLM provider (when supplied by API)."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class JudgeAssessment(BaseModel):
    """Strict structured JSON schema required from the Judge Agent LLM."""

    model_config = ConfigDict(extra="forbid")

    contextual_summary: str = Field(min_length=5, max_length=1200)
    emotional_cues: list[str] = Field(default_factory=list, max_length=10)
    situational_stressors: list[str] = Field(default_factory=list, max_length=10)
    assessed_stress_tier: Literal["low", "moderate", "high"]
    classifier_agreement: Literal["agree", "partial", "disagree", "unavailable"]
    disagreement_explanation: str | None = Field(default=None, max_length=800)
    risk_level: RiskLevel
    risk_evidence: list[str] = Field(default_factory=list, max_length=10)
    recommended_focus: str = Field(min_length=3, max_length=400)
    suggested_strategy: RoutingStrategy
    confidence: float = Field(ge=0.0, le=1.0)


class RoutingDecision(BaseModel):
    """Auditable routing decision produced by deterministic policy rules."""

    strategy: RoutingStrategy
    mode: Literal["conditioned", "unconditioned"]
    policy_version: str
    rationale: str
    triggered_rules: list[str] = Field(default_factory=list)
    override_applied: bool = False


class JudgeAgentResult(BaseModel):
    """Output of Agent 2 (Judge Agent) including full provenance and routing decision."""

    assessment: JudgeAssessment
    routing_decision: RoutingDecision
    provider: str
    model_name: str
    prompt_version: str
    prompt_sha256: str
    raw_response_sha256: str
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: float = Field(ge=0.0)


class PostGenerationChecks(BaseModel):
    """Deterministic checks performed on Output Agent responses."""

    passed: bool
    has_prohibited_medical_claim: bool
    includes_crisis_resources: bool
    character_count: int
    warnings: list[str] = Field(default_factory=list)


class OutputAgentDraft(BaseModel):
    """Strict structured JSON schema required from the Output Agent LLM."""

    model_config = ConfigDict(extra="forbid")

    response_text: str = Field(min_length=10, max_length=3000)
    tone_profile: str = Field(min_length=2, max_length=120)
    actionable_suggestions: list[str] = Field(default_factory=list, max_length=5)
    follow_up_question: str | None = Field(default=None, max_length=400)


class OutputAgentResult(BaseModel):
    """Output of Agent 3 (Output Agent) including post-checks and provenance."""

    response_text: str
    strategy_used: RoutingStrategy
    tone_profile: str
    actionable_suggestions: list[str] = Field(default_factory=list)
    follow_up_question: str | None = None
    post_checks: PostGenerationChecks
    provider: str
    model_name: str
    prompt_version: str
    prompt_sha256: str
    raw_response_sha256: str
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: float = Field(ge=0.0)


class FeedbackSubmission(BaseModel):
    """Optional pilot user-study satisfaction ratings linked to a pipeline trace."""

    model_config = ConfigDict(extra="forbid")

    trace_id: str = Field(min_length=1, max_length=64)
    satisfaction_score: int = Field(ge=1, le=5)
    helpfulness_score: int = Field(ge=1, le=5)
    empathy_score: int = Field(ge=1, le=5)
    perceived_relevance: int = Field(ge=1, le=5)
    comment: str | None = Field(default=None, max_length=1000)


class PipelineTrace(BaseModel):
    """Complete auditable trace of a single EquiMind support request."""

    trace_id: str = Field(default_factory=lambda: str(uuid4()))
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    session_id: str | None = None
    turn_index: int | None = None
    user_text: str | None = None
    routing_mode: Literal["conditioned", "unconditioned"]
    status: Literal["completed", "crisis_escalated"]
    input_text_sha256: str
    safety_screen: SafetyScreenResult
    input_agent: InputAgentResult | None = None
    judge_agent: JudgeAgentResult | None = None
    output_agent: OutputAgentResult | None = None
    final_response: str
    crisis_resources: list[CrisisResource] = Field(default_factory=list)
    total_latency_ms: float = Field(ge=0.0)
    disclaimer: str = (
        "EquiMind is a supportive stress-awareness research system and is not a medical device, "
        "diagnostic tool, or substitute for licensed mental health care."
    )


class ModelMetadata(BaseModel):
    """Manifest metadata stored alongside each versioned classical classifier artifact."""

    model_id: str
    model_version: str
    algorithm: str
    created_at: datetime
    dataset_name: str
    dataset_sha256: str
    feature_mode: Literal["text_only", "tabular_only", "multimodal"]
    numeric_features: list[str] = Field(default_factory=list)
    categorical_features: list[str] = Field(default_factory=list)
    label_classes: list[str]
    stress_tier_map: dict[str, StressTier]
    cv_metrics: dict[str, Any]
    test_metrics: dict[str, Any]
    artifact_filename: str
    artifact_sha256: str
    split_strategy: str
    random_seed: int
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
