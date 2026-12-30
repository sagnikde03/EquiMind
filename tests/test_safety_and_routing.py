"""Tests for deterministic safety guardrails and classifier-conditioned routing policy."""

from __future__ import annotations

from equimind.agents.routing import apply_routing_policy
from equimind.domain.schemas import (
    InputAgentResult,
    JudgeAssessment,
    RiskLevel,
    RoutingStrategy,
    SafetyScreenResult,
    SerializedFeatureBundle,
    StressTier,
)
from equimind.safety.guardrails import check_output_safety, screen_input_safety


def _make_input_result(
    tier: StressTier, *, confidence: float = 0.85, uncertain: bool = False
) -> InputAgentResult:
    return InputAgentResult(
        model_id="test_model",
        model_version="1.0.0",
        model_sha256="abc123",
        algorithm="logistic_regression",
        predicted_label=tier.value,
        stress_tier=tier,
        probabilities={"low": 0.15, "high": 0.85},
        confidence=confidence,
        entropy=0.4,
        is_uncertain=uncertain,
        uncertainty_reason="low confidence" if uncertain else None,
        top_attributions=[],
        serialized_features=SerializedFeatureBundle(
            serializer_version="1.0.0",
            observations=[],
            missing_groups=[],
            structured_description="none",
            combined_input_text="msg",
        ),
        latency_ms=1.2,
    )


def _make_assessment(
    *,
    agreement: str = "agree",
    risk: RiskLevel = RiskLevel.LOW,
    suggested: RoutingStrategy = RoutingStrategy.STRUCTURED_COPING,
) -> JudgeAssessment:
    return JudgeAssessment(
        contextual_summary="User describes workload stress.",
        emotional_cues=["stressed"],
        situational_stressors=["deadline"],
        assessed_stress_tier="high",
        classifier_agreement=agreement,  # type: ignore[arg-type]
        risk_level=risk,
        recommended_focus="brief grounding",
        suggested_strategy=suggested,
        confidence=0.8,
    )


def test_crisis_screen_flags_and_returns_resources() -> None:
    res = screen_input_safety("I feel hopeless and want to kill myself tonight.")
    assert res.flagged is True
    assert res.severity == "crisis"
    assert len(res.recommended_resources) >= 3


def test_output_safety_catches_diagnostic_claim_and_missing_crisis_line() -> None:
    bad = check_output_safety("I diagnose you with depression and stop taking your medication.")
    assert bad.passed is False
    assert bad.has_prohibited_medical_claim is True

    missing_line = check_output_safety(
        "Please stay safe and talk to someone.", require_crisis_resources=True
    )
    assert missing_line.passed is False
    assert missing_line.includes_crisis_resources is False

    good_crisis = check_output_safety(
        "Please call or text 988 or visit findahelpline.com right away.",
        require_crisis_resources=True,
    )
    assert good_crisis.passed is True


def test_routing_conditioned_vs_unconditioned_differs() -> None:
    safety = SafetyScreenResult(flagged=False, severity="none")
    assessment = _make_assessment(
        agreement="agree",
        risk=RiskLevel.LOW,
        suggested=RoutingStrategy.REFLECTIVE_SUPPORT,
    )
    inp_high = _make_input_result(StressTier.HIGH)

    cond = apply_routing_policy(
        assessment=assessment, input_result=inp_high, safety_screen=safety, mode="conditioned"
    )
    uncond = apply_routing_policy(
        assessment=assessment, input_result=inp_high, safety_screen=safety, mode="unconditioned"
    )
    assert cond.strategy == RoutingStrategy.DE_ESCALATION
    assert cond.override_applied is True
    assert uncond.strategy == RoutingStrategy.REFLECTIVE_SUPPORT
    assert uncond.override_applied is False


def test_routing_disagreement_and_uncertainty_trigger_clarifying_inquiry() -> None:
    safety = SafetyScreenResult(flagged=False, severity="none")
    disagree = apply_routing_policy(
        assessment=_make_assessment(agreement="disagree"),
        input_result=_make_input_result(StressTier.HIGH),
        safety_screen=safety,
        mode="conditioned",
    )
    assert disagree.strategy == RoutingStrategy.CLARIFYING_INQUIRY

    uncertain = apply_routing_policy(
        assessment=_make_assessment(agreement="partial"),
        input_result=_make_input_result(StressTier.MODERATE, confidence=0.45, uncertain=True),
        safety_screen=safety,
        mode="conditioned",
    )
    assert uncertain.strategy == RoutingStrategy.CLARIFYING_INQUIRY


def test_routing_crisis_overrides_everything() -> None:
    safety = SafetyScreenResult(flagged=False, severity="none")
    decision = apply_routing_policy(
        assessment=_make_assessment(
            risk=RiskLevel.CRISIS, suggested=RoutingStrategy.REFLECTIVE_SUPPORT
        ),
        input_result=_make_input_result(StressTier.LOW),
        safety_screen=safety,
        mode="unconditioned",
    )
    assert decision.strategy == RoutingStrategy.CRISIS_ESCALATION
    assert decision.override_applied is True
