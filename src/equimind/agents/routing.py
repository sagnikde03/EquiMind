"""Deterministic classifier-conditioned routing policy.

Separating routing policy into auditable deterministic rules ensures that:
1. Safety/crisis overrides cannot be bypassed by generative wording.
2. Classifier-conditioned vs. unconditioned routing modes can be compared rigorously.
"""

from __future__ import annotations

from typing import Literal

from equimind.domain.schemas import (
    InputAgentResult,
    JudgeAssessment,
    RiskLevel,
    RoutingDecision,
    RoutingStrategy,
    SafetyScreenResult,
    StressTier,
)

ROUTING_POLICY_VERSION = "routing-policy-v1.0.0"


def apply_routing_policy(
    *,
    assessment: JudgeAssessment,
    input_result: InputAgentResult | None,
    safety_screen: SafetyScreenResult,
    mode: Literal["conditioned", "unconditioned"],
) -> RoutingDecision:
    """Compute final RoutingStrategy from deterministic rules."""
    triggered: list[str] = []

    # Rule 1: Hard safety override always wins in every mode
    if safety_screen.severity == "crisis" or assessment.risk_level == RiskLevel.CRISIS:
        if safety_screen.severity == "crisis":
            triggered.append("safety_screen_crisis")
        if assessment.risk_level == RiskLevel.CRISIS:
            triggered.append("judge_risk_crisis")
        return RoutingDecision(
            strategy=RoutingStrategy.CRISIS_ESCALATION,
            mode=mode,
            policy_version=ROUTING_POLICY_VERSION,
            rationale="Crisis-level risk indicator triggered mandatory escalation policy.",
            triggered_rules=triggered,
            override_applied=assessment.suggested_strategy != RoutingStrategy.CRISIS_ESCALATION,
        )

    # Rule 2: High contextual risk routes to professional referral unless crisis
    if assessment.risk_level == RiskLevel.HIGH:
        triggered.append("judge_risk_high")
        strategy = (
            RoutingStrategy.DE_ESCALATION
            if assessment.suggested_strategy == RoutingStrategy.DE_ESCALATION
            else RoutingStrategy.PROFESSIONAL_REFERRAL
        )
        return RoutingDecision(
            strategy=strategy,
            mode=mode,
            policy_version=ROUTING_POLICY_VERSION,
            rationale="High contextual risk prioritized stabilization or professional referral.",
            triggered_rules=triggered,
            override_applied=strategy != assessment.suggested_strategy,
        )

    # Unconditioned ablation baseline: follows Judge suggestion directly without classifier rules
    if mode == "unconditioned" or input_result is None:
        triggered.append(
            "unconditioned_judge_suggestion"
            if mode == "unconditioned"
            else "classifier_unavailable"
        )
        return RoutingDecision(
            strategy=assessment.suggested_strategy,
            mode=mode,
            policy_version=ROUTING_POLICY_VERSION,
            rationale="Selected directly from Judge Agent suggestion without classifier conditioning.",
            triggered_rules=triggered,
            override_applied=False,
        )

    # Conditioned routing rules combining Input Agent signal + Judge assessment
    tier = input_result.stress_tier
    if input_result.is_uncertain:
        triggered.append("classifier_uncertain")
        if assessment.classifier_agreement == "disagree":
            triggered.append("classifier_judge_disagreement")
        return RoutingDecision(
            strategy=RoutingStrategy.CLARIFYING_INQUIRY,
            mode=mode,
            policy_version=ROUTING_POLICY_VERSION,
            rationale=(
                "Classifier uncertainty triggered clarifying inquiry to gather context before "
                "committing to an intervention strategy."
            ),
            triggered_rules=triggered,
            override_applied=assessment.suggested_strategy != RoutingStrategy.CLARIFYING_INQUIRY,
        )

    if assessment.classifier_agreement == "disagree":
        triggered.append("classifier_judge_disagreement")
        return RoutingDecision(
            strategy=RoutingStrategy.CLARIFYING_INQUIRY,
            mode=mode,
            policy_version=ROUTING_POLICY_VERSION,
            rationale=(
                "Disagreement between interpretable classifier prediction and Judge contextual "
                "assessment routed to clarifying inquiry."
            ),
            triggered_rules=triggered,
            override_applied=assessment.suggested_strategy != RoutingStrategy.CLARIFYING_INQUIRY,
        )

    if tier == StressTier.HIGH:
        triggered.append("classifier_tier_high")
        if (
            assessment.risk_level == RiskLevel.MODERATE
            and assessment.suggested_strategy == RoutingStrategy.PROFESSIONAL_REFERRAL
        ):
            triggered.append("moderate_risk_referral_retained")
            strategy = RoutingStrategy.PROFESSIONAL_REFERRAL
        else:
            strategy = RoutingStrategy.DE_ESCALATION
        return RoutingDecision(
            strategy=strategy,
            mode=mode,
            policy_version=ROUTING_POLICY_VERSION,
            rationale=(
                f"High-stress classifier prediction (confidence={input_result.confidence:.2f}) "
                f"conditioned routing to {strategy.value}."
            ),
            triggered_rules=triggered,
            override_applied=strategy != assessment.suggested_strategy,
        )

    if tier == StressTier.MODERATE:
        triggered.append("classifier_tier_moderate")
        strategy = (
            RoutingStrategy.PROFESSIONAL_REFERRAL
            if assessment.suggested_strategy == RoutingStrategy.PROFESSIONAL_REFERRAL
            else RoutingStrategy.STRUCTURED_COPING
        )
        return RoutingDecision(
            strategy=strategy,
            mode=mode,
            policy_version=ROUTING_POLICY_VERSION,
            rationale=(
                f"Moderate-stress classifier prediction (confidence={input_result.confidence:.2f}) "
                f"conditioned routing to {strategy.value}."
            ),
            triggered_rules=triggered,
            override_applied=strategy != assessment.suggested_strategy,
        )

    if tier == StressTier.LOW:
        triggered.append("classifier_tier_low")
        strategy = RoutingStrategy.REFLECTIVE_SUPPORT
        return RoutingDecision(
            strategy=strategy,
            mode=mode,
            policy_version=ROUTING_POLICY_VERSION,
            rationale=(
                f"Low-stress classifier prediction (confidence={input_result.confidence:.2f}) "
                "conditioned routing to reflective support."
            ),
            triggered_rules=triggered,
            override_applied=strategy != assessment.suggested_strategy,
        )

    triggered.append("classifier_tier_unknown_fallback")
    return RoutingDecision(
        strategy=assessment.suggested_strategy,
        mode=mode,
        policy_version=ROUTING_POLICY_VERSION,
        rationale="Classifier stress tier unknown; retained Judge Agent strategy.",
        triggered_rules=triggered,
        override_applied=False,
    )
