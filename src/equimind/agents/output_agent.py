"""Agent 3: Strategy-conditioned Output Agent for grounded response generation."""

from __future__ import annotations

import json

from equimind.domain.schemas import (
    HeterogeneousInput,
    InputAgentResult,
    JudgeAgentResult,
    OutputAgentDraft,
    OutputAgentResult,
    RoutingStrategy,
)
from equimind.llm.prompts import (
    OUTPUT_PROMPT_VERSION,
    OUTPUT_SYSTEM_PROMPT,
    STRATEGY_INSTRUCTIONS,
)
from equimind.llm.providers import LLMClient
from equimind.safety.guardrails import check_output_safety


def _build_output_user_prompt(
    payload: HeterogeneousInput,
    input_result: InputAgentResult | None,
    judge_result: JudgeAgentResult,
) -> str:
    strategy = judge_result.routing_decision.strategy
    strategy_guide = STRATEGY_INSTRUCTIONS[strategy]
    context_bundle = {
        "assessed_stress_tier": judge_result.assessment.assessed_stress_tier,
        "contextual_summary": judge_result.assessment.contextual_summary,
        "emotional_cues": judge_result.assessment.emotional_cues,
        "situational_stressors": judge_result.assessment.situational_stressors,
        "risk_level": judge_result.assessment.risk_level.value,
        "recommended_focus": judge_result.assessment.recommended_focus,
        "routing_rationale": judge_result.routing_decision.rationale,
    }
    sections = [
        strategy_guide,
    ]
    if payload.history:
        hist_lines = ["Recent conversation history (keep continuity, avoid repeating yourself):"]
        for turn in payload.history[-10:]:
            hist_lines.append(f"- {turn.role.upper()}: {turn.content[:400]}")
        sections.append("\n".join(hist_lines))
    sections.extend(
        [
            f'User message:\n"""{payload.text}"""',
            f"Judge contextual briefing:\n{json.dumps(context_bundle, indent=2)}",
        ]
    )
    if input_result is not None and input_result.serialized_features.observations:
        sections.append(
            "User-provided physiological/behavioral context (mention only gently if relevant, "
            "never diagnose):\n"
            f"{input_result.serialized_features.structured_description}"
        )
    return "\n\n".join(sections)


class OutputAgent:
    """Generates a routed conversational response via a real configured LLM and runs safety checks."""

    def __init__(
        self,
        *,
        llm_client: LLMClient,
        model_name: str,
        temperature: float = 0.5,
    ) -> None:
        self.llm_client = llm_client
        self.model_name = model_name
        self.temperature = temperature

    async def run(
        self,
        *,
        payload: HeterogeneousInput,
        input_result: InputAgentResult | None,
        judge_result: JudgeAgentResult,
    ) -> OutputAgentResult:
        strategy = judge_result.routing_decision.strategy
        user_prompt = _build_output_user_prompt(payload, input_result, judge_result)
        draft, completion = await self.llm_client.complete_json(
            system_prompt=OUTPUT_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            schema=OutputAgentDraft,
            model=self.model_name,
            temperature=self.temperature,
        )

        post_checks = check_output_safety(
            draft.response_text,
            require_crisis_resources=(strategy == RoutingStrategy.CRISIS_ESCALATION),
        )

        return OutputAgentResult(
            response_text=draft.response_text,
            strategy_used=strategy,
            tone_profile=draft.tone_profile,
            actionable_suggestions=draft.actionable_suggestions,
            follow_up_question=draft.follow_up_question,
            post_checks=post_checks,
            provider=completion.provider,
            model_name=completion.model_name,
            prompt_version=OUTPUT_PROMPT_VERSION,
            prompt_sha256=completion.prompt_sha256,
            raw_response_sha256=completion.raw_response_sha256,
            usage=completion.usage,
            latency_ms=completion.latency_ms,
        )
