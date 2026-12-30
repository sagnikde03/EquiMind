"""Agent 2: LLM-based Judge Agent for contextual reasoning and agreement auditing."""

from __future__ import annotations

import json
from typing import Literal

from equimind.agents.routing import apply_routing_policy
from equimind.domain.schemas import (
    HeterogeneousInput,
    InputAgentResult,
    JudgeAgentResult,
    JudgeAssessment,
    SafetyScreenResult,
)
from equimind.llm.prompts import JUDGE_PROMPT_VERSION, JUDGE_SYSTEM_PROMPT
from equimind.llm.providers import LLMClient


def _format_history(payload: HeterogeneousInput) -> str | None:
    if not payload.history:
        return None
    lines = ["Recent conversation history (oldest to newest):"]
    for turn in payload.history[-10:]:
        meta_bits = []
        if turn.stress_tier:
            meta_bits.append(f"tier={turn.stress_tier.value}")
        if turn.strategy:
            meta_bits.append(f"strategy={turn.strategy.value}")
        suffix = f" [{', '.join(meta_bits)}]" if meta_bits else ""
        lines.append(f"- {turn.role.upper()}{suffix}: {turn.content[:400]}")
    return "\n".join(lines)


def _build_judge_user_prompt(
    payload: HeterogeneousInput,
    input_result: InputAgentResult | None,
    safety_screen: SafetyScreenResult,
    routing_mode: Literal["conditioned", "unconditioned"],
) -> str:
    sections: list[str] = []
    hist_block = _format_history(payload)
    if hist_block:
        sections.append(hist_block)
    sections.append(f'User message:\n"""{payload.text}"""')
    sections.append(
        f"Pre-screen safety flags: severity={safety_screen.severity}, matched_rules={safety_screen.matched_rule_ids}"
    )

    if input_result is not None:
        sections.append(
            f"Structured physiological/behavioral signals (deterministic NL serialization):\n"
            f"{input_result.serialized_features.structured_description}"
        )
        if routing_mode == "conditioned":
            top_attrs = [
                {
                    "feature": a.feature_name,
                    "source": a.source,
                    "raw_value": a.raw_value,
                    "contribution": a.contribution,
                    "direction": a.direction,
                }
                for a in input_result.top_attributions
            ]
            classifier_block = {
                "model_id": input_result.model_id,
                "algorithm": input_result.algorithm,
                "predicted_label": input_result.predicted_label,
                "stress_tier": input_result.stress_tier.value,
                "probabilities": input_result.probabilities,
                "confidence": input_result.confidence,
                "entropy": input_result.entropy,
                "is_uncertain": input_result.is_uncertain,
                "uncertainty_reason": input_result.uncertainty_reason,
                "top_exact_linear_attributions": top_attrs,
            }
            sections.append(
                f"Input Agent interpretable classifier output:\n{json.dumps(classifier_block, indent=2)}"
            )
        else:
            sections.append(
                "Input Agent classifier output is WITHHELD for this unconditioned ablation run. "
                "Set classifier_agreement to 'unavailable'."
            )
    else:
        sections.append(
            "Input Agent classifier output is unavailable. Set classifier_agreement to 'unavailable'."
        )

    return "\n\n".join(sections)


class JudgeAgent:
    """Runs contextual reasoning via a real configured LLM and applies deterministic routing."""

    def __init__(
        self,
        *,
        llm_client: LLMClient,
        model_name: str,
        temperature: float = 0.2,
    ) -> None:
        self.llm_client = llm_client
        self.model_name = model_name
        self.temperature = temperature

    async def run(
        self,
        *,
        payload: HeterogeneousInput,
        input_result: InputAgentResult | None,
        safety_screen: SafetyScreenResult,
        routing_mode: Literal["conditioned", "unconditioned"],
    ) -> JudgeAgentResult:
        user_prompt = _build_judge_user_prompt(payload, input_result, safety_screen, routing_mode)
        assessment, completion = await self.llm_client.complete_json(
            system_prompt=JUDGE_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            schema=JudgeAssessment,
            model=self.model_name,
            temperature=self.temperature,
        )

        # Pass classifier result only in conditioned mode so ablation is genuinely isolated
        policy_input = input_result if routing_mode == "conditioned" else None
        routing_decision = apply_routing_policy(
            assessment=assessment,
            input_result=policy_input,
            safety_screen=safety_screen,
            mode=routing_mode,
        )

        return JudgeAgentResult(
            assessment=assessment,
            routing_decision=routing_decision,
            provider=completion.provider,
            model_name=completion.model_name,
            prompt_version=JUDGE_PROMPT_VERSION,
            prompt_sha256=completion.prompt_sha256,
            raw_response_sha256=completion.raw_response_sha256,
            usage=completion.usage,
            latency_ms=completion.latency_ms,
        )
