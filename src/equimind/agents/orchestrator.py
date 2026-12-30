"""End-to-end EquiMind multi-agent pipeline orchestrator with independent auditing."""

from __future__ import annotations

import time

import structlog

from equimind.agents.input_agent import InputAgent
from equimind.agents.judge_agent import JudgeAgent
from equimind.agents.output_agent import OutputAgent
from equimind.domain.schemas import (
    HeterogeneousInput,
    InputAgentResult,
    PipelineTrace,
    RoutingStrategy,
)
from equimind.llm.providers import sha256_text
from equimind.safety.guardrails import (
    CRISIS_RESOURCES,
    build_crisis_response_text,
    screen_input_safety,
)

logger = structlog.get_logger(__name__)


class EquiMindOrchestrator:
    """Coordinates Safety Gate -> Input Agent -> Judge Agent -> Routing -> Output Agent."""

    def __init__(
        self,
        *,
        input_agent: InputAgent,
        judge_agent: JudgeAgent | None = None,
        output_agent: OutputAgent | None = None,
        require_classifier: bool = True,
    ) -> None:
        self.input_agent = input_agent
        self.judge_agent = judge_agent
        self.output_agent = output_agent
        self.require_classifier = require_classifier

    async def process(
        self,
        payload: HeterogeneousInput,
        *,
        turn_index: int | None = None,
    ) -> PipelineTrace:
        start = time.perf_counter()
        text_hash = sha256_text(payload.text)

        # Stage 0: Deterministic safety guardrail (always runs first, never depends on LLM)
        safety_screen = screen_input_safety(payload.text)
        if safety_screen.severity == "crisis":
            crisis_text = build_crisis_response_text()
            total_ms = (time.perf_counter() - start) * 1000.0
            trace = PipelineTrace(
                session_id=payload.session_id,
                turn_index=turn_index,
                user_text=payload.text,
                routing_mode=payload.routing_mode,
                status="crisis_escalated",
                input_text_sha256=text_hash,
                safety_screen=safety_screen,
                final_response=crisis_text,
                crisis_resources=list(CRISIS_RESOURCES),
                total_latency_ms=round(total_ms, 3),
            )
            logger.warning(
                "pipeline_crisis_escalated",
                trace_id=trace.trace_id,
                rules=safety_screen.matched_rule_ids,
            )
            return trace

        # Stage 1: Input Agent (interpretable classical classifier + NL serialization)
        input_result: InputAgentResult | None = None
        if self.input_agent.is_ready or self.require_classifier:
            input_result = self.input_agent.run(payload)

        if self.judge_agent is None or self.output_agent is None:
            from equimind.exceptions import LLMNotConfiguredError

            raise LLMNotConfiguredError(
                "No LLM provider is configured for the Judge and Output Agents. "
                "Set GEMINI_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY, or "
                "OPENAI_COMPATIBLE_BASE_URL in your environment."
            )

        # Stage 2: Judge Agent (contextual reasoning + agreement check + deterministic routing)
        judge_result = await self.judge_agent.run(
            payload=payload,
            input_result=input_result,
            safety_screen=safety_screen,
            routing_mode=payload.routing_mode,
        )

        # Deterministic crisis escalation even if caught only by Judge Agent
        if judge_result.routing_decision.strategy == RoutingStrategy.CRISIS_ESCALATION:
            crisis_text = build_crisis_response_text()
            total_ms = (time.perf_counter() - start) * 1000.0
            trace = PipelineTrace(
                session_id=payload.session_id,
                turn_index=turn_index,
                user_text=payload.text,
                routing_mode=payload.routing_mode,
                status="crisis_escalated",
                input_text_sha256=text_hash,
                safety_screen=safety_screen,
                input_agent=input_result,
                judge_agent=judge_result,
                final_response=crisis_text,
                crisis_resources=list(CRISIS_RESOURCES),
                total_latency_ms=round(total_ms, 3),
            )
            logger.warning(
                "pipeline_judge_crisis_escalated",
                trace_id=trace.trace_id,
                risk_level=judge_result.assessment.risk_level.value,
            )
            return trace

        # Stage 3: Output Agent (strategy-conditioned response generation + post-checks)
        output_result = await self.output_agent.run(
            payload=payload,
            input_result=input_result,
            judge_result=judge_result,
        )

        total_ms = (time.perf_counter() - start) * 1000.0
        trace = PipelineTrace(
            session_id=payload.session_id,
            turn_index=turn_index,
            user_text=payload.text,
            routing_mode=payload.routing_mode,
            status="completed",
            input_text_sha256=text_hash,
            safety_screen=safety_screen,
            input_agent=input_result,
            judge_agent=judge_result,
            output_agent=output_result,
            final_response=output_result.response_text,
            total_latency_ms=round(total_ms, 3),
        )
        logger.info(
            "pipeline_completed",
            trace_id=trace.trace_id,
            routing_mode=trace.routing_mode,
            predicted_label=input_result.predicted_label if input_result else None,
            strategy=output_result.strategy_used.value,
            agreement=judge_result.assessment.classifier_agreement,
            total_latency_ms=trace.total_latency_ms,
        )
        return trace
