"""Wire-protocol tests for real HTTP LLM clients using respx."""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from equimind.domain.schemas import JudgeAssessment
from equimind.exceptions import LLMProviderError, LLMValidationError
from equimind.llm.providers import AnthropicClient, GeminiClient, OpenAICompatibleClient


def _valid_judge_json() -> str:
    return json.dumps(
        {
            "contextual_summary": "User reports acute deadline pressure and short sleep.",
            "emotional_cues": ["overwhelmed", "anxious"],
            "situational_stressors": ["deadline", "sleep deficit"],
            "assessed_stress_tier": "high",
            "classifier_agreement": "agree",
            "disagreement_explanation": None,
            "risk_level": "low",
            "risk_evidence": [],
            "recommended_focus": "brief grounding and triage",
            "suggested_strategy": "de_escalation",
            "confidence": 0.88,
        }
    )


@respx.mock
async def test_gemini_client_parses_structured_json_and_usage() -> None:
    route = respx.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": _valid_judge_json()}]}}],
                "usageMetadata": {
                    "promptTokenCount": 120,
                    "candidatesTokenCount": 60,
                    "totalTokenCount": 180,
                },
            },
        )
    )

    client = GeminiClient(api_key="test-key", max_retries=0)
    parsed, meta = await client.complete_json(
        system_prompt="sys",
        user_prompt="user",
        schema=JudgeAssessment,
        model="gemini-2.5-flash",
    )
    assert route.called
    assert parsed.suggested_strategy.value == "de_escalation"
    assert meta.usage.total_tokens == 180
    assert len(meta.prompt_sha256) == 64


@respx.mock
async def test_openai_compatible_retries_on_503_and_rejects_bad_schema() -> None:
    route = respx.post("http://localhost:11434/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(503, text="temporarily unavailable"),
            httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": _valid_judge_json()}}],
                    "usage": {"prompt_tokens": 90, "completion_tokens": 50, "total_tokens": 140},
                },
            ),
        ]
    )

    client = OpenAICompatibleClient(
        base_url="http://localhost:11434/v1",
        api_key=None,
        provider_name="openai_compatible",
        max_retries=1,
    )
    parsed, meta = await client.complete_json(
        system_prompt="sys",
        user_prompt="user",
        schema=JudgeAssessment,
        model="llama3.1",
    )
    assert route.call_count == 2
    assert parsed.classifier_agreement == "agree"
    assert meta.usage.total_tokens == 140

    # Invalid JSON schema must raise LLMValidationError
    respx.post("http://localhost:11434/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"wrong": true}'}}]},
        )
    )
    with pytest.raises(LLMValidationError):
        await client.complete_json(
            system_prompt="sys",
            user_prompt="user",
            schema=JudgeAssessment,
            model="llama3.1",
        )


@respx.mock
async def test_anthropic_client_parses_and_handles_http_error() -> None:
    respx.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": f"```json\n{_valid_judge_json()}\n```"}],
                "usage": {"input_tokens": 100, "output_tokens": 70},
            },
        )
    )
    client = AnthropicClient(api_key="sk-ant-test", max_retries=0)
    parsed, meta = await client.complete_json(
        system_prompt="sys",
        user_prompt="user",
        schema=JudgeAssessment,
        model="claude-3-5-sonnet-latest",
    )
    assert parsed.assessed_stress_tier == "high"
    assert meta.usage.total_tokens == 170

    respx.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(401, text="invalid key")
    )
    with pytest.raises(LLMProviderError):
        await client.complete_json(
            system_prompt="sys",
            user_prompt="user",
            schema=JudgeAssessment,
            model="claude-3-5-sonnet-latest",
        )
