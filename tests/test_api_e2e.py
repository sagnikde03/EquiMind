"""End-to-end FastAPI integration tests covering honest errors, auth, auditing, and crisis safety."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pandas as pd
import respx
from fastapi.testclient import TestClient
from pydantic import SecretStr

from equimind.api.app import create_app
from equimind.config import Settings
from equimind.ml.datasets import load_tabular_text_dataset
from equimind.ml.trainer import train_and_register_classifier


def _train_fixture_model(tmp_path: Path) -> Path:
    csv_path = tmp_path / "unit_fixture.csv"
    rows = [
        {"text": "overwhelmed deadline panic exhausted stress", "label": "stress"},
        {"text": "anxious workload pressure overwhelmed stress", "label": "stress"},
        {"text": "burnout tension panic deadline overwhelmed", "label": "stress"},
        {"text": "panic exhausted deadline anxious stressed", "label": "stress"},
        {"text": "stressed overwhelmed workload panic exhausted", "label": "stress"},
        {"text": "deadline panic exhausted anxious overwhelmed", "label": "stress"},
        {"text": "relaxed peaceful rested calm steady", "label": "no_stress"},
        {"text": "happy balanced steady weekend relaxed", "label": "no_stress"},
        {"text": "good sleep clear mind relaxed peaceful", "label": "no_stress"},
        {"text": "calm peaceful happy rested balanced", "label": "no_stress"},
        {"text": "steady relaxed peaceful good sleep", "label": "no_stress"},
        {"text": "rested calm happy weekend peaceful", "label": "no_stress"},
    ]
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    ds = load_tabular_text_dataset(
        csv_path,
        label_column="label",
        text_column="text",
        feature_mode="text_only",
    )
    model_dir = tmp_path / "models"
    train_and_register_classifier(
        ds,
        output_root=model_dir,
        c_reg=5.0,
        test_size=0.25,
        cv_folds=2,
        random_seed=42,
    )
    return model_dir


def test_unconfigured_service_returns_honest_503(tmp_path: Path) -> None:
    cfg = Settings(
        EQUIMIND_ENV="test",
        EQUIMIND_DATABASE_URL=f"sqlite:///{tmp_path / 'test.db'}",
        EQUIMIND_MODEL_DIR=tmp_path / "empty_models",
        EQUIMIND_REPORTS_DIR=tmp_path / "reports",
        GEMINI_API_KEY=None,
    )
    app = create_app(cfg)
    with TestClient(app) as client:
        health = client.get("/api/v1/health").json()
        assert health["classifier_loaded"] is False
        assert health["llm_configured"] is False

        resp = client.post("/api/v1/input-agent/classify", json={"text": "hello"})
        assert resp.status_code == 503
        assert resp.json()["error"]["code"] == "model_not_loaded"

        resp_full = client.post("/api/v1/support/analyze", json={"text": "feeling stressed"})
        assert resp_full.status_code == 503


def test_crisis_short_circuit_and_api_key_enforcement(tmp_path: Path) -> None:
    cfg = Settings(
        EQUIMIND_ENV="test",
        EQUIMIND_DATABASE_URL=f"sqlite:///{tmp_path / 'test.db'}",
        EQUIMIND_MODEL_DIR=tmp_path / "empty_models",
        EQUIMIND_REPORTS_DIR=tmp_path / "reports",
        EQUIMIND_API_KEY=SecretStr("topsecret"),
        GEMINI_API_KEY=None,
    )
    app = create_app(cfg)
    with TestClient(app) as client:
        unauth = client.post("/api/v1/support/analyze", json={"text": "hi"})
        assert unauth.status_code == 401

        crisis = client.post(
            "/api/v1/support/analyze",
            headers={"X-API-Key": "topsecret"},
            json={"text": "I want to end my life right now."},
        )
        assert crisis.status_code == 200
        body = crisis.json()
        assert body["status"] == "crisis_escalated"
        assert "988" in body["final_response"]

        # Trace must be persisted and queryable
        traces = client.get("/api/v1/audit/traces", headers={"X-API-Key": "topsecret"}).json()
        assert traces["total"] == 1
        assert traces["items"][0]["status"] == "crisis_escalated"


@respx.mock
def test_full_pipeline_end_to_end_persists_and_computes_routing_shift(tmp_path: Path) -> None:
    model_dir = _train_fixture_model(tmp_path)
    cfg = Settings(
        EQUIMIND_ENV="test",
        EQUIMIND_DATABASE_URL=f"sqlite:///{tmp_path / 'e2e.db'}",
        EQUIMIND_MODEL_DIR=model_dir,
        EQUIMIND_REPORTS_DIR=tmp_path / "reports",
        EQUIMIND_LLM_PROVIDER="gemini",
        EQUIMIND_LLM_MODEL="gemini-2.5-flash",
        GEMINI_API_KEY=SecretStr("test-gemini-key"),
    )

    judge_payload = json.dumps(
        {
            "contextual_summary": "The user reports deadline pressure and anxiety.",
            "emotional_cues": ["anxious"],
            "situational_stressors": ["deadline"],
            "assessed_stress_tier": "high",
            "classifier_agreement": "agree",
            "disagreement_explanation": None,
            "risk_level": "low",
            "risk_evidence": [],
            "recommended_focus": "grounding",
            "suggested_strategy": "reflective_support",
            "confidence": 0.9,
        }
    )
    output_payload = json.dumps(
        {
            "response_text": (
                "That sounds like a heavy crunch right now. Let's take one slow exhale together "
                "and pause before deciding the single next step."
            ),
            "tone_profile": "calm and grounding",
            "actionable_suggestions": ["Take three slow breaths", "Write down only the top 1 task"],
            "follow_up_question": "What feels most pressing in the next hour?",
        }
    )

    respx.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
    ).mock(
        side_effect=[
            # Run 1 (conditioned): judge -> output
            httpx.Response(
                200, json={"candidates": [{"content": {"parts": [{"text": judge_payload}]}}]}
            ),
            httpx.Response(
                200, json={"candidates": [{"content": {"parts": [{"text": output_payload}]}}]}
            ),
            # Run 2 (unconditioned): judge -> output
            httpx.Response(
                200, json={"candidates": [{"content": {"parts": [{"text": judge_payload}]}}]}
            ),
            httpx.Response(
                200, json={"candidates": [{"content": {"parts": [{"text": output_payload}]}}]}
            ),
        ]
    )

    app = create_app(cfg)
    with TestClient(app) as client:
        # Standalone Input Agent check
        cls_resp = client.post(
            "/api/v1/input-agent/classify",
            json={"text": "overwhelmed deadline panic exhausted"},
        )
        assert cls_resp.status_code == 200
        assert cls_resp.json()["predicted_label"] == "stress"

        # Full run: conditioned vs unconditioned
        r_cond = client.post(
            "/api/v1/support/analyze",
            json={"text": "overwhelmed deadline panic exhausted", "routing_mode": "conditioned"},
        )
        assert r_cond.status_code == 200
        t_cond = r_cond.json()
        assert t_cond["status"] == "completed"
        assert t_cond["judge_agent"]["routing_decision"]["strategy"] == "de_escalation"
        assert t_cond["output_agent"]["post_checks"]["passed"] is True

        r_uncond = client.post(
            "/api/v1/support/analyze",
            json={"text": "overwhelmed deadline panic exhausted", "routing_mode": "unconditioned"},
        )
        assert r_uncond.status_code == 200
        t_uncond = r_uncond.json()
        assert t_uncond["judge_agent"]["routing_decision"]["strategy"] == "reflective_support"

        # Routing shift endpoint must report measurable non-zero divergence
        shift = client.get("/api/v1/eval/routing-shift").json()
        assert shift["conditioned_total"] == 1
        assert shift["unconditioned_total"] == 1
        assert shift["jensen_shannon_divergence"] > 0.5

        # Audit summary & trace replay
        summary = client.get("/api/v1/audit/summary").json()
        assert summary["total_traces"] == 2
        replay = client.get(f"/api/v1/audit/traces/{t_cond['trace_id']}").json()
        assert replay["trace_id"] == t_cond["trace_id"]
