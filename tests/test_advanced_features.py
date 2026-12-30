"""Tests for dual-branch late fusion, multi-turn session history, and pilot study feedback API."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pandas as pd
import respx
from fastapi.testclient import TestClient
from pydantic import SecretStr

from equimind.agents.input_agent import InputAgent
from equimind.api.app import create_app
from equimind.config import Settings
from equimind.domain.schemas import HeterogeneousInput, PhysiologicalFeatures
from equimind.ml.datasets import load_tabular_text_dataset
from equimind.ml.registry import ModelRegistry
from equimind.ml.trainer import train_and_register_classifier


def _train_text_and_phys_models(tmp_path: Path) -> Path:
    model_root = tmp_path / "models"

    text_csv = tmp_path / "text.csv"
    pd.DataFrame(
        [
            {"text": "overwhelmed panic deadline exhausted stress", "label": "stress"},
            {"text": "anxious pressure panic overwhelmed stress", "label": "stress"},
            {"text": "deadline panic exhausted anxious stress", "label": "stress"},
            {"text": "calm peaceful relaxed rested steady", "label": "no_stress"},
            {"text": "happy balanced weekend relaxed calm", "label": "no_stress"},
            {"text": "good sleep peaceful rested calm", "label": "no_stress"},
        ]
        * 2
    ).to_csv(text_csv, index=False)
    ds_text = load_tabular_text_dataset(
        text_csv, label_column="label", text_column="text", feature_mode="text_only"
    )
    train_and_register_classifier(
        ds_text,
        output_root=model_root,
        model_id="text_branch_test",
        test_size=0.25,
        cv_folds=2,
        random_seed=42,
    )

    phys_csv = tmp_path / "phys.csv"
    pd.DataFrame(
        [
            {"eda_mean": 1.8, "temp_mean": -1.2, "label": "stress"},
            {"eda_mean": 2.1, "temp_mean": -1.5, "label": "stress"},
            {"eda_mean": 1.5, "temp_mean": -0.9, "label": "stress"},
            {"eda_mean": -1.2, "temp_mean": 1.0, "label": "no_stress"},
            {"eda_mean": -1.5, "temp_mean": 1.3, "label": "no_stress"},
            {"eda_mean": -1.0, "temp_mean": 0.8, "label": "no_stress"},
        ]
        * 2
    ).to_csv(phys_csv, index=False)
    ds_phys = load_tabular_text_dataset(phys_csv, label_column="label", feature_mode="tabular_only")
    train_and_register_classifier(
        ds_phys,
        output_root=model_root,
        model_id="phys_branch_test",
        test_size=0.25,
        cv_folds=2,
        random_seed=42,
    )
    return model_root


def test_dual_branch_fusion_and_honest_skip(tmp_path: Path) -> None:
    model_root = _train_text_and_phys_models(tmp_path)
    reg = ModelRegistry(model_root)
    text_art = reg.load_model("text_branch_test")
    phys_art = reg.load_model("phys_branch_test")
    agent = InputAgent(text_art, phys_artifact=phys_art)

    # Without matching WESAD features -> phys branch honestly skipped
    r_text_only = agent.run(
        HeterogeneousInput(
            text="overwhelmed panic deadline exhausted",
            physiological=PhysiologicalFeatures(heart_rate_bpm=98.0),
        )
    )
    assert r_text_only.fusion_applied is False
    assert r_text_only.branch_results[1].status == "skipped_missing_features"

    # With matching WESAD features -> both branches execute & fuse
    r_fused = agent.run(
        HeterogeneousInput(
            text="overwhelmed panic deadline exhausted",
            physiological=PhysiologicalFeatures(extra={"eda_mean": 2.0, "temp_mean": -1.3}),
        )
    )
    assert r_fused.fusion_applied is True
    assert r_fused.fusion_method == "inverse_normalized_entropy_weighted_tier_fusion"
    assert r_fused.stress_tier.value == "high"
    assert all(b.status == "executed" for b in r_fused.branch_results)
    assert abs(sum(b.weight or 0.0 for b in r_fused.branch_results) - 1.0) < 1e-3


@respx.mock
def test_multiturn_sessions_and_feedback_csv_export(tmp_path: Path) -> None:
    model_root = _train_text_and_phys_models(tmp_path)
    cfg = Settings(
        EQUIMIND_ENV="test",
        EQUIMIND_DATABASE_URL=f"sqlite:///{tmp_path / 'adv.db'}",
        EQUIMIND_MODEL_DIR=model_root,
        EQUIMIND_REPORTS_DIR=tmp_path / "reports",
        EQUIMIND_LLM_PROVIDER="gemini",
        EQUIMIND_LLM_MODEL="gemini-3.5-flash-lite",
        GEMINI_API_KEY=SecretStr("test-key"),
    )

    judge_json = json.dumps(
        {
            "contextual_summary": "User continues feeling tense across turns.",
            "emotional_cues": ["tense"],
            "situational_stressors": ["workload"],
            "assessed_stress_tier": "high",
            "classifier_agreement": "agree",
            "disagreement_explanation": None,
            "risk_level": "low",
            "risk_evidence": [],
            "recommended_focus": "grounding",
            "suggested_strategy": "de_escalation",
            "confidence": 0.9,
        }
    )
    output_json = json.dumps(
        {
            "response_text": "I hear you're carrying a lot right now. Take one slow breath with me.",
            "tone_profile": "calm",
            "actionable_suggestions": ["Pause for 60 seconds"],
            "follow_up_question": "What feels heaviest right now?",
        }
    )
    respx.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent"
    ).mock(
        side_effect=[
            httpx.Response(
                200, json={"candidates": [{"content": {"parts": [{"text": judge_json}]}}]}
            ),
            httpx.Response(
                200, json={"candidates": [{"content": {"parts": [{"text": output_json}]}}]}
            ),
            httpx.Response(
                200, json={"candidates": [{"content": {"parts": [{"text": judge_json}]}}]}
            ),
            httpx.Response(
                200, json={"candidates": [{"content": {"parts": [{"text": output_json}]}}]}
            ),
        ]
    )

    app = create_app(cfg)
    with TestClient(app) as client:
        # Both branches auto-loaded
        health = client.get("/api/v1/health").json()
        assert health["active_model_id"] == "text_branch_test"
        assert health["active_phys_model_id"] == "phys_branch_test"

        # Two turns in same session
        t1 = client.post(
            "/api/v1/support/analyze",
            json={"text": "overwhelmed panic deadline", "session_id": "s-multi"},
        ).json()
        t2 = client.post(
            "/api/v1/support/analyze",
            json={"text": "still anxious and tense", "session_id": "s-multi"},
        ).json()
        assert t1["turn_index"] == 1
        assert t2["turn_index"] == 2

        sessions = client.get("/api/v1/sessions").json()
        assert sessions[0]["session_id"] == "s-multi"
        assert sessions[0]["turn_count"] == 2

        turns = client.get("/api/v1/sessions/s-multi/turns").json()
        assert len(turns) == 2

        # Submit pilot study feedback & export CSV
        fb = client.post(
            "/api/v1/feedback",
            json={
                "trace_id": t1["trace_id"],
                "satisfaction_score": 5,
                "helpfulness_score": 4,
                "empathy_score": 5,
                "perceived_relevance": 5,
                "comment": "Calm and supportive.",
            },
        )
        assert fb.status_code == 200
        fb_sum = client.get("/api/v1/feedback/summary").json()
        assert fb_sum["total_ratings"] == 1
        assert fb_sum["overall"]["satisfaction_mean"] == 5.0

        csv_resp = client.get("/api/v1/feedback/export.csv")
        assert csv_resp.status_code == 200
        assert "satisfaction_score" in csv_resp.text
        assert "Calm and supportive." in csv_resp.text
