"""Tests for real ML dataset loading, training, attribution, registry checks, and metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from equimind.agents.input_agent import InputAgent
from equimind.domain.schemas import BehavioralFeatures, HeterogeneousInput, PhysiologicalFeatures
from equimind.exceptions import ModelArtifactError
from equimind.ml.datasets import load_tabular_text_dataset
from equimind.ml.metrics import (
    compute_classification_metrics,
    jensen_shannon_divergence,
    mcnemar_exact_test,
    paired_bootstrap_macro_f1_diff,
)
from equimind.ml.registry import ModelRegistry
from equimind.ml.trainer import train_and_register_classifier


def _write_unit_fixture_csv(path: Path) -> Path:
    """Create a tiny deterministic unit-test fixture strictly inside pytest tmp_path."""
    rows = []
    stressed_texts = [
        "overwhelmed deadline panic exhausted cannot sleep",
        "anxious workload pressure racing heart stressed",
        "burnout tension tight chest impossible schedule",
        "frantic deadline crunch sleepless stressed out",
        "exhausted constant meetings overwhelmed anxious",
        "high pressure exam dread panic insomnia",
    ]
    calm_texts = [
        "relaxed morning walk refreshed well rested calm",
        "peaceful weekend balanced workload happy steady",
        "good sleep clear mind comfortable peaceful day",
        "energized calm breathing steady pace relaxed",
        "content restful evening enjoying quiet hobby",
        "refreshed after rest manageable tasks calm",
    ]
    for i in range(6):
        rows.append(
            {
                "subject_id": f"s{i}",
                "text": stressed_texts[i],
                "heart_rate_bpm": 98.0 + i * 2.0,
                "hrv_rmssd_ms": 20.0 + i,
                "sleep_duration_hours": 4.5 + i * 0.1,
                "label": "stress",
            }
        )
        rows.append(
            {
                "subject_id": f"c{i}",
                "text": calm_texts[i],
                "heart_rate_bpm": 62.0 + i * 1.5,
                "hrv_rmssd_ms": 62.0 + i,
                "sleep_duration_hours": 7.8 + i * 0.1,
                "label": "no_stress",
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


@pytest.mark.parametrize("algorithm", ["logistic_regression", "linear_svc_calibrated"])
def test_train_register_verify_and_attribute(tmp_path: Path, algorithm: str) -> None:
    csv_path = _write_unit_fixture_csv(tmp_path / "fixture.csv")
    ds = load_tabular_text_dataset(
        csv_path,
        label_column="label",
        text_column="text",
        group_column="subject_id",
        feature_mode="multimodal",
    )
    assert ds.feature_mode == "multimodal"
    assert len(ds.numeric_columns) == 3

    model_root = tmp_path / "models"
    outcome = train_and_register_classifier(
        ds,
        output_root=model_root,
        algorithm=algorithm,  # type: ignore[arg-type]
        test_size=0.25,
        cv_folds=3,
        random_seed=42,
    )
    assert outcome.metadata.split_strategy == "group_shuffle_split(subject_id)"
    assert outcome.artifact_path.exists()
    assert 0.0 <= outcome.metadata.test_metrics["macro_f1"] <= 1.0

    registry = ModelRegistry(model_root)
    loaded = registry.load_model(outcome.metadata.model_id)
    assert loaded is not None

    agent = InputAgent(loaded, uncertainty_threshold=0.5)
    pred = agent.run(
        HeterogeneousInput(
            text="overwhelmed deadline panic exhausted",
            physiological=PhysiologicalFeatures(heart_rate_bpm=108.0, hrv_rmssd_ms=18.0),
            behavioral=BehavioralFeatures(sleep_duration_hours=4.0),
        )
    )
    assert pred.predicted_label == "stress"
    assert len(pred.top_attributions) > 0
    assert abs(sum(pred.probabilities.values()) - 1.0) < 1e-4

    # Tampering must fail SHA-256 verification
    outcome.artifact_path.write_bytes(outcome.artifact_path.read_bytes() + b"corrupt")
    with pytest.raises(ModelArtifactError):
        registry.load_model(outcome.metadata.model_id)


def test_input_agent_does_not_pollute_text_only_features_with_signal_templates(
    tmp_path: Path,
) -> None:
    csv_path = _write_unit_fixture_csv(tmp_path / "fixture.csv")
    ds = load_tabular_text_dataset(
        csv_path,
        label_column="label",
        text_column="text",
        feature_mode="text_only",
    )
    outcome = train_and_register_classifier(
        ds,
        output_root=tmp_path / "models",
        algorithm="logistic_regression",
        test_size=0.25,
        cv_folds=2,
        random_seed=42,
    )
    loaded = ModelRegistry(tmp_path / "models").load_model(outcome.metadata.model_id)
    assert loaded is not None
    agent = InputAgent(loaded)

    with_signals = agent.run(
        HeterogeneousInput(
            text="relaxed calm peaceful rested",
            physiological=PhysiologicalFeatures(heart_rate_bpm=64.0, hrv_rmssd_ms=65.0),
            behavioral=BehavioralFeatures(sleep_duration_hours=8.0),
        )
    )
    without_signals = agent.run(HeterogeneousInput(text="relaxed calm peaceful rested"))
    assert with_signals.probabilities == without_signals.probabilities
    assert "Heart rate: 64.0 bpm" in with_signals.serialized_features.structured_description


def test_metrics_and_statistical_tests() -> None:
    y_true = ["low", "low", "high", "high", "low", "high"]
    pred_a = ["low", "low", "high", "high", "low", "low"]
    pred_b = ["high", "low", "low", "high", "high", "low"]
    probs_a = np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9], [0.7, 0.3], [0.6, 0.4]])

    metrics = compute_classification_metrics(
        y_true, pred_a, labels=["high", "low"], probabilities=probs_a
    )
    assert metrics["macro_f1"] > 0.7
    assert metrics["brier_score"] is not None
    assert metrics["ece"] is not None

    ci = paired_bootstrap_macro_f1_diff(
        y_true, pred_a, pred_b, labels=["high", "low"], n_bootstrap=200
    )
    assert ci["ci95_low"] <= ci["mean_diff"] <= ci["ci95_high"]

    mcn = mcnemar_exact_test(y_true, pred_a, pred_b)
    assert mcn["discordant_pairs"] == 3
    assert 0.0 <= mcn["exact_p_value"] <= 1.0

    assert jensen_shannon_divergence({"a": 5, "b": 5}, {"a": 5, "b": 5}) == 0.0
    assert jensen_shannon_divergence({"a": 10}, {"b": 10}) == 1.0
