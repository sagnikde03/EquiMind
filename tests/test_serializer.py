"""Tests for deterministic heterogeneous feature-to-NL serialization."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from equimind.domain.schemas import BehavioralFeatures, HeterogeneousInput, PhysiologicalFeatures
from equimind.features.serializer import extract_tabular_dict, serialize_heterogeneous_input


def test_text_only_records_missing_groups() -> None:
    payload = HeterogeneousInput(text="Feeling steady after my walk today.")
    bundle = serialize_heterogeneous_input(payload)

    assert bundle.missing_groups == ["physiological", "behavioral"]
    assert bundle.observations == []
    assert bundle.combined_input_text == payload.text


def test_multimodal_serialization_includes_units_and_references() -> None:
    payload = HeterogeneousInput(
        text="Tight deadline tomorrow and barely slept.",
        physiological=PhysiologicalFeatures(heart_rate_bpm=108.0, hrv_rmssd_ms=19.5),
        behavioral=BehavioralFeatures(sleep_duration_hours=4.5, work_hours=11.0),
        context_tags=["Deadline", "  work "],
    )
    bundle = serialize_heterogeneous_input(payload)

    assert bundle.missing_groups == []
    assert len(bundle.observations) == 6
    assert "Heart rate: 108.0 bpm" in bundle.structured_description
    assert "elevated above typical resting adult range" in bundle.structured_description
    assert "Heart rate variability (RMSSD): 19.5 ms" in bundle.structured_description
    assert "Sleep duration: 4.5 hours" in bundle.structured_description
    assert "[Structured Signals]" in bundle.combined_input_text

    tabular = extract_tabular_dict(payload.physiological, payload.behavioral)
    assert tabular["heart_rate_bpm"] == 108.0
    assert tabular["hrv_rmssd_ms"] == 19.5
    assert tabular["sleep_duration_hours"] == 4.5
    assert tabular["work_hours"] == 11.0


def test_physiological_validation_rejects_impossible_values() -> None:
    with pytest.raises(ValidationError):
        PhysiologicalFeatures(heart_rate_bpm=500.0)
    with pytest.raises(ValidationError):
        BehavioralFeatures(sleep_duration_hours=30.0)
