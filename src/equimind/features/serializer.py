"""Deterministic conversion of physiological & behavioral signals to natural language.

Reference notes are non-diagnostic general population context and explicitly remind
downstream reasoning models to interpret values relative to personal baselines.
"""

from __future__ import annotations

from dataclasses import dataclass

from equimind.domain.schemas import (
    BehavioralFeatures,
    HeterogeneousInput,
    PhysiologicalFeatures,
    SerializedFeatureBundle,
    SerializedObservation,
)

SERIALIZER_VERSION = "1.0.0"


@dataclass(frozen=True)
class FeatureSpec:
    label: str
    unit: str
    low_ref: float | None = None
    high_ref: float | None = None
    low_note: str = "below typical population reference"
    high_note: str = "above typical population reference"
    in_note: str = "within typical population reference"
    precision: int = 1


PHYSIOLOGICAL_SPECS: dict[str, FeatureSpec] = {
    "heart_rate_bpm": FeatureSpec(
        label="Heart rate",
        unit="bpm",
        low_ref=60.0,
        high_ref=100.0,
        low_note="below typical resting adult range (60–100 bpm; depends on fitness/activity)",
        high_note="elevated above typical resting adult range (60–100 bpm)",
        in_note="within typical resting adult range (60–100 bpm)",
        precision=1,
    ),
    "hrv_rmssd_ms": FeatureSpec(
        label="Heart rate variability (RMSSD)",
        unit="ms",
        low_ref=25.0,
        high_ref=75.0,
        low_note="lower than typical resting adult reference (25–75 ms; may reflect physiological strain)",
        high_note="above typical adult reference (25–75 ms)",
        in_note="within typical adult reference (25–75 ms)",
        precision=1,
    ),
    "eda_microsiemens": FeatureSpec(
        label="Electrodermal activity (EDA)",
        unit="µS",
        low_ref=0.5,
        high_ref=10.0,
        low_note="low skin conductance level (<0.5 µS)",
        high_note="elevated skin conductance (>10 µS; consistent with higher autonomic arousal)",
        in_note="moderate skin conductance (0.5–10 µS)",
        precision=2,
    ),
    "skin_temp_celsius": FeatureSpec(
        label="Skin temperature",
        unit="°C",
        low_ref=30.0,
        high_ref=35.5,
        low_note="cooler peripheral skin temperature (<30.0 °C)",
        high_note="warmer peripheral skin temperature (>35.5 °C)",
        in_note="typical peripheral skin temperature (30.0–35.5 °C)",
        precision=2,
    ),
    "respiration_rate_bpm": FeatureSpec(
        label="Respiration rate",
        unit="breaths/min",
        low_ref=12.0,
        high_ref=20.0,
        low_note="below typical resting adult rate (12–20 breaths/min)",
        high_note="elevated above typical resting adult rate (12–20 breaths/min)",
        in_note="within typical resting adult rate (12–20 breaths/min)",
        precision=1,
    ),
    "spo2_percent": FeatureSpec(
        label="Blood oxygen saturation (SpO2)",
        unit="%",
        low_ref=95.0,
        high_ref=100.0,
        low_note="below typical healthy range (95–100%; verify sensor reading)",
        high_note="at upper bound",
        in_note="within typical healthy range (95–100%)",
        precision=1,
    ),
    "blood_pressure_systolic_mmhg": FeatureSpec(
        label="Systolic blood pressure",
        unit="mmHg",
        low_ref=90.0,
        high_ref=120.0,
        low_note="below typical normal range (<90 mmHg)",
        high_note="above typical normal range (>120 mmHg)",
        in_note="within typical normal range (90–120 mmHg)",
        precision=0,
    ),
    "blood_pressure_diastolic_mmhg": FeatureSpec(
        label="Diastolic blood pressure",
        unit="mmHg",
        low_ref=60.0,
        high_ref=80.0,
        low_note="below typical normal range (<60 mmHg)",
        high_note="above typical normal range (>80 mmHg)",
        in_note="within typical normal range (60–80 mmHg)",
        precision=0,
    ),
}

BEHAVIORAL_SPECS: dict[str, FeatureSpec] = {
    "sleep_duration_hours": FeatureSpec(
        label="Sleep duration",
        unit="hours",
        low_ref=7.0,
        high_ref=9.0,
        low_note="below typical adult recommendation (7–9 h)",
        high_note="above typical adult recommendation (7–9 h)",
        in_note="within typical adult recommendation (7–9 h)",
        precision=1,
    ),
    "sleep_quality_score": FeatureSpec(
        label="Self-reported sleep quality",
        unit="/10",
        low_ref=6.0,
        high_ref=10.0,
        low_note="lower perceived sleep quality (<6/10)",
        high_note="high perceived sleep quality",
        in_note="moderate-to-good perceived sleep quality (6–10/10)",
        precision=1,
    ),
    "steps_count": FeatureSpec(
        label="Daily steps",
        unit="steps",
        low_ref=4000.0,
        high_ref=15000.0,
        low_note="low daily step count (<4,000 steps)",
        high_note="very high daily step count (>15,000 steps)",
        in_note="typical moderate daily step count",
        precision=0,
    ),
    "moderate_vigorous_activity_min": FeatureSpec(
        label="Moderate-to-vigorous activity",
        unit="min",
        low_ref=20.0,
        high_ref=120.0,
        low_note="below typical daily movement goal (<20 min)",
        high_note="high daily exercise volume (>120 min)",
        in_note="within typical active daily range (20–120 min)",
        precision=0,
    ),
    "screen_time_hours": FeatureSpec(
        label="Daily screen time",
        unit="hours",
        low_ref=0.0,
        high_ref=6.0,
        low_note="minimal screen time",
        high_note="extended screen exposure (>6 h/day)",
        in_note="moderate screen time (0–6 h/day)",
        precision=1,
    ),
    "work_hours": FeatureSpec(
        label="Work duration",
        unit="hours",
        low_ref=0.0,
        high_ref=9.0,
        low_note="non-work day",
        high_note="long workday (>9 h)",
        in_note="standard workday duration (<=9 h)",
        precision=1,
    ),
    "caffeine_mg": FeatureSpec(
        label="Caffeine intake",
        unit="mg",
        low_ref=0.0,
        high_ref=400.0,
        low_note="no caffeine",
        high_note="above typical adult guideline (>400 mg/day)",
        in_note="within typical adult guideline (<=400 mg/day)",
        precision=0,
    ),
    "social_interaction_min": FeatureSpec(
        label="Social interaction",
        unit="min",
        low_ref=15.0,
        high_ref=240.0,
        low_note="limited social contact (<15 min)",
        high_note="high social interaction (>240 min)",
        in_note="moderate social interaction",
        precision=0,
    ),
}


def _reference_note(value: float, spec: FeatureSpec) -> str:
    if spec.low_ref is not None and value < spec.low_ref:
        return spec.low_note
    if spec.high_ref is not None and value > spec.high_ref:
        return spec.high_note
    return spec.in_note


def _format_value(value: float | int, precision: int) -> str:
    if precision == 0:
        return f"{round(value):,}"
    return f"{value:.{precision}f}"


def _serialize_group(
    group_name: str,
    model_dict: dict[str, float | int | str | None],
    specs: dict[str, FeatureSpec],
    extra: dict[str, float] | dict[str, float | str],
) -> list[SerializedObservation]:
    observations: list[SerializedObservation] = []
    for key, spec in specs.items():
        val = model_dict.get(key)
        if val is None or isinstance(val, str):
            continue
        numeric = float(val)
        note = _reference_note(numeric, spec)
        formatted = _format_value(numeric, spec.precision)
        unit_str = f" {spec.unit}" if spec.unit != "/10" else "/10"
        clause = f"{spec.label}: {formatted}{unit_str} ({note})"
        observations.append(
            SerializedObservation(
                group=group_name,  # type: ignore[arg-type]
                feature_name=key,
                raw_value=val,
                unit=spec.unit,
                reference_note=note,
                clause=clause,
            )
        )

    for key, val in sorted(extra.items()):
        clause = f"{key.replace('_', ' ')}: {val} (custom feature, no reference range configured)"
        observations.append(
            SerializedObservation(
                group=group_name,  # type: ignore[arg-type]
                feature_name=key,
                raw_value=val,
                unit=None,
                reference_note="custom feature without reference range",
                clause=clause,
            )
        )
    return observations


def extract_tabular_dict(
    physiological: PhysiologicalFeatures | None,
    behavioral: BehavioralFeatures | None,
) -> dict[str, float]:
    """Flatten numeric physiological and behavioral inputs for tabular ML inference."""
    flat: dict[str, float] = {}
    if physiological is not None:
        for key, val in physiological.model_dump(exclude={"extra"}).items():
            if val is not None:
                flat[key] = float(val)
        for key, val in physiological.extra.items():
            flat[key] = float(val)
    if behavioral is not None:
        for key, val in behavioral.model_dump(exclude={"extra"}).items():
            if val is not None:
                flat[key] = float(val)
        for key, val in behavioral.extra.items():
            if isinstance(val, (int, float)):
                flat[key] = float(val)
    return flat


def serialize_heterogeneous_input(payload: HeterogeneousInput) -> SerializedFeatureBundle:
    """Convert optional physiological, behavioral, and context inputs into structured NL."""
    observations: list[SerializedObservation] = []
    missing_groups: list[str] = []

    if payload.physiological is not None and payload.physiological.has_any_value():
        observations.extend(
            _serialize_group(
                "physiological",
                payload.physiological.model_dump(exclude={"extra"}),
                PHYSIOLOGICAL_SPECS,
                payload.physiological.extra,
            )
        )
    else:
        missing_groups.append("physiological")

    if payload.behavioral is not None and payload.behavioral.has_any_value():
        observations.extend(
            _serialize_group(
                "behavioral",
                payload.behavioral.model_dump(exclude={"extra"}),
                BEHAVIORAL_SPECS,
                payload.behavioral.extra,
            )
        )
    else:
        missing_groups.append("behavioral")

    for tag in payload.context_tags:
        observations.append(
            SerializedObservation(
                group="context",
                feature_name="context_tag",
                raw_value=tag,
                unit=None,
                reference_note="user-provided situational context tag",
                clause=f"Context tag: {tag}",
            )
        )

    if not observations:
        structured = (
            "No physiological, behavioral, or context signals were provided (text-only input)."
        )
        combined = payload.text
    else:
        sections: list[str] = []
        for group_label, group_key in (
            ("Physiological signals", "physiological"),
            ("Behavioral signals", "behavioral"),
            ("Context tags", "context"),
        ):
            items = [obs.clause for obs in observations if obs.group == group_key]
            if items:
                sections.append(f"{group_label}: " + "; ".join(items) + ".")
        if missing_groups:
            sections.append(f"Not provided: {', '.join(missing_groups)}.")
        structured = " ".join(sections)
        combined = f"{payload.text}\n\n[Structured Signals]\n{structured}"

    return SerializedFeatureBundle(
        serializer_version=SERIALIZER_VERSION,
        observations=observations,
        missing_groups=missing_groups,
        structured_description=structured,
        combined_input_text=combined,
    )
