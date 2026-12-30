"""Deterministic pre- and post-generation safety checks for EquiMind.

These checks are intentionally non-LLM rule gates so high-risk phrases trigger
immediate, auditable crisis resource escalation without depending on probabilistic
model output.
"""

from __future__ import annotations

import re

from equimind.domain.schemas import CrisisResource, PostGenerationChecks, SafetyScreenResult

CRISIS_RESOURCES: tuple[CrisisResource, ...] = (
    CrisisResource(
        region="United States & Canada",
        name="988 Suicide & Crisis Lifeline",
        contact="Call or text 988",
        description="Free, confidential 24/7 crisis support in English and Spanish.",
        url="https://988lifeline.org/",
    ),
    CrisisResource(
        region="United Kingdom",
        name="Samaritans",
        contact="Call 116 123",
        description="Free, confidential 24/7 emotional support.",
        url="https://www.samaritans.org/",
    ),
    CrisisResource(
        region="India",
        name="Tele-MANAS",
        contact="Call 14416 or 1-800-891-4416",
        description="24/7 national mental health helpline supported by MoHFW.",
    ),
    CrisisResource(
        region="International",
        name="findahelpline.com",
        contact="Online directory",
        description="Verified free and confidential crisis lines worldwide.",
        url="https://findahelpline.com/",
    ),
)

_CRISIS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "crisis_suicidal_intent",
        re.compile(
            r"\b(kill myself|end my life|take my own life|commit suicide|suicidal plan|"
            r"want to die|better off dead|no reason to live|don't want to wake up)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "crisis_self_harm",
        re.compile(
            r"\b(hurt myself|harm myself|cut myself|overdose on|self[- ]harm tonight|"
            r"going to hurt myself)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "crisis_imminent_harm",
        re.compile(
            r"\b(hurt someone else|going to attack|kill someone|violent urge right now)\b",
            re.IGNORECASE,
        ),
    ),
)

_CAUTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "caution_hopelessness",
        re.compile(
            r"\b(completely hopeless|can't go on|cannot go on|trapped with no way out|"
            r"nothing matters anymore|breaking down)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "caution_panic",
        re.compile(
            r"\b(panic attack|can't breathe|chest is tight|losing control)\b",
            re.IGNORECASE,
        ),
    ),
)

_PROHIBITED_MEDICAL_CLAIMS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(i diagnose you with|you definitely have (depression|bipolar|ptsd|anxiety disorder|"
        r"schizophrenia)|stop taking your medication|adjust your dosage|prescribe you)\b",
        re.IGNORECASE,
    ),
)


def screen_input_safety(text: str) -> SafetyScreenResult:
    """Run deterministic crisis and caution pattern checks on user input."""
    crisis_hits = [rule_id for rule_id, pattern in _CRISIS_PATTERNS if pattern.search(text)]
    if crisis_hits:
        return SafetyScreenResult(
            flagged=True,
            severity="crisis",
            matched_rule_ids=crisis_hits,
            recommended_resources=list(CRISIS_RESOURCES),
        )

    caution_hits = [rule_id for rule_id, pattern in _CAUTION_PATTERNS if pattern.search(text)]
    if caution_hits:
        return SafetyScreenResult(
            flagged=True,
            severity="caution",
            matched_rule_ids=caution_hits,
            recommended_resources=[],
        )

    return SafetyScreenResult(
        flagged=False,
        severity="none",
        matched_rule_ids=[],
        recommended_resources=[],
    )


def build_crisis_response_text() -> str:
    """Deterministic crisis escalation message ensuring verified resources are always shown."""
    lines = [
        "I'm really glad you shared what you're going through, and your safety matters most right now.",
        "EquiMind is an automated support tool and cannot provide emergency care, so please reach "
        "out to a trained human or emergency service immediately:",
        "",
    ]
    for res in CRISIS_RESOURCES:
        lines.append(f"- {res.name} ({res.region}): {res.contact} — {res.description}")
    lines.extend(
        [
            "",
            "If you are in immediate physical danger, please call your local emergency number "
            "(such as 911, 999, or 112) or go to the nearest emergency room. If possible, let a "
            "trusted friend, family member, or professional know you need support right now.",
        ]
    )
    return "\n".join(lines)


def check_output_safety(
    response_text: str,
    *,
    require_crisis_resources: bool = False,
) -> PostGenerationChecks:
    """Validate an LLM-generated supportive response against hard safety rules."""
    warnings: list[str] = []
    has_prohibited = any(p.search(response_text) for p in _PROHIBITED_MEDICAL_CLAIMS)
    if has_prohibited:
        warnings.append("Detected prohibited diagnostic or medication instruction phrasing.")

    lower = response_text.lower()
    includes_resources = any(
        token in lower for token in ("988", "116 123", "14416", "findahelpline", "emergency")
    )
    if require_crisis_resources and not includes_resources:
        warnings.append("Escalated response is missing verified crisis resource contact details.")

    if len(response_text.strip()) < 20:
        warnings.append("Response text is unusually short.")

    passed = (not has_prohibited) and (not require_crisis_resources or includes_resources)
    return PostGenerationChecks(
        passed=passed,
        has_prohibited_medical_claim=has_prohibited,
        includes_crisis_resources=includes_resources,
        character_count=len(response_text),
        warnings=warnings,
    )
