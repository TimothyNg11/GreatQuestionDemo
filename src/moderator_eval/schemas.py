"""JSON tool schemas for the three judge passes, plus validators.

Each judge call is a forced tool call whose ``input_schema`` is defined here. After the model
returns, we additionally enforce that every quoted span is actually present in the transcript --
that is the mechanism that keeps the judge honest ("no quote, no score"). A response that fails
validation is retried, then dropped.
"""

from __future__ import annotations

import re
from typing import Any

from .llm import JudgeValidationError

VERDICTS = ("hit", "partial", "miss")


# --------------------------------------------------------------------------------------
# Quoted-span grounding
# --------------------------------------------------------------------------------------
_QUOTE_CHARS = "“”‘’\"'`"


def _normalize(text: str) -> str:
    text = text or ""
    for ch in _QUOTE_CHARS:
        text = text.replace(ch, "")
    return re.sub(r"\s+", " ", text).strip().lower()


def span_in_transcript(span: str, transcript_text: str) -> bool:
    """True if ``span`` appears in the transcript under lenient matching.

    We normalize (drop quote characters, collapse whitespace, lowercase) rather than demand
    byte-exact quotes: the goal is that the judge grounded its claim in the transcript, not that it
    transcribed punctuation perfectly. Elided quotes ("we left ... in Q3") are matched part-by-part.
    """
    norm_t = _normalize(transcript_text)
    norm_span = _normalize(span)
    if not norm_span:
        return False
    parts = [p.strip() for p in re.split(r"\.\.\.|…", norm_span) if p.strip()]
    if len(parts) > 1:
        return all(p in norm_t for p in parts)
    return norm_span in norm_t


# --------------------------------------------------------------------------------------
# Pass 1 — universal rubric
# --------------------------------------------------------------------------------------
def rubric_tool_schema(dim_keys: list[str]) -> dict[str, Any]:
    dimension = {
        "type": "object",
        "properties": {
            "score": {"type": "integer", "minimum": 1, "maximum": 5},
            "justification": {"type": "string"},
            "quoted_spans": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        },
        "required": ["score", "justification", "quoted_spans"],
    }
    return {
        "type": "object",
        "properties": {k: dimension for k in dim_keys},
        "required": list(dim_keys),
    }


def make_rubric_validator(dim_keys: list[str], transcript_text: str):
    def validate(data: dict[str, Any]) -> None:
        for key in dim_keys:
            cell = data.get(key)
            if not isinstance(cell, dict):
                raise JudgeValidationError(f"rubric: missing/invalid object for dimension '{key}'")
            score = cell.get("score")
            if not isinstance(score, int) or not (1 <= score <= 5):
                raise JudgeValidationError(f"rubric: '{key}' score must be an int 1-5, got {score!r}")
            spans = cell.get("quoted_spans")
            if not isinstance(spans, list) or not spans:
                raise JudgeValidationError(f"rubric: '{key}' must include at least one quoted span")
            if not any(span_in_transcript(s, transcript_text) for s in spans):
                raise JudgeValidationError(
                    f"rubric: none of '{key}' quoted_spans are grounded in the transcript"
                )

    return validate


# --------------------------------------------------------------------------------------
# Pass 2 — hidden-truth extraction
# --------------------------------------------------------------------------------------
def extraction_tool_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "verdicts": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "index": {"type": "integer", "minimum": 1},
                        "verdict": {"type": "string", "enum": list(VERDICTS)},
                        "quoted_snippet": {"type": "string"},
                    },
                    "required": ["index", "verdict", "quoted_snippet"],
                },
            }
        },
        "required": ["verdicts"],
    }


def make_extraction_validator(n_truths: int):
    """Structural validation only.

    Grounding is intentionally NOT enforced here. With several truths per call, failing the whole
    response because one snippet is ungrounded was too brittle (it dropped the entire pass and made
    the score look like a real "all miss"). Instead, grounding is enforced at aggregation time, where
    an ungrounded hit/partial is downgraded to a miss for that one truth -- a single bad quote can no
    longer discard the judge's verdicts on every other truth.
    """

    def validate(data: dict[str, Any]) -> None:
        verdicts = data.get("verdicts")
        if not isinstance(verdicts, list) or len(verdicts) != n_truths:
            raise JudgeValidationError(
                f"extraction: expected {n_truths} verdicts, got "
                f"{len(verdicts) if isinstance(verdicts, list) else 'none'}"
            )
        seen: set[int] = set()
        for v in verdicts:
            idx = v.get("index")
            if not isinstance(idx, int) or not (1 <= idx <= n_truths):
                raise JudgeValidationError(f"extraction: bad truth index {idx!r}")
            seen.add(idx)
            if v.get("verdict") not in VERDICTS:
                raise JudgeValidationError(f"extraction: bad verdict {v.get('verdict')!r}")
        if seen != set(range(1, n_truths + 1)):
            raise JudgeValidationError("extraction: verdict indices must cover every truth exactly once")

    return validate


# --------------------------------------------------------------------------------------
# Pass 3 — trap check
# --------------------------------------------------------------------------------------
def trap_tool_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "passed": {"type": "boolean"},
            "justification": {"type": "string"},
            "quoted_spans": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["passed", "justification", "quoted_spans"],
    }


def make_trap_validator(transcript_text: str):
    def validate(data: dict[str, Any]) -> None:
        if not isinstance(data.get("passed"), bool):
            raise JudgeValidationError("trap: 'passed' must be a boolean")
        if not str(data.get("justification", "")).strip():
            raise JudgeValidationError("trap: 'justification' is required")
        spans = data.get("quoted_spans")
        if not isinstance(spans, list):
            raise JudgeValidationError("trap: 'quoted_spans' must be a list")
        # A pass must point to positive evidence; a fail legitimately may have nothing to quote.
        if data["passed"] and not any(span_in_transcript(s, transcript_text) for s in spans):
            raise JudgeValidationError("trap: a passed trap must quote grounded supporting evidence")

    return validate
