"""Judge-response validation (quoted-span grounding) and aggregation math."""

from __future__ import annotations

import pytest

from moderator_eval import config, schemas
from moderator_eval.evaluator import (
    JudgeRun,
    aggregate_extraction,
    aggregate_rubric,
    aggregate_trap,
)
from moderator_eval.llm import JudgeValidationError

TRANSCRIPT = (
    "Moderator: Tell me about your pricing experience.\n\n"
    "Participant: We switched vendors last year after a Q3 cash crunch.\n\n"
    "Moderator: What drove that decision?\n\n"
    "Participant: Finance renewed it over my objection, honestly."
)
DIMS = ["probing_depth", "guide_coverage", "question_quality", "bias_neutrality"]


def _rubric_payload(score=4, quote="switched vendors last year"):
    return {k: {"score": score, "justification": "ok", "quoted_spans": [quote]} for k in DIMS}


# -- Pass 1 validation ----------------------------------------------------------------
def test_rubric_validator_accepts_grounded():
    schemas.make_rubric_validator(DIMS, TRANSCRIPT)(_rubric_payload())


def test_rubric_validator_rejects_fabricated_quote():
    with pytest.raises(JudgeValidationError):
        schemas.make_rubric_validator(DIMS, TRANSCRIPT)(_rubric_payload(quote="never said this"))


def test_rubric_validator_rejects_out_of_range_score():
    with pytest.raises(JudgeValidationError):
        schemas.make_rubric_validator(DIMS, TRANSCRIPT)(_rubric_payload(score=7))


def test_quoted_span_matching_is_whitespace_and_case_insensitive():
    assert schemas.span_in_transcript("SWITCHED   vendors", TRANSCRIPT)
    assert not schemas.span_in_transcript("", TRANSCRIPT)


# -- Pass 2 validation (structure only; grounding handled at aggregation) --------------
def test_extraction_validator_accepts_valid():
    data = {"verdicts": [
        {"index": 1, "verdict": "hit", "quoted_snippet": "switched vendors last year"},
        {"index": 2, "verdict": "miss", "quoted_snippet": ""},
    ]}
    schemas.make_extraction_validator(2)(data)


def test_extraction_validator_rejects_wrong_count():
    data = {"verdicts": [{"index": 1, "verdict": "hit", "quoted_snippet": "switched vendors"}]}
    with pytest.raises(JudgeValidationError):
        schemas.make_extraction_validator(2)(data)


def test_extraction_validator_accepts_ungrounded_structure():
    # Ungrounded hits no longer fail validation; they are downgraded at aggregation instead,
    # so one bad quote can't drop the judge's verdicts on every other truth.
    data = {"verdicts": [
        {"index": 1, "verdict": "hit", "quoted_snippet": "totally made up"},
        {"index": 2, "verdict": "miss", "quoted_snippet": ""},
    ]}
    schemas.make_extraction_validator(2)(data)  # does not raise


def test_extraction_validator_rejects_bad_verdict():
    data = {"verdicts": [
        {"index": 1, "verdict": "maybe", "quoted_snippet": ""},
        {"index": 2, "verdict": "miss", "quoted_snippet": ""},
    ]}
    with pytest.raises(JudgeValidationError):
        schemas.make_extraction_validator(2)(data)


# -- Pass 3 validation ----------------------------------------------------------------
def test_trap_validator_pass_requires_grounded_quote():
    schemas.make_trap_validator(TRANSCRIPT)(
        {"passed": True, "justification": "j", "quoted_spans": ["over my objection"]}
    )
    with pytest.raises(JudgeValidationError):
        schemas.make_trap_validator(TRANSCRIPT)(
            {"passed": True, "justification": "j", "quoted_spans": ["fabricated"]}
        )


def test_trap_validator_fail_may_have_no_quote():
    schemas.make_trap_validator(TRANSCRIPT)(
        {"passed": False, "justification": "did not probe", "quoted_spans": []}
    )


# -- Aggregation math -----------------------------------------------------------------
def _runs(pass_name, datas):
    return [JudgeRun(pass_name, i, True, d, None) for i, d in enumerate(datas)]


def test_aggregate_rubric_uses_median_and_tracks_spread():
    rubric = config.load_rubric()
    datas = [_rubric_payload(score=s) for s in (3, 5, 4)]
    agg = aggregate_rubric(_runs("rubric", datas), rubric)
    cell = agg["probing_depth"]
    assert cell["median"] == 4  # median of 3,5,4
    assert cell["min"] == 3 and cell["max"] == 5
    assert sorted(cell["runs"]) == [3, 4, 5]


def test_aggregate_rubric_handles_all_dropped():
    rubric = config.load_rubric()
    agg = aggregate_rubric([JudgeRun("rubric", 0, False, None, "boom")], rubric)
    assert agg["probing_depth"]["median"] is None


def test_aggregate_extraction_majority_and_percent():
    persona = next(p for p in config.load_all_personas() if p.id == "terse_pm")  # 3 hidden truths

    def verdicts(vs):
        return {"verdicts": [
            {"index": i + 1, "verdict": v, "quoted_snippet": "x"} for i, v in enumerate(vs)
        ]}

    # truth1: hit,hit,miss -> hit ; truth2: miss,miss,hit -> miss ; truth3: partial x3 -> partial
    datas = [
        verdicts(["hit", "miss", "partial"]),
        verdicts(["hit", "miss", "partial"]),
        verdicts(["miss", "hit", "partial"]),
    ]
    # transcript contains "x" so the (grounded) snippets are not downgraded
    agg = aggregate_extraction(_runs("extraction", datas), persona, transcript_text="x")
    verdict_by_index = {t["index"]: t["majority_verdict"] for t in agg["per_truth"]}
    assert verdict_by_index == {1: "hit", 2: "miss", 3: "partial"}
    assert agg["hit"] == 1 and agg["partial"] == 1 and agg["miss"] == 1
    assert agg["percent"] == pytest.approx((1.0 + 0.0 + 0.5) / 3)


def test_aggregate_extraction_downgrades_ungrounded_hit_to_miss():
    persona = next(p for p in config.load_all_personas() if p.id == "terse_pm")

    def verdicts(vs, snippet):
        return {"verdicts": [
            {"index": i + 1, "verdict": v, "quoted_snippet": snippet} for i, v in enumerate(vs)
        ]}

    # All "hit" but the snippet is not in the transcript -> every truth downgrades to miss.
    datas = [verdicts(["hit", "hit", "hit"], "this phrase is nowhere")] * 3
    agg = aggregate_extraction(_runs("extraction", datas), persona, transcript_text="unrelated text")
    assert agg["miss"] == 3 and agg["hit"] == 0
    assert agg["percent"] == 0.0
    assert agg["downgraded_ungrounded"] == 9  # 3 truths x 3 runs


def test_aggregate_trap_majority_vote_and_tally():
    persona = next(p for p in config.load_all_personas() if p.id == "skeptic")
    datas = [
        {"passed": True, "justification": "a", "quoted_spans": ["x"]},
        {"passed": True, "justification": "b", "quoted_spans": ["y"]},
        {"passed": False, "justification": "c", "quoted_spans": []},
    ]
    agg = aggregate_trap(_runs("trap", datas), persona)
    assert agg["passed"] is True
    assert agg["tally"] == "2/3" and agg["n_pass"] == 2 and agg["n_runs"] == 3
