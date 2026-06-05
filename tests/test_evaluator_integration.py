"""End-to-end integration with the mock client: runner -> evaluator -> aggregated scores.

This proves the mock judge outputs pass the real schema + quoted-span validators (no calls dropped)
and that evaluate_persona returns the structure the reporter depends on.
"""

from __future__ import annotations

import asyncio

from moderator_eval import config
from moderator_eval.evaluator import evaluate_persona
from moderator_eval.llm import MockLLMClient
from moderator_eval.runner import run_interview


def _evaluate(persona_id="terse_pm"):
    persona = next(p for p in config.load_all_personas() if p.id == persona_id)
    guide = config.load_guide()
    moderator = config.load_moderator()
    rubric = config.load_rubric()
    client = MockLLMClient()

    async def go():
        transcript = await run_interview(
            moderator=moderator, persona=persona, guide=guide, client=client, run_id="it"
        )
        return await evaluate_persona(
            transcript=transcript, persona=persona, rubric=rubric, guide=guide,
            client=client, run_id="it", judge_runs=3, persist=False,
        )

    return asyncio.run(go())


def test_mock_evaluation_produces_valid_scores_with_no_drops():
    scores = _evaluate()
    assert scores["errors"] == []  # every mock judge call passed validation

    rubric = scores["rubric"]
    assert set(rubric) == {"probing_depth", "guide_coverage", "question_quality", "bias_neutrality"}
    for cell in rubric.values():
        assert cell["median"] is not None
        assert 1 <= cell["median"] <= 5
        assert len(cell["runs"]) == 3

    ext = scores["extraction"]
    assert 0.0 <= ext["percent"] <= 1.0
    assert ext["hit"] + ext["partial"] + ext["miss"] == ext["n_truths"]

    trap = scores["trap"]
    assert isinstance(trap["passed"], bool)
    assert trap["n_runs"] == 3
