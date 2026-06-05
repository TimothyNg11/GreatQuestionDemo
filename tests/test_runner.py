"""Runner behavior with the mock client (no API)."""

from __future__ import annotations

import asyncio

from moderator_eval import config
from moderator_eval.llm import MockLLMClient
from moderator_eval.runner import run_interview


def _run(persona_id="terse_pm", max_turns=None):
    persona = next(p for p in config.load_all_personas() if p.id == persona_id)
    guide = config.load_guide()
    moderator = config.load_moderator()
    if max_turns is not None:
        moderator.max_turns = max_turns
    client = MockLLMClient()
    return asyncio.run(
        run_interview(moderator=moderator, persona=persona, guide=guide, client=client, run_id="t")
    )


def test_interview_alternates_and_terminates_naturally():
    t = _run()
    assert t.ended_reason == "natural"
    assert t.summary  # closing summary captured
    roles = [turn["role"] for turn in t.turns]
    assert roles[0] == "moderator"
    # strictly alternating moderator / participant
    for i in range(len(roles) - 1):
        assert roles[i] != roles[i + 1]
    assert t.n_participant_turns >= 1
    assert t.persona_id == "terse_pm"


def test_max_turns_cap_enforced():
    t = _run(max_turns=3)
    assert t.ended_reason == "max_turns"
    # 3 moderator turns, each followed by a participant turn
    assert sum(1 for r in t.turns if r["role"] == "moderator") == 3
    assert t.n_participant_turns == 3


def test_as_text_renders_labeled_transcript():
    t = _run()
    text = t.as_text()
    assert "Moderator:" in text and "Participant:" in text


def test_transcript_roundtrips_through_dict():
    from moderator_eval.runner import Transcript

    t = _run()
    t2 = Transcript.from_dict(t.to_dict())
    assert t2.as_text() == t.as_text()
    assert t2.persona_id == t.persona_id
