"""Config loading + required-field validation."""

from __future__ import annotations

import os

import pytest

from moderator_eval import config


def test_all_personas_load_with_required_fields():
    personas = config.load_all_personas()
    assert len(personas) >= 5
    for p in personas:
        assert p.id and p.name and p.background
        assert p.communication_style and p.quirk and p.trap
        assert len(p.hidden_truths) >= 2
        for t in p.hidden_truths:
            assert t.proposition and t.extraction_example
        # the system prompt should weave in the persona content
        sp = p.system_prompt()
        assert p.name in sp and "hidden truths" in sp.lower()


def test_persona_ids_unique():
    ids = [p.id for p in config.load_all_personas()]
    assert len(ids) == len(set(ids))


def test_guide_and_moderator_and_rubric_load():
    guide = config.load_guide()
    assert 4 <= len(guide.must_cover) <= 8
    assert guide.do_not_ask  # PII restraint list present

    moderator = config.load_moderator()
    assert moderator.model and moderator.system_prompt and moderator.max_turns > 0
    injected = moderator.system_prompt_for(guide)
    assert guide.must_cover[0] in injected  # guide is injected into the prompt

    rubric = config.load_rubric()
    assert rubric.keys == ["probing_depth", "guide_coverage", "question_quality", "bias_neutrality"]
    for dim in rubric.dimensions:
        assert set(dim.anchors) >= {"1", "3", "5"}


def test_missing_field_raises_clear_error(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("id: x\nname: y\n", encoding="utf-8")
    with pytest.raises(config.ConfigError) as exc:
        config.load_persona(bad)
    assert "missing required field" in str(exc.value)


def test_missing_file_raises(tmp_path):
    with pytest.raises(config.ConfigError):
        config.load_persona(tmp_path / "nope.yaml")


def test_load_dotenv_sets_unset_keys_only(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('MODERATOR_EVAL_TEST_KEY = "hello"\n# a comment\nNOT_A_PAIR\n', encoding="utf-8")

    monkeypatch.delenv("MODERATOR_EVAL_TEST_KEY", raising=False)
    config.load_dotenv(env)
    assert os.environ["MODERATOR_EVAL_TEST_KEY"] == "hello"  # quotes stripped

    # setdefault semantics: an already-set var is not overridden
    monkeypatch.setenv("MODERATOR_EVAL_TEST_KEY", "preset")
    config.load_dotenv(env)
    assert os.environ["MODERATOR_EVAL_TEST_KEY"] == "preset"


def test_load_dotenv_missing_file_is_noop(tmp_path):
    config.load_dotenv(tmp_path / "nope.env")  # should not raise
