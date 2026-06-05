"""Self-check logic (separation) on hand-built scores, no API."""

from __future__ import annotations

from moderator_eval import config, self_check
from moderator_eval.evaluator import save_scores


def test_separation_check_passes_on_distinct_scores(tmp_path, monkeypatch, sample_scores):
    monkeypatch.setattr(config, "results_dir", lambda: tmp_path / "results")
    monkeypatch.setattr(config, "charts_dir", lambda: tmp_path / "charts")

    run_id = "sep"
    for s in sample_scores:
        save_scores(run_id, s["persona_id"], s)

    res = self_check.separation_check(run_id)
    assert res["passed"] is True
    assert res["trap_failures"] == 1  # people_pleaser fails in the fixture
    assert res["spread"] >= self_check.SPREAD_THRESHOLD
    assert (tmp_path / "charts" / "05_separation.png").exists()


def test_separation_check_fails_when_no_trap_fails(tmp_path, monkeypatch, sample_scores):
    monkeypatch.setattr(config, "results_dir", lambda: tmp_path / "results")
    monkeypatch.setattr(config, "charts_dir", lambda: tmp_path / "charts")

    # Force every trap to pass -> framework can't detect failure -> separation should FAIL.
    for s in sample_scores:
        s["trap"]["passed"] = True
    run_id = "sep2"
    for s in sample_scores:
        save_scores(run_id, s["persona_id"], s)

    res = self_check.separation_check(run_id)
    assert res["trap_failures"] == 0
    assert res["passed"] is False
