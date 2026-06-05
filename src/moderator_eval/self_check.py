"""Self-consistency checks that let a reviewer verify the methodology instead of trusting it.

- separation_check: across all personas, rubric scores must vary noticeably AND at least one trap
  must fail. If not, the personas aren't actually distinct or the framework can't detect failure.
- stability_check: re-judge one transcript many times. Ordinal-score stdev must be <= 1 and binary
  (trap) agreement >= 70%, or that rubric is too noisy to trust.

Each check prints a pass/fail summary and renders a chart (05_separation.png / 06_stability.png).
"""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any

from . import charts, config
from .config import Guide, Persona, Rubric
from .evaluator import (
    DEFAULT_JUDGE_MODEL,
    DEFAULT_JUDGE_TEMPERATURE,
    load_all_scores,
    run_pass,
)
from .runner import Transcript

SPREAD_THRESHOLD = 0.5  # min spread of per-persona mean Pass-1 score for personas to count as distinct
STABILITY_STDEV_MAX = 1.0
STABILITY_AGREEMENT_MIN = 0.7


# --------------------------------------------------------------------------------------
# Persona separation
# --------------------------------------------------------------------------------------
def separation_check(run_id: str, *, charts_dir: Path | None = None) -> dict[str, Any]:
    scores = load_all_scores(run_id)
    if not scores:
        raise FileNotFoundError(f"No scores for run '{run_id}'.")

    overall = []
    for s in scores:
        medians = [c["median"] for c in s["rubric"].values() if c["median"] is not None]
        overall.append(
            {"persona": s["persona_name"], "mean": sum(medians) / len(medians) if medians else 0.0}
        )
    means = [o["mean"] for o in overall]
    spread = (max(means) - min(means)) if means else 0.0
    trap_failures = sum(1 for s in scores if not s["trap"]["passed"])

    passed = spread >= SPREAD_THRESHOLD and trap_failures >= 1
    result = {
        "run_id": run_id,
        "spread": spread,
        "spread_threshold": SPREAD_THRESHOLD,
        "trap_failures": trap_failures,
        "overall": overall,
        "passed": passed,
    }

    out = (charts_dir or config.charts_dir())
    out.mkdir(parents=True, exist_ok=True)
    fig = charts.separation_chart(scores, SPREAD_THRESHOLD)
    (out / "05_separation.png").write_bytes(charts.fig_to_png_bytes(fig))
    return result


# --------------------------------------------------------------------------------------
# Judge stability
# --------------------------------------------------------------------------------------
async def stability_check(
    *,
    client: Any,
    rubric: Rubric,
    guide: Guide,
    persona: Persona,
    transcript: Transcript,
    repeats: int = 10,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    judge_temperature: float = DEFAULT_JUDGE_TEMPERATURE,
    charts_dir: Path | None = None,
) -> dict[str, Any]:
    rubric_runs = await run_pass(
        client=client, pass_name="rubric", transcript=transcript, persona=persona,
        rubric=rubric, guide=guide, judge_model=judge_model, n=repeats,
        judge_temperature=judge_temperature,
    )
    trap_runs = await run_pass(
        client=client, pass_name="trap", transcript=transcript, persona=persona,
        rubric=rubric, guide=guide, judge_model=judge_model, n=repeats,
        judge_temperature=judge_temperature,
    )

    rubric_dist: dict[str, Any] = {}
    worst_stdev = 0.0
    for dim in rubric.dimensions:
        scores = [r.data[dim.key]["score"] for r in rubric_runs if r.ok and r.data and dim.key in r.data]
        sd = statistics.stdev(scores) if len(scores) >= 2 else 0.0
        worst_stdev = max(worst_stdev, sd)
        rubric_dist[dim.key] = {
            "label": dim.label,
            "scores": scores,
            "stdev": sd,
            "median": statistics.median(scores) if scores else None,
        }

    votes = [bool(r.data["passed"]) for r in trap_runs if r.ok and r.data]
    n = len(votes)
    n_pass = sum(votes)
    agreement = (max(n_pass, n - n_pass) / n) if n else 0.0
    trap_dist = {
        "votes": votes,
        "n": n,
        "n_pass": n_pass,
        "agreement": agreement,
        "passed": (n_pass * 2 > n) if n else False,
    }

    passed = worst_stdev <= STABILITY_STDEV_MAX and agreement >= STABILITY_AGREEMENT_MIN
    result = {
        "persona_id": persona.id,
        "persona_name": persona.name,
        "repeats": repeats,
        "rubric": rubric_dist,
        "trap": trap_dist,
        "worst_stdev": worst_stdev,
        "passed": passed,
    }

    out = (charts_dir or config.charts_dir())
    out.mkdir(parents=True, exist_ok=True)
    fig = charts.stability_chart({"rubric": rubric_dist, "trap": trap_dist})
    (out / "06_stability.png").write_bytes(charts.fig_to_png_bytes(fig))
    return result


def load_persona_by_id(persona_id: str) -> Persona:
    for p in config.load_all_personas():
        if p.id == persona_id:
            return p
    raise KeyError(f"No persona with id '{persona_id}'")
