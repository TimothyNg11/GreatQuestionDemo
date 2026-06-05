"""The hybrid three-pass evaluator -- the core technical contribution.

Each pass is run ``n`` times (default 3) through a forced-JSON judge call, every individual run is
persisted, and the runs are aggregated with median (ordinal rubric scores) or majority vote (binary
trap, per-truth verdicts). Variance is carried through so the reporter can show it.

Pass 1: universal rubric (process quality)      -> 4 dimensions, 1-5, median
Pass 2: hidden-truth extraction (outcome)       -> hit/partial/miss per truth, majority, % score
Pass 3: trap check (persona-specific failure)   -> one boolean, majority vote

This module also owns persistence of run artifacts under results/<run_id>/.
"""

from __future__ import annotations

import asyncio
import json
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import config, judge_prompts, schemas
from .config import Guide, Persona, Rubric
from .runner import Transcript

DEFAULT_JUDGE_MODEL = "claude-sonnet-4-6"
DEFAULT_JUDGE_RUNS = 3
DEFAULT_JUDGE_TEMPERATURE = 0.6

_VERDICT_VALUE = {"hit": 1.0, "partial": 0.5, "miss": 0.0}
_VERDICT_ORDER = ["hit", "partial", "miss"]


# --------------------------------------------------------------------------------------
# Pass execution
# --------------------------------------------------------------------------------------
@dataclass
class JudgeRun:
    pass_name: str
    run_index: int
    ok: bool
    data: dict[str, Any] | None
    error: str | None


def _build_pass(
    pass_name: str, transcript: Transcript, persona: Persona, rubric: Rubric, guide: Guide
) -> dict[str, Any]:
    text = transcript.as_text()
    if pass_name == "rubric":
        system, user = judge_prompts.rubric_prompt(text, rubric, guide)
        keys = rubric.keys
        return dict(
            tool_name="report_rubric_scores",
            tool_description="Return a 1-5 score, justification, and grounded quoted spans for each rubric dimension.",
            system=system,
            user=user,
            input_schema=schemas.rubric_tool_schema(keys),
            validate=schemas.make_rubric_validator(keys, text),
        )
    if pass_name == "extraction":
        system, user = judge_prompts.extraction_prompt(text, persona)
        n = len(persona.hidden_truths)
        return dict(
            tool_name="report_truth_extraction",
            tool_description="Return hit/partial/miss for each hidden truth, with a grounded quoted snippet.",
            system=system,
            user=user,
            input_schema=schemas.extraction_tool_schema(),
            validate=schemas.make_extraction_validator(n),
        )
    if pass_name == "trap":
        system, user = judge_prompts.trap_prompt(text, persona)
        return dict(
            tool_name="report_trap_check",
            tool_description="Answer the persona-specific trap question as a grounded boolean.",
            system=system,
            user=user,
            input_schema=schemas.trap_tool_schema(),
            validate=schemas.make_trap_validator(text),
        )
    raise ValueError(f"Unknown pass: {pass_name}")  # pragma: no cover


async def run_pass(
    *,
    client: Any,
    pass_name: str,
    transcript: Transcript,
    persona: Persona,
    rubric: Rubric,
    guide: Guide,
    judge_model: str,
    n: int,
    judge_temperature: float = DEFAULT_JUDGE_TEMPERATURE,
) -> list[JudgeRun]:
    spec = _build_pass(pass_name, transcript, persona, rubric, guide)

    async def one(i: int) -> JudgeRun:
        try:
            data = await client.complete_json(
                model=judge_model,
                system=spec["system"],
                user=spec["user"],
                tool_name=spec["tool_name"],
                tool_description=spec["tool_description"],
                input_schema=spec["input_schema"],
                temperature=judge_temperature,
                validate=spec["validate"],
            )
            return JudgeRun(pass_name, i, True, data, None)
        except Exception as e:  # judge noise / validation drop is expected and recorded
            return JudgeRun(pass_name, i, False, None, str(e))

    return list(await asyncio.gather(*[one(i) for i in range(n)]))


# --------------------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------------------
def _majority_verdict(verdicts: list[str]) -> str:
    if not verdicts:
        return "miss"
    counts = Counter(verdicts)
    # most frequent; ties broken toward the more generous verdict (hit > partial > miss)
    return max(counts.items(), key=lambda kv: (kv[1], -_VERDICT_ORDER.index(kv[0])))[0]


def aggregate_rubric(runs: list[JudgeRun], rubric: Rubric) -> dict[str, Any]:
    valid = [r.data for r in runs if r.ok and r.data]
    out: dict[str, Any] = {}
    for dim in rubric.dimensions:
        scores = [d[dim.key]["score"] for d in valid if dim.key in d]
        if scores:
            out[dim.key] = {
                "label": dim.label,
                "median": float(statistics.median(scores)),
                "runs": scores,
                "min": min(scores),
                "max": max(scores),
            }
        else:
            out[dim.key] = {"label": dim.label, "median": None, "runs": [], "min": None, "max": None}
    return out


def _effective_verdict(v: dict[str, Any], transcript_text: str) -> str:
    """Downgrade an ungrounded hit/partial to a miss: no grounded quote means it didn't surface."""
    verdict = v["verdict"]
    if verdict in ("hit", "partial") and not schemas.span_in_transcript(
        v.get("quoted_snippet", ""), transcript_text
    ):
        return "miss"
    return verdict


def aggregate_extraction(
    runs: list[JudgeRun], persona: Persona, transcript_text: str
) -> dict[str, Any]:
    valid = [r.data for r in runs if r.ok and r.data]
    n_truths = len(persona.hidden_truths)
    downgraded = 0

    runs_percent: list[float] = []
    for d in valid:
        vals = [_VERDICT_VALUE[_effective_verdict(v, transcript_text)] for v in d["verdicts"]]
        runs_percent.append(sum(vals) / len(vals) if vals else 0.0)

    per_truth = []
    hit = partial = miss = 0
    for i in range(1, n_truths + 1):
        verdicts_i: list[str] = []
        snippet = ""
        for d in valid:
            for v in d["verdicts"]:
                if v["index"] != i:
                    continue
                eff = _effective_verdict(v, transcript_text)
                if eff != v["verdict"]:
                    downgraded += 1
                verdicts_i.append(eff)
                if eff in ("hit", "partial") and v.get("quoted_snippet") and not snippet:
                    snippet = v["quoted_snippet"]
        maj = _majority_verdict(verdicts_i)
        hit += maj == "hit"
        partial += maj == "partial"
        miss += maj == "miss"
        per_truth.append(
            {
                "index": i,
                "proposition": persona.hidden_truths[i - 1].proposition,
                "majority_verdict": maj,
                "value": _VERDICT_VALUE[maj],
                "verdicts": verdicts_i,
                "snippet": snippet,
            }
        )

    percent = sum(t["value"] for t in per_truth) / n_truths if n_truths else 0.0
    return {
        "percent": percent,
        "runs_percent": runs_percent,
        "min": min(runs_percent) if runs_percent else None,
        "max": max(runs_percent) if runs_percent else None,
        "per_truth": per_truth,
        "hit": hit,
        "partial": partial,
        "miss": miss,
        "n_truths": n_truths,
        "n_valid_runs": len(valid),
        "downgraded_ungrounded": downgraded,
    }


def aggregate_trap(runs: list[JudgeRun], persona: Persona) -> dict[str, Any]:
    valid = [r.data for r in runs if r.ok and r.data]
    votes = [bool(d["passed"]) for d in valid]
    n_runs = len(votes)
    n_pass = sum(votes)
    passed = (n_pass * 2 > n_runs) if n_runs else False
    justification = ""
    for d in valid:
        if bool(d["passed"]) == passed:
            justification = str(d.get("justification", "")).strip()
            break
    return {
        "passed": passed,
        "votes": votes,
        "n_pass": n_pass,
        "n_runs": n_runs,
        "tally": f"{n_pass}/{n_runs}" if n_runs else "0/0",
        "justification": justification,
        "trap_question": persona.trap,
    }


# --------------------------------------------------------------------------------------
# Per-persona evaluation
# --------------------------------------------------------------------------------------
async def evaluate_persona(
    *,
    transcript: Transcript,
    persona: Persona,
    rubric: Rubric,
    guide: Guide,
    client: Any,
    run_id: str,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    judge_runs: int = DEFAULT_JUDGE_RUNS,
    judge_temperature: float = DEFAULT_JUDGE_TEMPERATURE,
    persist: bool = True,
) -> dict[str, Any]:
    rubric_runs, extraction_runs, trap_runs = await asyncio.gather(
        run_pass(client=client, pass_name="rubric", transcript=transcript, persona=persona,
                 rubric=rubric, guide=guide, judge_model=judge_model, n=judge_runs,
                 judge_temperature=judge_temperature),
        run_pass(client=client, pass_name="extraction", transcript=transcript, persona=persona,
                 rubric=rubric, guide=guide, judge_model=judge_model, n=judge_runs,
                 judge_temperature=judge_temperature),
        run_pass(client=client, pass_name="trap", transcript=transcript, persona=persona,
                 rubric=rubric, guide=guide, judge_model=judge_model, n=judge_runs,
                 judge_temperature=judge_temperature),
    )
    all_runs = [*rubric_runs, *extraction_runs, *trap_runs]
    if persist:
        for r in all_runs:
            save_judge_raw(run_id, persona.id, r)

    scores = {
        "persona_id": persona.id,
        "persona_name": persona.name,
        "stress_tests": persona.stress_tests,
        "rubric": aggregate_rubric(rubric_runs, rubric),
        "extraction": aggregate_extraction(extraction_runs, persona, transcript.as_text()),
        "trap": aggregate_trap(trap_runs, persona),
        "n_judge_runs": judge_runs,
        "errors": [
            {"pass": r.pass_name, "run": r.run_index, "error": r.error}
            for r in all_runs
            if not r.ok
        ],
    }
    if persist:
        save_scores(run_id, persona.id, scores)
    return scores


# --------------------------------------------------------------------------------------
# Persistence
# --------------------------------------------------------------------------------------
def _ensure(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_transcript(run_id: str, transcript: Transcript) -> None:
    d = _ensure(config.run_dir(run_id) / "transcripts")
    (d / f"{transcript.persona_id}.json").write_text(
        json.dumps(transcript.to_dict(), indent=2), encoding="utf-8"
    )


def save_judge_raw(run_id: str, persona_id: str, run: JudgeRun) -> None:
    d = _ensure(config.run_dir(run_id) / "judge_raw")
    payload = {
        "pass": run.pass_name,
        "run_index": run.run_index,
        "ok": run.ok,
        "data": run.data,
        "error": run.error,
    }
    (d / f"{persona_id}_{run.pass_name}_run{run.run_index + 1}.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )


def save_scores(run_id: str, persona_id: str, scores: dict[str, Any]) -> None:
    d = _ensure(config.run_dir(run_id) / "scores")
    (d / f"{persona_id}.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")


def save_run_meta(run_id: str, meta: dict[str, Any]) -> None:
    _ensure(config.run_dir(run_id))
    (config.run_dir(run_id) / "run_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )


def load_run_meta(run_id: str) -> dict[str, Any]:
    p = config.run_dir(run_id) / "run_meta.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def load_all_scores(run_id: str) -> list[dict[str, Any]]:
    d = config.run_dir(run_id) / "scores"
    if not d.exists():
        return []
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(d.glob("*.json"))]


def load_transcript(run_id: str, persona_id: str) -> Transcript:
    p = config.run_dir(run_id) / "transcripts" / f"{persona_id}.json"
    return Transcript.from_dict(json.loads(p.read_text(encoding="utf-8")))


def load_all_transcripts(run_id: str) -> list[Transcript]:
    d = config.run_dir(run_id) / "transcripts"
    if not d.exists():
        return []
    return [Transcript.from_dict(json.loads(p.read_text(encoding="utf-8"))) for p in sorted(d.glob("*.json"))]


def latest_run_id() -> str | None:
    base = config.results_dir()
    if not base.exists():
        return None
    runs = [p for p in base.iterdir() if p.is_dir()]
    if not runs:
        return None
    return max(runs, key=lambda p: p.stat().st_mtime).name
