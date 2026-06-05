"""Command-line interface.

    moderator-eval run [--mock] [--personas id ...] [--judge-runs N] ...
    moderator-eval self-check {separation|stability} [--run-id ID] [--mock]
    moderator-eval report [--run-id ID]

Also runnable as `python -m moderator_eval ...`.
"""

from __future__ import annotations

import argparse
import asyncio
import time

from . import config, report, self_check
from .evaluator import (
    DEFAULT_JUDGE_MODEL,
    DEFAULT_JUDGE_RUNS,
    evaluate_persona,
    latest_run_id,
    load_transcript,
    save_run_meta,
    save_transcript,
)
from .llm import make_client
from .runner import DEFAULT_PERSONA_MODEL, run_interview


def _new_run_id() -> str:
    return time.strftime("run-%Y%m%d-%H%M%S")


def _resolve_run_id(explicit: str | None) -> str:
    run_id = explicit or latest_run_id()
    if not run_id:
        raise SystemExit("No run found. Run `moderator-eval run` first (or pass --run-id).")
    return run_id


# --------------------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------------------
async def _run(args: argparse.Namespace) -> None:
    guide = config.load_guide(args.guide)
    moderator = config.load_moderator(args.moderator)
    rubric = config.load_rubric()
    personas = config.load_all_personas()
    if args.personas:
        wanted = set(args.personas)
        personas = [p for p in personas if p.id in wanted]
        missing = wanted - {p.id for p in personas}
        if missing:
            raise SystemExit(f"Unknown persona id(s): {', '.join(sorted(missing))}")
    if not personas:
        raise SystemExit("No personas selected.")

    if args.moderator_model:
        moderator.model = args.moderator_model
    if args.max_turns:
        moderator.max_turns = args.max_turns
    persona_model = args.persona_model or DEFAULT_PERSONA_MODEL
    judge_model = args.judge_model or DEFAULT_JUDGE_MODEL

    client = make_client(mock=args.mock, max_concurrency=args.concurrency)
    run_id = args.run_id or _new_run_id()
    start = time.time()
    print(f"Run {run_id}: {len(personas)} persona(s), n={args.judge_runs} judge runs/pass, "
          f"{'MOCK' if args.mock else judge_model + ' judge'}")

    async def do_persona(persona):
        transcript = await run_interview(
            moderator=moderator, persona=persona, guide=guide, client=client,
            run_id=run_id, persona_model=persona_model,
        )
        save_transcript(run_id, transcript)
        scores = await evaluate_persona(
            transcript=transcript, persona=persona, rubric=rubric, guide=guide,
            client=client, run_id=run_id, judge_model=judge_model, judge_runs=args.judge_runs,
        )
        return persona, transcript, scores

    results = await asyncio.gather(*[do_persona(p) for p in personas])
    elapsed = time.time() - start

    save_run_meta(run_id, {
        "run_id": run_id,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "moderator_name": moderator.name,
        "moderator_model": moderator.model,
        "persona_model": persona_model,
        "judge_model": judge_model if not args.mock else "mock",
        "judge_runs": args.judge_runs,
        "mock": bool(args.mock),
        "guide_topic": guide.topic,
        "personas": [p.id for p in personas],
        "elapsed_seconds": round(elapsed, 1),
    })

    print(f"\nCompleted in {elapsed:.1f}s. Per-persona summary:")
    for persona, transcript, scores in results:
        meds = " ".join(
            f"{k.split('_')[0]}={v['median']:g}" if v["median"] is not None else f"{k}=–"
            for k, v in scores["rubric"].items()
        )
        ext = scores["extraction"]["percent"] * 100
        trap = scores["trap"]
        dropped = len(scores["errors"])
        print(f"  {persona.id:22s} {meds}  | extract={ext:4.0f}%  "
              f"| trap={'PASS' if trap['passed'] else 'FAIL'} ({trap['tally']})  "
              f"| {transcript.n_participant_turns} turns"
              + (f"  | {dropped} judge call(s) dropped" if dropped else ""))

    if not args.no_report:
        path = report.build_report(run_id)
        print(f"\nReport: {path}")
        print(f"Charts: {config.charts_dir()}")


# --------------------------------------------------------------------------------------
# self-check
# --------------------------------------------------------------------------------------
async def _self_check(args: argparse.Namespace) -> None:
    rubric = config.load_rubric()
    guide = config.load_guide(args.guide)

    if args.check == "separation":
        run_id = _resolve_run_id(args.run_id)
        res = self_check.separation_check(run_id)
        print(f"Persona separation (run {run_id}):")
        for o in res["overall"]:
            print(f"  {o['persona']:28s} mean Pass-1 score = {o['mean']:.2f}")
        print(f"  score spread = {res['spread']:.2f} (need >= {res['spread_threshold']})")
        print(f"  trap failures = {res['trap_failures']} (need >= 1)")
        print(f"  => {'PASS' if res['passed'] else 'FAIL'}")
        print(f"  chart: {config.charts_dir() / '05_separation.png'}")
        return

    # stability
    run_id = _resolve_run_id(args.run_id)
    transcripts_persona = args.persona
    transcript = (
        load_transcript(run_id, transcripts_persona)
        if transcripts_persona
        else _first_transcript(run_id)
    )
    persona = self_check.load_persona_by_id(transcript.persona_id)
    judge_model = args.judge_model or DEFAULT_JUDGE_MODEL
    client = make_client(mock=args.mock, max_concurrency=args.concurrency)
    print(f"Judge stability: re-judging '{persona.id}' transcript x{args.repeats} "
          f"({'MOCK' if args.mock else judge_model})...")
    res = await self_check.stability_check(
        client=client, rubric=rubric, guide=guide, persona=persona, transcript=transcript,
        repeats=args.repeats, judge_model=judge_model,
    )
    for d in res["rubric"].values():
        print(f"  {d['label']:22s} scores={d['scores']}  stdev={d['stdev']:.2f}")
    print(f"  max stdev = {res['worst_stdev']:.2f} (need <= {self_check.STABILITY_STDEV_MAX})")
    t = res["trap"]
    print(f"  trap votes={t['votes']}  agreement={t['agreement']*100:.0f}% "
          f"(need >= {int(self_check.STABILITY_AGREEMENT_MIN*100)}%)")
    print(f"  => {'PASS' if res['passed'] else 'FAIL'}")
    print(f"  chart: {config.charts_dir() / '06_stability.png'}")


def _first_transcript(run_id: str):
    from .evaluator import load_all_transcripts

    ts = load_all_transcripts(run_id)
    if not ts:
        raise SystemExit(f"No transcripts for run '{run_id}'.")
    return ts[0]


# --------------------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------------------
def _report(args: argparse.Namespace) -> None:
    run_id = _resolve_run_id(args.run_id)
    path = report.build_report(run_id)
    print(f"Report written: {path}")
    print(f"Charts: {config.charts_dir()}")


# --------------------------------------------------------------------------------------
# arg parsing
# --------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="moderator-eval", description="AI moderator evaluation framework.")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="Run the benchmark across personas and build the chart report.")
    r.add_argument("--personas", nargs="*", help="Persona ids to include (default: all).")
    r.add_argument("--run-id", help="Override the run id (default: timestamp).")
    r.add_argument("--mock", action="store_true", help="Use the offline deterministic mock client.")
    r.add_argument("--judge-runs", type=int, default=DEFAULT_JUDGE_RUNS, help="n per judge pass.")
    r.add_argument("--max-turns", type=int, help="Override moderator max turns.")
    r.add_argument("--moderator", help="Path to a moderator YAML (default: moderators/reference.yaml).")
    r.add_argument("--guide", help="Path to a guide YAML (default: guides/pricing_and_renewal.yaml).")
    r.add_argument("--moderator-model", help="Override the moderator model.")
    r.add_argument("--persona-model", help="Override the persona model.")
    r.add_argument("--judge-model", help="Override the judge model.")
    r.add_argument("--concurrency", type=int, default=5, help="Max concurrent API calls.")
    r.add_argument("--no-report", action="store_true", help="Skip chart/report generation.")

    sc = sub.add_parser("self-check", help="Run a methodology self-check.")
    sc.add_argument("check", choices=["separation", "stability"])
    sc.add_argument("--run-id", help="Run to check (default: latest).")
    sc.add_argument("--persona", help="Persona id for stability (default: first transcript).")
    sc.add_argument("--repeats", type=int, default=10, help="Repeats for the stability check.")
    sc.add_argument("--mock", action="store_true", help="Use the offline mock judge.")
    sc.add_argument("--guide", help="Path to a guide YAML.")
    sc.add_argument("--judge-model", help="Override the judge model.")
    sc.add_argument("--concurrency", type=int, default=5)

    rp = sub.add_parser("report", help="(Re)build charts + report.html from an existing run.")
    rp.add_argument("--run-id", help="Run to report on (default: latest).")

    return p


def main(argv: list[str] | None = None) -> None:
    config.load_dotenv()  # pick up ANTHROPIC_API_KEY from a gitignored .env if present
    args = build_parser().parse_args(argv)
    if args.command == "run":
        asyncio.run(_run(args))
    elif args.command == "self-check":
        asyncio.run(_self_check(args))
    elif args.command == "report":
        _report(args)


if __name__ == "__main__":
    main()
