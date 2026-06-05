# AI Moderator Evaluation Framework

A small, runnable framework for answering a hard question: **when an AI conducts a user-research
interview, how good is it — really?** It runs a moderator against a library of deliberately distinct
synthetic participants and scores its behavior with a **hybrid three-pass evaluator**.

The interesting part isn't any single score — it's the *method*. Interview quality has no single
correct shape (a terse extractive style and a warm rapport-building style can both be excellent), so
lexical or embedding metrics measure the wrong thing. The trick this framework uses is that
**synthetic participants come with ground truth**: when we define a participant, we also define what
they secretly believe and the specific failure mode they're built to expose. That unlocks an
evaluation that scores *process* (was the interview conducted well?), *outcome* (did the truth
actually come out?), and *persona-specific failure* (did the moderator catch the thing this
participant was designed to test?) — three orthogonal signals, each grounded in quotes, each run
multiple times so judge noise is visible rather than hidden.

---

## What it produces

A **charts-only report** — six PNGs plus a single self-contained `report.html` (opens offline, no
server) — covering, per persona:

- **Pass 1 · universal rubric** (probing depth, guide coverage, question quality, bias) — 1–5,
  median of `n=3` judge runs, error bars = run-to-run spread.
- **Pass 2 · hidden-truth extraction** — % of pre-specified hidden truths that surfaced, with a
  hit/partial/miss breakdown.
- **Pass 3 · trap check** — one yes/no per persona: did the moderator catch its designed failure?
- An **overview scorecard heatmap**, plus two **self-check** charts that audit the methodology itself.

Every individual judge call (all `n=3`), every transcript, and the aggregated scores are persisted
under `results/<run_id>/` for inspection.

---

## Quickstart

```bash
pip install -e .                      # Python 3.11+
export ANTHROPIC_API_KEY=sk-...       # PowerShell: $env:ANTHROPIC_API_KEY = "sk-..."

python -m moderator_eval run          # full matrix: 5 personas x 3 passes x n=3, ~minutes
python -m moderator_eval self-check separation     # personas are distinct + at least one trap fails
python -m moderator_eval self-check stability      # re-judge one transcript x10; is the judge stable?
python -m moderator_eval report                    # rebuild charts/ + report.html (e.g. to include self-checks)
open report.html
```

No API key? Run the whole thing offline with a deterministic mock LLM:

```bash
python -m moderator_eval run --mock
python -m moderator_eval self-check separation
python -m moderator_eval self-check stability --mock
```

Useful flags: `--personas terse_pm skeptic` (subset), `--judge-runs 5`, `--max-turns 16`,
`--judge-model …`, `--moderator-model …`, `--concurrency N`.

**Default models** (cost-optimized; all overridable): moderator + personas =
`claude-haiku-4-5`, judge = `claude-sonnet-4-6`. The judge is deliberately a *stronger tier than the
model it judges* — see the same-family limitation below. Bump everything up (e.g. Opus judge) with
the `--*-model` flags or by editing the YAML.

---

## Plugging in your own moderator (the main extension point)

The moderator under test is a single YAML file. To benchmark yours, copy `moderators/reference.yaml`,
replace the `system_prompt` (and optionally `model` / `max_turns`), and point the runner at it:

```bash
python -m moderator_eval run --moderator moderators/my_moderator.yaml
```

That's the whole integration. The framework treats the moderator as a swappable input and everything
else — personas, guide, rubric, evaluator — stays fixed, so the scores are comparable. Also need to update traps and hidden truths, which are specific to the moderator.

```yaml
# moderators/my_moderator.yaml
name: my_moderator
model: claude-sonnet-4-6
max_turns: 16
system_prompt: >
  You are ... (your moderator's instructions).
  When finished, summarize briefly and end with the token [END_INTERVIEW].
```

The only contract: end the final turn with `[END_INTERVIEW]` so the runner knows to stop (otherwise
it stops at `max_turns`).

## Adding a persona

Drop a new file in `personas/`. It's picked up automatically. Required fields:

```yaml
id: night_owl
name: Alex (Night-Owl Founder)
stress_tests: <the moderator skill this persona is built to expose>
background: <role, context>
communication_style: <concrete and behavioral, e.g. "answers in <=15 words">
quirk: <the one weird thing about how they respond>
hidden_truths:                 # 2-4 falsifiable beliefs the moderator should surface
  - proposition: <what they secretly believe>
    extraction_example: <a snippet that would count as having surfaced it>
trap: <a single yes/no question the judge answers about whether the moderator caught the designed failure>
```

The rubric anchors live in `rubrics/universal_rubric.yaml` and can be edited without touching code.

---

## Methodology, in brief

See **[METHODOLOGY.md](METHODOLOGY.md)** for the full writeup (why naive approaches fail, the rubric
anchors verbatim, judge-prompt design, and robustness mechanisms). The short version:

- **Three orthogonal passes** catch different failures. A moderator can ace the rubric (Pass 1) while
  extracting nothing real (Pass 2) and missing the persona's trap (Pass 3) — and each combination is
  a different diagnostic story.
- **Every score is grounded.** Judge calls are forced JSON with required `quoted_spans`; a score whose
  quote isn't found in the transcript is retried, then dropped. No quote, no score.
- **Judge noise is measured, not hidden.** Each pass runs `n=3` (median / majority vote); the report
  shows the spread as error bars. Two `self-check` subcommands verify the personas are actually
  distinct and that re-judging is stable.

### Known limitations (read these)

1. **Judge noise.** LLM-as-judge is noisy, worst on Pass 3 where one bit is the headline. Mitigated by
   `n=3` + majority vote, visible variance, and the stability self-check — but trust the **trend, not
   any individual digit**.
2. **Persona realism.** Synthetic participants approximate, but are not, real people. This is a
   regression suite for specified behaviors, not a substitute for human studies.
3. **Single guide.** Holding the discussion guide constant trades coverage for control; findings may
   not generalize across topics. Adding guides is straightforward but out of scope here.
4. **Same-family judging.** A judge from the moderator's own model family can inflate scores via
   stylistic alignment. Defaulting to a stronger, different tier (Sonnet judging Haiku) partly
   mitigates this; cross-vendor judging would mitigate further.

---

## Project layout

```
personas/        5 synthetic participants (YAML)        guides/      one discussion guide
moderators/      the moderator under test (YAML)        rubrics/     Pass-1 anchors (YAML)
src/moderator_eval/
  config.py      YAML -> dataclasses + prompt rendering  runner.py    turn-by-turn interview
  llm.py         AsyncAnthropic + deterministic mock     evaluator.py 3 passes x n=3, aggregation
  schemas.py     judge JSON schemas + quoted-span checks judge_prompts.py  the judge prompts
  charts.py      matplotlib figure builders              report.py    charts/*.png + report.html
  self_check.py  separation + stability audits           cli.py       run / self-check / report
results/<run_id>/  transcripts/  judge_raw/  scores/  run_meta.json   (gitignored)
tests/           pytest, mock-only (no LLM-output assertions)
```

Run the tests with `pytest` (no API key needed).
