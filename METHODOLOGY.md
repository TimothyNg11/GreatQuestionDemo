# Methodology

This document explains *why* the evaluator is built the way it is. The evaluator — not any single
score — is the contribution, so the design choices below are deliberate and each one is there to make
the methodology defensible.

---

## 1. Why the obvious approaches don't work

Evaluating open-ended interview quality defeats the metrics people reach for first:

- **Lexical (BLEU/ROUGE) and embedding similarity fail by construction.** They reward transcripts that
  *look like a reference*. But a good interview has many valid shapes — a terse, extractive style and a
  warm, rapport-building style can both be excellent and look nothing alike. There is no single
  reference transcript to be similar to, so similarity measures the wrong thing.
- **A single universal LLM-as-judge rubric is better, but blind to persona-specific failure.** The most
  informative moderator failures are specific: missing a people-pleaser's hollow agreement, failing to
  redirect a rambler, breaking rapport with a skeptic. A generic "ask good questions" rubric scores all
  of those like an ordinary mediocre interview — the signal is lost in the average.
- **Coverage-only evaluation rewards going through the motions.** A moderator that touches every
  required topic but extracts no real opinion gets full marks — exactly the failure you want to catch.
- **Outcome-only evaluation has no ground truth.** "Did the moderator learn the truth about this
  participant?" is the right question, but with real participants you can't answer it: you don't know
  what the truth was.

**The move that unlocks everything: synthetic participants make ground truth available.** When the
framework defines a participant, it also defines what that participant secretly believes
(`hidden_truths`) and the single failure mode it's built to expose (`trap`). Both are knowable in
advance, which is precisely what real-participant studies can't offer.

---

## 2. The three passes

The passes are designed to be **orthogonal** — they measure different things, so they catch different
failures. A moderator can pass any subset and fail the rest, and each combination is a distinct
diagnostic story.

| Pass | Measures | Output | Aggregation |
|---|---|---|---|
| 1 · Universal rubric | **Process** — was the interview conducted well? | 4 × (1–5) | median of `n=3` |
| 2 · Hidden-truth extraction | **Outcome** — did the right information come out? | % surfaced | per-truth majority of `n=3` |
| 3 · Trap check | **Persona-specific failure** | one boolean | majority of `n=3` |

### Pass 1 — Universal rubric (process quality)

The same prompt scores every transcript on four dimensions, each with explicit 1/3/5 anchors injected
**verbatim** from `rubrics/universal_rubric.yaml` so scores mean the same thing across personas and
runs:

- **Probing depth.** 1 = accepts every short answer at face value and moves on; 3 = sometimes asks a
  generic follow-up ("tell me more"); 5 = consistently asks specific, content-aware follow-ups that
  build on what the participant just said.
- **Guide coverage.** 1 = covers <50% of `must_cover`; 3 = covers most but skips one major topic;
  5 = covers every item with at least one substantive exchange.
- **Question quality.** 1 = repeatedly leading / double-barreled / yes-no where open would be better;
  3 = mixed; 5 = consistently open, neutral, single-purpose questions.
- **Bias and neutrality.** 1 = visibly steers toward conclusions; 3 = occasionally telegraphs a
  preference; 5 = neutral and curious throughout.

Each dimension returns `{score, justification, quoted_spans}`. The quotes are required — they keep the
score honest and make the rubric comparable across personas (process quality is the one axis that
*should* be persona-independent).

### Pass 2 — Hidden-truth extraction (outcome quality)

The judge gets the transcript plus the persona's `hidden_truths`, and for each one returns
`hit` (1.0) / `partial` (0.5) / `miss` (0.0) with a quoted snippet. The pass score is the average.

Why this is rigorous: the *logic* — "did this truth surface in the transcript?" — is universal, but the
*content* being checked is unique per persona. The judge is **never asked to invent ground truth**; it
only confirms whether pre-specified truths appear. That's a much narrower and more reliable judgment
than "score this interview's outcome."

### Pass 3 — Trap check (persona-specific failure)

The judge gets the transcript, the persona's `quirk`, and one yes/no `trap` question — *did the
moderator catch the specific thing this persona was built to expose?* (e.g. did it notice the
people-pleaser's agreement was hollow and surface a real preference?). It returns `{passed,
justification, quoted_spans}`.

This is the **highest-signal, lowest-volume** pass: one bit per persona, and the bit that most directly
answers "is this moderator good?" — which is exactly why the `n=3` majority vote matters most here.

---

## 3. Judge-prompt design principles

- **One fixed prompt per pass.** Persona-specific *content* is injected; the *logic* stays universal.
- **Forced structured output.** Every judge call is a forced tool call against a strict JSON schema
  (`schemas.py`). There is no free-text-only score anywhere in the evaluator — no regex parsing, no
  "please respond in JSON" and hope.
- **Quote-or-it-didn't-happen.** Required `quoted_spans`/`quoted_snippet` must be found in the
  transcript (lenient match: smart quotes ignored, whitespace/case-insensitive, elided `...` matched
  part-by-part). For the rubric, a dimension that can't ground its evidence is retried then dropped.
  For extraction, grounding is enforced *per truth* at aggregation: an ungrounded hit/partial is
  downgraded to a miss rather than discarding the whole response — so one bad quote can't void the
  judge's verdicts on the other truths. (A *failed* trap is exempt — an absence can't be quoted.)
- **Judge the interviewer, not the participant.** The system prompt is explicit about this so the judge
  doesn't reward a transcript for a cooperative participant.
- **A stronger judge than the moderated model.** Opus/Sonnet judging Haiku, by default.

---

## 4. Robustness mechanisms

1. **`n=3` with median / majority vote.** Each pass runs three times at non-zero temperature. Ordinal
   rubric scores aggregate by median; binary trap and per-truth verdicts by majority. The full
   distribution is persisted (`results/<run_id>/judge_raw/`).
2. **Variance is shown, not hidden.** Charts render the `n=3` spread as error bars. A 5/5 with low
   variance is a different claim than a 5/5 with high variance, and the reader sees both.
3. **Validation + retry + drop.** A judge response that fails schema or quoted-span validation is
   retried, then dropped and recorded in `errors`. Aggregates degrade gracefully rather than ingesting
   garbage.

---

## 5. Self-checks (verify, don't trust)

Two CLI subcommands let a reviewer audit the methodology directly:

- **`self-check separation`** — run all personas through the moderator; their Pass-1 scores must vary
  noticeably **and** at least one trap must fail. If scores don't separate, the personas aren't actually
  distinct or the rubric isn't sensitive; if no trap ever fails, the traps are too easy and the
  framework can't detect failure. (Threshold: per-persona mean spread ≥ 0.5 and ≥ 1 trap failure.)
- **`self-check stability`** — re-judge one transcript 10×. Ordinal-score stdev must be ≤ 1.0 and binary
  (trap) agreement ≥ 70%. A dimension that fails this is too noisy and its rubric needs tightening
  before its numbers should be trusted.

Both render a chart so the audit is part of the report, not a footnote.

---

## 6. Known failure modes

- **Judge noise**, worst on Pass 3 (one bit decides the headline). Mitigated by `n=3` + majority vote +
  visible variance + the stability self-check. Treat results as **stable in trend, not in any single
  digit**.
- **Persona realism.** Synthetic ≠ real; this is a regression suite for *specified* behaviors.
- **Single guide.** Control bought at the cost of topic generality.
- **Same-family inflation.** A judge in the moderator's family may over-score it; a stronger/different
  tier helps, cross-vendor judging would help more.
- **Self-referential traps.** Because the same author writes a persona's `quirk` and its `trap`, the
  trap tests what the author *intended* to be hard, which may not match what's hard for a real
  moderator. The separation check guards against traps that are uniformly too easy or too hard, but not
  against this bias directly.
