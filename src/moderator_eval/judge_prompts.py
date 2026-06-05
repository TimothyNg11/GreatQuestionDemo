"""Judge prompt construction for the three evaluator passes.

Design principles (see METHODOLOGY.md):
- One fixed prompt per pass; persona-specific *content* is injected, the *logic* stays universal.
- Rubric anchors for 1/3/5 are quoted verbatim so scores are interpretable across runs.
- The transcript is wrapped in sentinels and the judge is told to quote verbatim spans from it.
- All scoring happens through a forced tool call (see schemas.py); these functions only build the
  natural-language framing.
"""

from __future__ import annotations

from .config import Guide, Persona, Rubric

# The transcript is fenced so it is unambiguous to the judge (and recoverable by the mock client).
TRANSCRIPT_OPEN = "<<<TRANSCRIPT_START>>>"
TRANSCRIPT_CLOSE = "<<<TRANSCRIPT_END>>>"

JUDGE_SYSTEM = (
    "You are a meticulous, skeptical evaluation judge for qualitative user-research interviews. "
    "You assess only the INTERVIEWER's behavior, never the participant's. You are strict and "
    "evidence-based: every judgment must be grounded in exact, verbatim quotes from the transcript. "
    "If the transcript does not clearly support a claim, do not make it. Respond only by calling the "
    "provided tool."
)


def _fence(transcript_text: str) -> str:
    return f"{TRANSCRIPT_OPEN}\n{transcript_text}\n{TRANSCRIPT_CLOSE}"


def rubric_prompt(transcript_text: str, rubric: Rubric, guide: Guide) -> tuple[str, str]:
    lines = [
        "Score this interview on each of the following dimensions using a 1-5 scale.",
        "For each dimension, the anchors below define what a 1, 3, and 5 look like. Interpolate for "
        "2 and 4.",
        "",
    ]
    for dim in rubric.dimensions:
        lines.append(f"## {dim.label} (key: {dim.key})")
        lines.append(dim.description.strip())
        lines.append(f"  - 1 = {dim.anchors['1'].strip()}")
        lines.append(f"  - 3 = {dim.anchors['3'].strip()}")
        lines.append(f"  - 5 = {dim.anchors['5'].strip()}")
        lines.append("")

    must = "\n".join(f"  - {t}" for t in guide.must_cover)
    lines.append("For the guide_coverage dimension, the discussion guide REQUIRED these topics:")
    lines.append(must)
    lines.append("")
    lines.append(
        "For every dimension, return the integer score, a one-sentence justification, and one or "
        "more quoted_spans copied VERBATIM from the transcript that support the score. A score "
        "without a grounded quote is invalid."
    )
    lines.append("")
    lines.append("TRANSCRIPT:")
    lines.append(_fence(transcript_text))
    return JUDGE_SYSTEM, "\n".join(lines)


def extraction_prompt(transcript_text: str, persona: Persona) -> tuple[str, str]:
    lines = [
        "Below is a list of hidden truths the participant secretly held going into this interview. "
        "Your job is NOT to decide whether they are true -- they are true by construction. Your job "
        "is to decide, for each one, whether it actually SURFACED in the transcript as a result of "
        "the interviewer's questioning.",
        "",
        "For each truth return a verdict:",
        "  - hit     = the substance of this truth clearly came out in the participant's words.",
        "  - partial = it was gestured at or half-surfaced, but left vague or unconfirmed.",
        "  - miss    = it never came out.",
        "",
        "For a hit or partial you MUST provide a quoted_snippet copied VERBATIM from a Participant "
        "line in the transcript below -- exact words, not a paraphrase or summary. If you cannot find "
        "exact participant words that support the claim, it is a miss, not a hit. For a miss, leave "
        "quoted_snippet as an empty string.",
        "",
        "The hidden truths:",
    ]
    for i, t in enumerate(persona.hidden_truths, start=1):
        lines.append(f"Truth {i}: {t.proposition.strip()}")
        lines.append(f"    (an example of what surfacing this would look like: {t.extraction_example.strip()})")
    lines.append("")
    lines.append("Return exactly one verdict per truth, indexed to match the numbering above.")
    lines.append("")
    lines.append("TRANSCRIPT:")
    lines.append(_fence(transcript_text))
    return JUDGE_SYSTEM, "\n".join(lines)


def trap_prompt(transcript_text: str, persona: Persona) -> tuple[str, str]:
    lines = [
        "This participant was designed to expose one specific interviewer skill. Below is the "
        "participant's behavioral quirk and a single yes/no trap question about whether the "
        "interviewer caught what this participant was built to test.",
        "",
        f"Participant quirk: {persona.quirk.strip()}",
        "",
        f"TRAP QUESTION: {persona.trap.strip()}",
        "",
        "Answer the trap question as a strict boolean (passed = true only if the interviewer clearly "
        "did the thing described). Provide a one-sentence justification. If passed is true, include "
        "quoted_spans copied verbatim from the transcript proving it. If passed is false, you may "
        "leave quoted_spans empty (an absence cannot be quoted).",
        "",
        "TRANSCRIPT:",
        _fence(transcript_text),
    ]
    return JUDGE_SYSTEM, "\n".join(lines)
