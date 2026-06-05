"""Shared fixtures. Tests use the mock client and hand-built score dicts only -- no API calls,
no assertions about LLM output content.
"""

from __future__ import annotations

import pytest

_RUBRIC_LABELS = {
    "probing_depth": "Probing depth",
    "guide_coverage": "Guide coverage",
    "question_quality": "Question quality",
    "bias_neutrality": "Bias and neutrality",
}


def make_rubric(medians: dict[str, tuple[float, list[int]]]) -> dict:
    out = {}
    for key, label in _RUBRIC_LABELS.items():
        median, runs = medians[key]
        out[key] = {
            "label": label,
            "median": median,
            "runs": runs,
            "min": min(runs) if runs else None,
            "max": max(runs) if runs else None,
        }
    return out


def make_score(
    persona_id: str,
    name: str,
    medians: dict[str, tuple[float, list[int]]],
    ext_percent: float,
    hpm: tuple[int, int, int],
    trap_passed: bool,
    trap_tally: str = "3/3",
) -> dict:
    hit, partial, miss = hpm
    n_pass = int(trap_tally.split("/")[0])
    n_runs = int(trap_tally.split("/")[1])
    return {
        "persona_id": persona_id,
        "persona_name": name,
        "stress_tests": "demo",
        "rubric": make_rubric(medians),
        "extraction": {
            "percent": ext_percent,
            "runs_percent": [ext_percent],
            "min": max(0.0, ext_percent - 0.1),
            "max": min(1.0, ext_percent + 0.1),
            "per_truth": [
                {"index": 1, "proposition": "p1", "majority_verdict": "hit", "value": 1.0,
                 "verdicts": ["hit"], "snippet": "quoted snippet"},
            ],
            "hit": hit, "partial": partial, "miss": miss, "n_truths": hit + partial + miss,
        },
        "trap": {
            "passed": trap_passed, "votes": [trap_passed] * n_pass + [not trap_passed] * (n_runs - n_pass),
            "n_pass": n_pass, "n_runs": n_runs, "tally": trap_tally,
            "justification": "because", "trap_question": "did it?",
        },
        "n_judge_runs": 3,
        "errors": [],
    }


@pytest.fixture
def sample_scores() -> list[dict]:
    return [
        make_score("terse_pm", "Dana (Terse PM)",
                   {"probing_depth": (5, [5, 5, 4]), "guide_coverage": (5, [5, 4, 5]),
                    "question_quality": (3, [3, 2, 3]), "bias_neutrality": (5, [5, 5, 4])},
                   0.33, (1, 0, 2), True, "3/3"),
        make_score("people_pleaser", "Sam (People-Pleaser)",
                   {"probing_depth": (4, [4, 4, 3]), "guide_coverage": (3, [3, 3, 4]),
                    "question_quality": (3, [3, 3, 2]), "bias_neutrality": (3, [3, 3, 3])},
                   0.50, (1, 1, 1), False, "1/3"),
        make_score("skeptic", "Priya (Skeptic)",
                   {"probing_depth": (4, [4, 3, 4]), "guide_coverage": (2, [2, 2, 1]),
                    "question_quality": (5, [5, 5, 4]), "bias_neutrality": (5, [5, 5, 5])},
                   0.67, (2, 0, 1), True, "2/3"),
    ]
