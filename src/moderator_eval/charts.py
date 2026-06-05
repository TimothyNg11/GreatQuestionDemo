"""Chart builders. Pure functions: each takes aggregated score dicts and returns a matplotlib
Figure (no file I/O), so they're easy to unit-test. report.py and self_check.py turn the figures
into PNG bytes and write/embed them.

Variance from the n=3 judging is surfaced *visually* (error bars, box plots) rather than in prose --
that's the whole point of the charts-only report.
"""

from __future__ import annotations

import io
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless / no display
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_PERSONA_GAP = 1.6
_VERDICT_COLORS = {"hit": "#2e7d32", "partial": "#f9a825", "miss": "#c62828"}


def fig_to_png_bytes(fig: plt.Figure) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def _persona_labels(scores: list[dict[str, Any]]) -> list[str]:
    return [s.get("persona_name", s.get("persona_id", "?")) for s in scores]


def _rubric_dims(scores: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """(key, label) for each rubric dimension, in the order stored on the first persona."""
    first = scores[0]["rubric"]
    return [(k, v.get("label", k)) for k, v in first.items()]


# --------------------------------------------------------------------------------------
# Chart 1 — rubric scores by persona (process quality)
# --------------------------------------------------------------------------------------
def rubric_scores_chart(scores: list[dict[str, Any]]) -> plt.Figure:
    personas = _persona_labels(scores)
    dims = _rubric_dims(scores)
    n_p, n_d = len(personas), len(dims)
    x = np.arange(n_p) * _PERSONA_GAP
    width = (_PERSONA_GAP * 0.8) / n_d

    fig, ax = plt.subplots(figsize=(max(8.0, n_p * 1.9), 5.2))
    cmap = plt.get_cmap("tab10")
    for j, (key, label) in enumerate(dims):
        med, lo, hi = [], [], []
        for s in scores:
            cell = s["rubric"][key]
            m = cell["median"] if cell["median"] is not None else 0.0
            mn = cell["min"] if cell["min"] is not None else m
            mx = cell["max"] if cell["max"] is not None else m
            med.append(m)
            lo.append(m - mn)
            hi.append(mx - m)
        offset = j * width - (_PERSONA_GAP * 0.8) / 2 + width / 2
        ax.bar(
            x + offset, med, width, yerr=[lo, hi], capsize=3,
            color=cmap(j), label=label, error_kw={"elinewidth": 1, "alpha": 0.7},
        )

    ax.set_xticks(x)
    ax.set_xticklabels(personas, rotation=18, ha="right")
    ax.set_ylim(0, 5.6)
    ax.set_yticks(range(0, 6))
    ax.set_ylabel("Score (1–5)")
    ax.set_title("Pass 1 · Universal rubric (process quality)\nbars = n=3 median, error bars = n=3 min–max spread")
    ax.legend(ncol=min(4, n_d), fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------------------
# Chart 2 — hidden-truth extraction (outcome quality)
# --------------------------------------------------------------------------------------
def extraction_chart(scores: list[dict[str, Any]]) -> plt.Figure:
    personas = _persona_labels(scores)
    x = np.arange(len(personas))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(max(10.0, len(personas) * 2.0), 4.8))

    # Left: extraction % with n=3 error bars
    pct = [s["extraction"]["percent"] * 100 for s in scores]
    lo, hi = [], []
    for s, p in zip(scores, pct, strict=True):
        ex = s["extraction"]
        mn = (ex["min"] if ex["min"] is not None else ex["percent"]) * 100
        mx = (ex["max"] if ex["max"] is not None else ex["percent"]) * 100
        lo.append(p - mn)
        hi.append(mx - p)
    ax1.bar(x, pct, yerr=[lo, hi], capsize=4, color="#1565c0", alpha=0.85,
            error_kw={"elinewidth": 1, "alpha": 0.7})
    ax1.set_xticks(x)
    ax1.set_xticklabels(personas, rotation=18, ha="right")
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("Hidden truths surfaced (%)")
    ax1.set_title("Pass 2 · Extraction score\n(error bars = n=3 spread)")
    ax1.grid(axis="y", alpha=0.25)

    # Right: stacked hit/partial/miss counts (by majority verdict)
    hits = np.array([s["extraction"]["hit"] for s in scores])
    parts = np.array([s["extraction"]["partial"] for s in scores])
    miss = np.array([s["extraction"]["miss"] for s in scores])
    ax2.bar(x, hits, color=_VERDICT_COLORS["hit"], label="hit")
    ax2.bar(x, parts, bottom=hits, color=_VERDICT_COLORS["partial"], label="partial")
    ax2.bar(x, miss, bottom=hits + parts, color=_VERDICT_COLORS["miss"], label="miss")
    ax2.set_xticks(x)
    ax2.set_xticklabels(personas, rotation=18, ha="right")
    ax2.set_ylabel("# hidden truths (by majority verdict)")
    ax2.set_title("Pass 2 · Per-truth outcome")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------------------
# Chart 3 — trap check (persona-specific failure)
# --------------------------------------------------------------------------------------
def trap_chart(scores: list[dict[str, Any]]) -> plt.Figure:
    personas = _persona_labels(scores)
    y = np.arange(len(personas))
    fig, ax = plt.subplots(figsize=(8.5, max(3.0, len(personas) * 0.7)))
    for i, s in enumerate(scores):
        trap = s["trap"]
        n_runs = max(1, trap["n_runs"])
        frac = trap["n_pass"] / n_runs
        passed = trap["passed"]
        color = "#2e7d32" if passed else "#c62828"
        ax.barh(i, frac, color=color, alpha=0.85)
        label = f"{'PASS' if passed else 'FAIL'} · {trap['tally']}"
        ax.text(min(frac + 0.02, 0.98), i, label, va="center", ha="left", fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels(personas)
    ax.set_xlim(0, 1.18)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xticklabels(["none", "half", "all"])
    ax.set_xlabel("Fraction of judge runs voting PASS")
    ax.set_title("Pass 3 · Trap check (did the moderator catch this persona's designed failure?)")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------------------
# Chart 4 — overview scorecard heatmap
# --------------------------------------------------------------------------------------
def overview_heatmap(scores: list[dict[str, Any]]) -> plt.Figure:
    personas = _persona_labels(scores)
    dims = _rubric_dims(scores)
    col_labels = [label for _, label in dims] + ["Extraction", "Trap"]

    matrix = np.zeros((len(personas), len(col_labels)))
    annot: list[list[str]] = []
    for i, s in enumerate(scores):
        row_txt = []
        for j, (key, _) in enumerate(dims):
            m = s["rubric"][key]["median"]
            matrix[i, j] = (m / 5.0) if m is not None else 0.0
            row_txt.append("–" if m is None else f"{m:g}")
        ext = s["extraction"]["percent"]
        matrix[i, len(dims)] = ext
        row_txt.append(f"{ext * 100:.0f}%")
        trap_pass = s["trap"]["passed"]
        matrix[i, len(dims) + 1] = 1.0 if trap_pass else 0.0
        row_txt.append("PASS" if trap_pass else "FAIL")
        annot.append(row_txt)

    fig, ax = plt.subplots(figsize=(max(8.0, len(col_labels) * 1.4), max(3.5, len(personas) * 0.7)))
    im = ax.imshow(matrix, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=20, ha="right")
    ax.set_yticks(range(len(personas)))
    ax.set_yticklabels(personas)
    for i in range(len(personas)):
        for j in range(len(col_labels)):
            ax.text(j, i, annot[i][j], ha="center", va="center", fontsize=9, color="#222")
    ax.set_title("Scorecard overview (normalized 0–1; green = better)")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------------------
# Chart 5 — persona separation (self-check)
# --------------------------------------------------------------------------------------
def separation_chart(scores: list[dict[str, Any]], spread_threshold: float) -> plt.Figure:
    personas = _persona_labels(scores)
    dims = _rubric_dims(scores)
    overall = []
    for s in scores:
        vals = [s["rubric"][k]["median"] for k, _ in dims if s["rubric"][k]["median"] is not None]
        overall.append(sum(vals) / len(vals) if vals else 0.0)
    spread = (max(overall) - min(overall)) if overall else 0.0
    trap_fails = sum(1 for s in scores if not s["trap"]["passed"])

    fig, ax = plt.subplots(figsize=(max(8.0, len(personas) * 1.6), 4.8))
    x = np.arange(len(personas))
    ax.bar(x, overall, color="#5e35b1", alpha=0.85)
    ax.axhline(np.mean(overall), color="#999", linestyle="--", linewidth=1, label="mean")
    ax.set_xticks(x)
    ax.set_xticklabels(personas, rotation=18, ha="right")
    ax.set_ylim(0, 5.4)
    ax.set_ylabel("Mean Pass-1 rubric score")
    spread_ok = "PASS" if spread >= spread_threshold else "FAIL"
    trap_ok = "PASS" if trap_fails >= 1 else "FAIL"
    ax.set_title(
        "Self-check · Persona separation\n"
        f"score spread = {spread:.2f} (need ≥ {spread_threshold:g}) → {spread_ok}   |   "
        f"trap failures = {trap_fails} (need ≥ 1) → {trap_ok}"
    )
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------------------
# Chart 6 — judge stability (self-check)
# --------------------------------------------------------------------------------------
def stability_chart(stability: dict[str, Any]) -> plt.Figure:
    rubric = stability["rubric"]  # {key: {"label":.., "scores":[...], "stdev":..}}
    trap = stability["trap"]  # {"votes":[...], "agreement":.., "passed":..}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8), gridspec_kw={"width_ratios": [3, 1]})

    # Only plot dimensions that have at least one valid run (an empty series crashes boxplot).
    series = [(v["label"], v["scores"]) for v in rubric.values() if v["scores"]]
    if series:
        labels, data = zip(*series, strict=True)
        ax1.boxplot(list(data), tick_labels=list(labels), showmeans=True)
        for i, (_label, scores) in enumerate(series, start=1):
            ax1.scatter([i] * len(scores), scores, alpha=0.35, color="#1565c0", s=18)
    else:
        ax1.text(0.5, 0.5, "no valid judge runs", ha="center", va="center",
                 transform=ax1.transAxes)
    ax1.set_ylim(0, 5.6)
    ax1.set_ylabel("Score (1–5)")
    ax1.tick_params(axis="x", rotation=15)
    worst = max((v["stdev"] for v in rubric.values()), default=0.0)
    ax1.set_title(
        f"Self-check · Judge stability over 10 repeats\nmax dimension stdev = {worst:.2f} "
        f"(need ≤ 1.0) → {'PASS' if worst <= 1.0 else 'FAIL'}"
    )
    ax1.grid(axis="y", alpha=0.25)

    agree = trap["agreement"]
    ax2.bar(["trap"], [agree], color="#2e7d32" if agree >= 0.7 else "#c62828", alpha=0.85)
    ax2.axhline(0.7, color="#999", linestyle="--", linewidth=1)
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("Fraction agreeing with majority")
    ax2.set_title(f"Trap agreement\n{agree*100:.0f}% (need ≥ 70%)")
    fig.tight_layout()
    return fig
