"""Chart builders produce valid PNGs; the reporter writes a self-contained HTML.

We assert structure (valid PNG bytes, files written, images embedded), never pixel content.
"""

from __future__ import annotations

from moderator_eval import charts, config, report
from moderator_eval.evaluator import save_run_meta, save_scores

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _is_png(data: bytes) -> bool:
    return data.startswith(PNG_MAGIC)


def test_run_chart_builders_return_pngs(sample_scores):
    for builder in (
        charts.rubric_scores_chart,
        charts.extraction_chart,
        charts.trap_chart,
        charts.overview_heatmap,
    ):
        assert _is_png(charts.fig_to_png_bytes(builder(sample_scores)))


def test_separation_chart_renders(sample_scores):
    assert _is_png(charts.fig_to_png_bytes(charts.separation_chart(sample_scores, 0.5)))


def test_stability_chart_renders():
    stability = {
        "rubric": {
            "probing_depth": {"label": "Probing depth", "scores": [4, 5, 4, 4, 5], "stdev": 0.5},
            "guide_coverage": {"label": "Guide coverage", "scores": [3, 3, 4, 3, 3], "stdev": 0.4},
        },
        "trap": {"votes": [True] * 9 + [False], "agreement": 0.9, "passed": True},
    }
    assert _is_png(charts.fig_to_png_bytes(charts.stability_chart(stability)))


def test_build_report_writes_self_contained_html(tmp_path, monkeypatch, sample_scores):
    monkeypatch.setattr(config, "results_dir", lambda: tmp_path / "results")
    monkeypatch.setattr(config, "charts_dir", lambda: tmp_path / "charts")
    monkeypatch.setattr(config, "report_path", lambda: tmp_path / "report.html")

    run_id = "testrun"
    for s in sample_scores:
        save_scores(run_id, s["persona_id"], s)
    save_run_meta(run_id, {"run_id": run_id, "moderator_model": "m", "judge_model": "j", "judge_runs": 3})

    html_path = report.build_report(run_id)
    assert html_path.exists()

    # four run-report PNGs on disk
    chart_files = sorted((tmp_path / "charts").glob("*.png"))
    assert len(chart_files) == 4

    html = html_path.read_text(encoding="utf-8")
    assert html.count("data:image/png;base64") == 4  # all embedded, no external refs
    assert "http://" not in html and "https://" not in html  # self-contained / offline
