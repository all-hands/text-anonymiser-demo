from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from anonymizer import diagnostics as d
from anonymizer import dp_illustration as dp
from anonymizer.quasi_identifiers import RISK_TIER_ORDER

REPO_ROOT = Path(__file__).resolve().parents[1]
FIGURES = REPO_ROOT / "app_privacy_figures.py"


def test_dp_illustration_imports_no_streamlit_or_plotly() -> None:
    code = (
        "import sys, anonymizer.dp_illustration; "
        "bad = [m for m in ('streamlit', 'plotly') if m in sys.modules]; "
        "sys.exit(1 if bad else 0)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr


def _figs():
    pytest.importorskip("plotly", reason="figure builders need the full dependency set (requirements-dev.lock.txt) (plotly)")
    import app_privacy_figures

    return app_privacy_figures


def _comments() -> list[d.CorpusComment]:
    rows = [
        (1, "x" * 10, "[NAME] ok", 0.9, ("Uniqueness claim",)),
        (2, "x" * 10, "ok", 0.2, ()),
        (3, "x" * 100, "[ORG] x", 0.5, ("Uniqueness claim",)),
        (4, "x" * 100, "y", 0.1, ()),
        (5, "x" * 400, "[LOCATION] z", 0.8, ("Temporal self-reference",)),
        (6, "x" * 10, "ok again", 0.25, ()),
    ]
    return [
        d.CorpusComment(line=line, raw=raw, anon=anon, risk=risk, flags=flags)
        for line, raw, anon, risk, flags in rows
    ]


def _groups_and_stats():
    comments = _comments()
    groups = d.heuristic_groups(comments)
    return comments, groups


def test_figures_module_imports_no_streamlit() -> None:
    tree = ast.parse(FIGURES.read_text(encoding="utf-8"))
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.append(node.module)
    assert not [m for m in modules if m.split(".")[0] == "streamlit"]


def test_k_histogram_marks_target_and_actual_minimum() -> None:
    figs = _figs()
    _, groups = _groups_and_stats()
    k = d.k_anonymity_stats(groups)
    fig = figs.fig_k_group_sizes_hist(k, 3)
    assert [t.type for t in fig.data] == ["histogram"]
    assert list(fig.data[0].x) == list(k.group_sizes)
    assert [a.text for a in fig.layout.annotations] == ["k=3", f"actual min={k.k_min}"]
    assert fig.layout.title.text == "Distribution of heuristic group sizes"


def test_smallest_groups_bars_are_red_only_below_target() -> None:
    figs = _figs()
    _, groups = _groups_and_stats()
    fig = figs.fig_k_smallest_groups(groups, 2)
    sizes = list(fig.data[0].x)
    colours = list(fig.data[0].marker.color)
    assert sorted(sizes) == sorted(g.size for g in groups)
    for size, colour in zip(sizes, colours):
        assert colour == (figs.DANGER if size < 2 else figs.SUCCESS)
    assert fig.layout.yaxis.autorange == "reversed"


def test_treemap_has_one_cell_per_group_with_comment_previews() -> None:
    figs = _figs()
    comments, groups = _groups_and_stats()
    fig = figs.fig_k_treemap(groups, comments)
    tree = fig.data[0]
    assert len(tree.labels) == len(groups)
    assert sum(tree.values) == len(comments)
    two = next(i for i, g in enumerate(groups) if g.size == 2)
    assert "#2: ok" in tree.customdata[two]


def test_l_pie_and_composition_charts() -> None:
    figs = _figs()
    _, groups = _groups_and_stats()
    l_stats = d.l_diversity_stats(groups)
    pie = figs.fig_l_tier_pie(l_stats)
    assert list(pie.data[0].labels) == [f"l={k}" for k in l_stats.counts]
    assert sum(pie.data[0].values) == len(groups)

    stack = figs.fig_l_tier_composition(groups)
    assert [t.name for t in stack.data] == ["Low", "Medium", "High", "Unknown"]
    assert stack.layout.barmode == "stack"


def test_t_closeness_charts_mark_target_and_reference_distribution() -> None:
    figs = _figs()
    comments, groups = _groups_and_stats()
    tc = d.t_closeness_stats(comments, groups)

    hist = figs.fig_t_emd_hist(tc, 0.2)
    assert [a.text for a in hist.layout.annotations] == ["t=0.2"]
    assert list(hist.data[0].x) == list(tc.group_emd)

    dist = figs.fig_t_global_distribution(tc)
    assert list(dist.data[0].x) == list(tc.global_distribution)
    assert list(dist.data[0].x) == list(RISK_TIER_ORDER)

    scatter = figs.fig_t_size_vs_emd(groups, tc, 0.2)
    assert list(scatter.data[0].x) == [g.size for g in groups]
    assert [a.text for a in scatter.layout.annotations] == ["t=0.2"]


def test_dp_figures_use_the_scales_and_the_true_count() -> None:
    figs = _figs()
    scales = dp.noise_scales(1.0, 1.0, 1e-5)
    draws = dp.draw_noise(scales, num_samples=200, count_draws=50)
    noise = figs.fig_dp_noise_distributions(scales, draws)
    assert [t.type for t in noise.data] == ["histogram", "histogram"]
    assert "ε=1.0" in noise.layout.title.text and "Δf=1.0" in noise.layout.title.text

    curves = dp.utility_curves(1.0, 1e-5, np.linspace(dp.EPSILON_MIN, dp.EPSILON_MAX, 50))
    budget = figs.fig_dp_privacy_budget(curves, 1.0)
    assert len(budget.data) == 4
    assert [a.text for a in budget.layout.annotations if a.text.startswith("ε=")] == ["ε=1.0"]

    sim = dp.simulate_counts(draws, true_count=42)
    counts = figs.fig_dp_count_noise(sim)
    assert [a.text for a in counts.layout.annotations] == ["true=42"]
    assert counts.layout.title.text == "Noisy count distribution around true count=42"


def test_reid_figures_match_the_summary() -> None:
    figs = _figs()
    comments, _ = _groups_and_stats()
    reid = d.reid_risk_summary(comments)

    hist = figs.fig_reid_score_hist(reid, 0.6)
    assert list(hist.data[0].x) == list(reid.scores)
    assert [a.text for a in hist.layout.annotations] == ["threshold=0.6"]

    violins = figs.fig_reid_length_violins(reid)
    assert [t.type for t in violins.data] == ["violin"] * len(reid.scores_by_length)
    assert [t.name for t in violins.data] == list(reid.scores_by_length)

    cdf = figs.fig_reid_cdf(reid, 0.6)
    assert list(cdf.data[0].y) == list(reid.cdf)
    assert cdf.data[0].y[-1] == 1.0


def test_cooccurrence_heatmap_and_redaction_bars() -> None:
    figs = _figs()
    comments = _comments()
    cooc = d.cooccurrence_matrix(comments, {"NAME": 1, "ORG": 1})
    heat = figs.fig_cooccurrence_heatmap(cooc)
    assert list(heat.data[0].x) == list(cooc.labels)
    assert np.array_equal(np.array(heat.data[0].z), np.array(cooc.counts))

    bars = figs.fig_redactions_by_label({"NAME": 3, "ORG": 1})
    assert list(bars.data[0].x) == ["NAME", "ORG"]
    assert list(bars.data[0].y) == [3, 1]


def test_radar_and_sweep_and_gauges() -> None:
    figs = _figs()
    radar = figs.fig_protection_radar()
    assert [t.name for t in radar.data] == ["Redact", "Flag", "Paraphrase", "Aggregate"]
    assert all(len(t.r) == len(t.theta) == 7 for t in radar.data)

    curves = dp.utility_curves(1.0, 1e-5, np.linspace(dp.EPSILON_MIN, dp.EPSILON_MAX, 60))
    sweep = figs.fig_utility_sweep(curves)
    assert [t.name for t in sweep.data] == ["Privacy score", "Laplace utility", "Gaussian utility"]
    assert next(a.text for a in sweep.layout.annotations).startswith("balance ε≈")

    profile = d.corpus_profile([0.1, 0.9], modified_lines=1, total_lines=2)
    gauges = figs.fig_corpus_gauges(profile)
    assert [t.title.text for t in gauges.data] == [
        "Mean risk", "High-risk fraction", "Redaction rate",
    ]
    assert gauges.data[0].value == pytest.approx(profile.mean_risk)


def test_builders_are_deterministic_for_the_same_statistics() -> None:
    figs = _figs()
    _, groups = _groups_and_stats()
    k = d.k_anonymity_stats(groups)
    first = figs.fig_k_smallest_groups(groups, 2).to_json()
    second = figs.fig_k_smallest_groups(groups, 2).to_json()
    assert first == second
    assert figs.fig_k_group_sizes_hist(k, 3).to_json() == figs.fig_k_group_sizes_hist(k, 3).to_json()
