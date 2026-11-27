from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from anonymizer.diagnostics import (
    PROTECTION_LEVEL_RADAR,
    CooccurrenceMatrix,
    CorpusComment,
    CorpusProfile,
    HeuristicGroup,
    KAnonymityStats,
    LDiversityStats,
    ReIdRiskSummary,
    TClosenessStats,
    largest_groups,
    smallest_groups,
)
from anonymizer.dp_illustration import (
    CountSimulation,
    NoiseDraws,
    NoiseScales,
    UtilityCurves,
)
from anonymizer.quasi_identifiers import RISK_HIGH, RISK_MEDIUM

PLOTLY_TEMPLATE = None
ACCENT          = "#5B9BD5"
DANGER          = "#D64550"
WARNING         = "#E8B04B"
SUCCESS         = "#4C9A6A"
PURPLE          = "#8B7EC8"
PINK            = "#B86B8F"

TIER_COLOURS = {"low": SUCCESS, "medium": WARNING, "high": DANGER, "unknown": "#6b7280"}
TIER_ORDER = ("low", "medium", "high", "unknown")


def fig_k_group_sizes_hist(k: KAnonymityStats, k_target: int) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=list(k.group_sizes),
        nbinsx=max(len(set(k.group_sizes)), 1),
        marker_color=ACCENT,
        name="Group sizes",
    ))
    fig.add_vline(
        x=k_target, line_dash="dash", line_color=DANGER,
        annotation_text=f"k={k_target}", annotation_position="top right",
    )
    fig.add_vline(
        x=k.k_min, line_dash="dot", line_color=WARNING,
        annotation_text=f"actual min={k.k_min}", annotation_position="top left",
    )
    fig.update_layout(
        title="Distribution of heuristic group sizes",
        xaxis_title="Group size",
        yaxis_title="# of classes",
        template=PLOTLY_TEMPLATE,
        height=350,
    )
    return fig


def fig_k_smallest_groups(groups: Sequence[HeuristicGroup], k_target: int) -> go.Figure:
    smallest = smallest_groups(groups, 15)
    labels = [
        f"{g.flags[:20]}…/{g.length_bucket[:10]}" if len(str(g.flags)) > 20
        else f"{g.flags}/{g.length_bucket[:10]}"
        for g in smallest
    ]
    sizes = [g.size for g in smallest]
    colours = [DANGER if s < k_target else SUCCESS for s in sizes]

    fig = go.Figure(go.Bar(
        x=sizes, y=labels, orientation="h",
        marker_color=colours, text=sizes, textposition="auto",
    ))
    fig.update_layout(
        title="15 smallest heuristic groups",
        xaxis_title="Group size",
        template=PLOTLY_TEMPLATE,
        height=350,
        yaxis=dict(autorange="reversed"),
    )
    return fig


def fig_k_treemap(
    groups: Sequence[HeuristicGroup], comments: Sequence[CorpusComment],
) -> go.Figure:
    line_to_text = {c.line: (c.anon or c.raw) for c in comments}

    labels_tree  = []
    sizes_tree   = []
    hover_texts  = []

    for g in groups:
        qi_str = ", ".join(g.flags) if g.flags != ("none",) else "no flags"
        labels_tree.append(f"{qi_str}<br>{g.length_bucket}")
        sizes_tree.append(g.size)

        preview_lines = []
        for ln in g.lines[:5]:
            txt = line_to_text.get(ln, "")
            snippet = (txt[:90] + "…") if len(txt) > 90 else txt
            preview_lines.append(f"#{ln}: {snippet}")
        if g.size > 5:
            preview_lines.append(f"… and {g.size - 5} more")
        hover_texts.append("<br>".join(preview_lines))

    fig = go.Figure(go.Treemap(
        labels=labels_tree,
        parents=[""] * len(labels_tree),
        values=sizes_tree,
        customdata=hover_texts,
        hovertemplate=(
            "<b>%{label}</b><br>"
            "Group size: %{value}<br><br>"
            "%{customdata}"
            "<extra></extra>"
        ),
        marker=dict(
            colorscale="RdYlGn",
            cmin=0, cmax=max(sizes_tree),
            colors=sizes_tree,
            colorbar=dict(title="Group size"),
        ),
        textinfo="label+value",
    ))
    fig.update_layout(
        title="Group treemap — hover a cell to see its comments",
        template=PLOTLY_TEMPLATE,
        height=500,
    )
    return fig


def fig_l_tier_pie(l_stats: LDiversityStats) -> go.Figure:
    counts = l_stats.counts
    fig = go.Figure(go.Pie(
        labels=[f"l={k}" for k in counts],
        values=list(counts.values()),
        hole=0.4,
        marker_colors=[DANGER, WARNING, SUCCESS, ACCENT, PURPLE][:len(counts)],
    ))
    fig.update_layout(
        title="l-diversity distribution across heuristic groups",
        template=PLOTLY_TEMPLATE,
        height=350,
    )
    return fig


def fig_l_tier_composition(groups: Sequence[HeuristicGroup]) -> go.Figure:
    largest = largest_groups(groups, 20)
    fig = go.Figure()
    for tier in TIER_ORDER:
        ys = [g.tier_counts()[tier] for g in largest]
        fig.add_trace(go.Bar(
            name=tier.capitalize(),
            y=[str(g.key) for g in largest],
            x=ys,
            orientation="h",
            marker_color=TIER_COLOURS[tier],
        ))
    fig.update_layout(
        barmode="stack",
        title="Top-20 groups: risk-tier composition",
        xaxis_title="Comment count",
        template=PLOTLY_TEMPLATE,
        height=350,
    )
    return fig


def fig_t_emd_hist(tc: TClosenessStats, t_target: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=list(tc.group_emd),
        nbinsx=30,
        marker_color=ACCENT,
        name="EMD",
    ))
    fig.add_vline(
        x=t_target, line_dash="dash", line_color=DANGER,
        annotation_text=f"t={t_target}", annotation_position="top right",
    )
    fig.update_layout(
        title="EMD per heuristic group",
        xaxis_title="EMD(local, global)",
        yaxis_title="# of groups",
        template=PLOTLY_TEMPLATE,
        height=350,
    )
    return fig


def fig_t_global_distribution(tc: TClosenessStats) -> go.Figure:
    global_dist = tc.global_distribution
    fig = go.Figure(go.Bar(
        x=list(global_dist.keys()),
        y=list(global_dist.values()),
        marker_color=[TIER_COLOURS[t] for t in global_dist],
    ))
    fig.update_layout(
        title="Global risk-tier distribution (reference distribution)",
        xaxis_title="Risk tier",
        yaxis_title="Proportion",
        template=PLOTLY_TEMPLATE,
        height=350,
    )
    return fig


def fig_t_size_vs_emd(
    groups: Sequence[HeuristicGroup], tc: TClosenessStats, t_target: float,
) -> go.Figure:
    class_sizes = [g.size for g in groups]
    fig = go.Figure(go.Scatter(
        x=class_sizes,
        y=list(tc.group_emd),
        mode="markers",
        marker=dict(
            color=list(tc.group_emd),
            colorscale="RdYlGn_r",
            showscale=True,
            colorbar=dict(title="EMD"),
            size=8,
        ),
    ))
    fig.add_hline(
        y=t_target, line_dash="dash", line_color=DANGER,
        annotation_text=f"t={t_target}",
    )
    fig.update_layout(
        title="Group size vs. EMD (red line = target t)",
        xaxis_title="Heuristic group size",
        yaxis_title="EMD from global distribution",
        template=PLOTLY_TEMPLATE,
        height=400,
    )
    return fig


def fig_dp_noise_distributions(scales: NoiseScales, draws: NoiseDraws) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=draws.laplace, name=f"Laplace (b={scales.laplace_scale:.2f})",
        opacity=0.7, nbinsx=120, marker_color=ACCENT,
        histnorm="probability density",
    ))
    fig.add_trace(go.Histogram(
        x=draws.gaussian, name=f"Gaussian (σ={scales.gaussian_sigma:.2f})",
        opacity=0.7, nbinsx=120, marker_color=PINK,
        histnorm="probability density",
    ))
    fig.update_layout(
        barmode="overlay",
        title=f"Noise distributions — ε={scales.epsilon}, Δf={scales.sensitivity:.1f}",
        xaxis_title="Noise value",
        yaxis_title="Density",
        template=PLOTLY_TEMPLATE,
        height=400,
        legend=dict(x=0.02, y=0.98),
    )
    return fig


def fig_dp_privacy_budget(curves: UtilityCurves, epsilon: float) -> go.Figure:
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Noise std dev vs. ε", "Privacy–utility tradeoff"),
    )
    fig.add_trace(
        go.Scatter(x=curves.epsilons, y=curves.laplace_std, name="Laplace std",
                   line_color=ACCENT),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=curves.epsilons, y=curves.gaussian_std, name="Gaussian std",
                   line_color=PINK),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=curves.laplace_std, y=curves.laplace_utility, name="Laplace",
                   line_color=ACCENT, mode="lines", showlegend=False),
        row=1, col=2,
    )
    fig.add_trace(
        go.Scatter(x=curves.gaussian_std, y=curves.gaussian_utility, name="Gaussian",
                   line_color=PINK, mode="lines", showlegend=False),
        row=1, col=2,
    )
    fig.add_vline(
        x=epsilon, line_dash="dash", line_color=WARNING,
        annotation_text=f"ε={epsilon}", row=1, col=1,
    )
    fig.update_xaxes(title_text="ε", row=1, col=1)
    fig.update_yaxes(title_text="Std dev of noise", row=1, col=1)
    fig.update_xaxes(title_text="Noise std dev", row=1, col=2)
    fig.update_yaxes(title_text="Normalised utility", row=1, col=2)
    fig.update_layout(
        template=PLOTLY_TEMPLATE, height=400,
        title="Privacy budget analysis",
    )
    return fig


def fig_dp_count_noise(sim: CountSimulation) -> go.Figure:
    true_count = sim.true_count
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=sim.laplace, name="Laplace", opacity=0.7,
        nbinsx=60, marker_color=ACCENT, histnorm="probability density",
    ))
    fig.add_trace(go.Histogram(
        x=sim.gaussian, name="Gaussian", opacity=0.7,
        nbinsx=60, marker_color=PINK, histnorm="probability density",
    ))
    fig.add_vline(
        x=true_count, line_dash="solid", line_color=SUCCESS,
        annotation_text=f"true={true_count}",
    )
    fig.update_layout(
        barmode="overlay",
        title=f"Noisy count distribution around true count={true_count}",
        xaxis_title="Reported count",
        yaxis_title="Density",
        template=PLOTLY_TEMPLATE,
        height=350,
    )
    return fig


def fig_reid_score_hist(reid: ReIdRiskSummary, risk_threshold: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=list(reid.scores),
        nbinsx=30,
        marker=dict(
            color=list(reid.scores),
            colorscale="RdYlGn_r",
            showscale=True,
            colorbar=dict(title="Risk"),
        ),
        histnorm="",
    ))
    fig.add_vline(x=risk_threshold, line_dash="dash", line_color=DANGER,
                  annotation_text=f"threshold={risk_threshold}")
    fig.update_layout(
        title="Risk score distribution",
        xaxis_title="Re-identification risk score",
        yaxis_title="Comments",
        template=PLOTLY_TEMPLATE,
        height=350,
    )
    return fig


def fig_reid_length_violins(reid: ReIdRiskSummary) -> go.Figure:
    fig = go.Figure()
    for bkt, bkt_scores in reid.scores_by_length.items():
        fig.add_trace(go.Violin(
            y=list(bkt_scores), name=bkt, box_visible=True,
            meanline_visible=True, fillcolor=ACCENT, opacity=0.6,
        ))
    fig.update_layout(
        title="Risk by text-length bucket",
        yaxis_title="Risk score",
        template=PLOTLY_TEMPLATE,
        height=350,
    )
    return fig


def fig_reid_cdf(reid: ReIdRiskSummary, risk_threshold: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(reid.sorted_scores), y=list(reid.cdf), mode="lines",
        line=dict(color=ACCENT, width=2), fill="tozeroy",
        fillcolor="rgba(34,211,238,0.15)",
        name="CDF",
    ))
    fig.add_vline(x=risk_threshold, line_dash="dash", line_color=DANGER,
                  annotation_text=f"threshold={risk_threshold}")
    fig.update_layout(
        title="Cumulative distribution of risk scores",
        xaxis_title="Risk score",
        yaxis_title="Fraction of comments ≤ score",
        template=PLOTLY_TEMPLATE,
        height=350,
    )
    return fig


def fig_cooccurrence_heatmap(cooc: CooccurrenceMatrix) -> go.Figure:
    co_matrix = np.array(cooc.counts, dtype=int)
    fig = go.Figure(go.Heatmap(
        z=co_matrix,
        x=list(cooc.labels),
        y=list(cooc.labels),
        colorscale="YlOrRd",
        text=co_matrix,
        texttemplate="%{text}",
        colorbar=dict(title="Co-occurrence count"),
    ))
    fig.update_layout(
        title="Flag co-occurrence (count = comments where both appear)",
        template=PLOTLY_TEMPLATE,
        height=500,
    )
    return fig


def fig_redactions_by_label(redactions_by_label: Mapping[str, int]) -> go.Figure:
    fig = px.bar(
        x=list(redactions_by_label.keys()),
        y=list(redactions_by_label.values()),
        color=list(redactions_by_label.values()),
        color_continuous_scale="Teal",
        title="Redactions by label type",
        labels={"x": "Label", "y": "Count"},
        template=PLOTLY_TEMPLATE,
    )
    fig.update_coloraxes(showscale=False)
    return fig


LEVEL_COLOURS = {
    "Redact":     "#22d3ee",
    "Flag":       "#f59e0b",
    "Paraphrase": "#a78bfa",
    "Aggregate":  "#22c55e",
}


def fig_protection_radar(
    levels: Mapping[str, Mapping[str, int]] = PROTECTION_LEVEL_RADAR,
) -> go.Figure:
    categories = list(next(iter(levels.values())).keys())
    fig = go.Figure()
    for lv_name, scores in levels.items():
        vals = [scores[c] for c in categories]
        vals += [vals[0]]
        fig.add_trace(go.Scatterpolar(
            r=vals,
            theta=categories + [categories[0]],
            fill="toself",
            name=lv_name,
            line_color=LEVEL_COLOURS[lv_name],
            opacity=0.7,
        ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 10])),
        showlegend=True,
        title="Protection level comparison (radar)",
        template=PLOTLY_TEMPLATE,
        height=500,
    )
    return fig


def fig_utility_sweep(sweep: UtilityCurves) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=sweep.epsilons, y=sweep.privacy_score,
        name="Privacy score", line=dict(color=DANGER, dash="dash"),
    ))
    fig.add_trace(go.Scatter(
        x=sweep.epsilons, y=sweep.laplace_utility,
        name="Laplace utility", line=dict(color=ACCENT),
    ))
    fig.add_trace(go.Scatter(
        x=sweep.epsilons, y=sweep.gaussian_utility,
        name="Gaussian utility", line=dict(color=PINK),
    ))
    fig.add_vline(
        x=sweep.balance_epsilon,
        line_dash="dot", line_color=SUCCESS,
        annotation_text=f"balance ε≈{sweep.balance_epsilon:.2f}",
    )
    fig.update_layout(
        title="Privacy–utility curve across ε (Laplace vs. Gaussian)",
        xaxis_title="ε (privacy budget)",
        yaxis_title="Normalised score (0–1)",
        template=PLOTLY_TEMPLATE,
        height=400,
        legend=dict(x=0.01, y=0.5),
    )
    return fig


def fig_corpus_gauges(profile: CorpusProfile) -> go.Figure:
    mean_risk      = profile.mean_risk
    high_frac      = profile.high_risk_fraction
    redaction_rate = profile.redaction_rate

    fig = make_subplots(
        rows=1, cols=3,
        specs=[[{"type": "indicator"}, {"type": "indicator"}, {"type": "indicator"}]],
    )
    gauge_cfg = dict(
        axis=dict(range=[0, 1]),
        bar=dict(color=ACCENT),
        steps=[
            dict(range=[0, RISK_MEDIUM], color=SUCCESS),
            dict(range=[RISK_MEDIUM, RISK_HIGH], color=WARNING),
            dict(range=[RISK_HIGH, 1.0], color=DANGER),
        ],
        threshold=dict(
            line=dict(color="white", width=2), thickness=0.75,
            value=mean_risk,
        ),
    )
    fig.add_trace(
        go.Indicator(mode="gauge+number", value=mean_risk,
                     title={"text": "Mean risk"},
                     gauge=gauge_cfg, number={"valueformat": ".3f"}),
        row=1, col=1,
    )
    fig.add_trace(
        go.Indicator(mode="gauge+number", value=high_frac,
                     title={"text": "High-risk fraction"},
                     gauge=gauge_cfg, number={"valueformat": ".1%"}),
        row=1, col=2,
    )
    fig.add_trace(
        go.Indicator(mode="gauge+number", value=redaction_rate,
                     title={"text": "Redaction rate"},
                     gauge=dict(
                         axis=dict(range=[0, 1]),
                         bar=dict(color=PURPLE),
                         steps=[
                             dict(range=[0, 0.3], color=DANGER),
                             dict(range=[0.3, 0.6], color=WARNING),
                             dict(range=[0.6, 1.0], color=SUCCESS),
                         ],
                     ),
                     number={"valueformat": ".1%"}),
        row=1, col=3,
    )
    fig.update_layout(
        template=PLOTLY_TEMPLATE, height=300,
        title="Corpus privacy gauges",
    )
    return fig
