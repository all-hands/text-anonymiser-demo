from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import streamlit as st

from anonymizer import ProtectionLevel
from anonymizer.diagnostics import (
    comments_from_aggregate,
    comments_from_records,
    cooccurrence_matrix,
    corpus_profile,
    has_risk_scores,
    heuristic_groups,
    k_anonymity_stats,
    l_diversity_stats,
    reid_risk_summary,
    t_closeness_stats,
)
from anonymizer.dp_illustration import (
    EPSILON_MAX,
    EPSILON_MIN,
    draw_noise,
    noise_scales,
    simulate_counts,
    utility_curves,
)
from anonymizer.quasi_identifiers import RISK_HIGH, RISK_MEDIUM, RISK_TIER_ORDER
from app_common import check_password, page_license_footer
from app_privacy_figures import (
    fig_cooccurrence_heatmap,
    fig_corpus_gauges,
    fig_dp_count_noise,
    fig_dp_noise_distributions,
    fig_dp_privacy_budget,
    fig_k_group_sizes_hist,
    fig_k_smallest_groups,
    fig_k_treemap,
    fig_l_tier_composition,
    fig_l_tier_pie,
    fig_protection_radar,
    fig_redactions_by_label,
    fig_reid_cdf,
    fig_reid_length_violins,
    fig_reid_score_hist,
    fig_t_emd_hist,
    fig_t_global_distribution,
    fig_t_size_vs_emd,
    fig_utility_sweep,
)

st.set_page_config(
    page_title="Privacy Diagnostics — Text Anonymiser",
    page_icon="📊",
    layout="wide",
)

if not check_password():
    st.stop()

st.title("Heuristic Privacy Diagnostics")
st.caption(
    "Run the pipeline on the main page first.  "
    "Visualisations are computed from the last pipeline run stored in session."
)
st.caption(
    "⚠️ These panels are **heuristic diagnostics of the redaction output**, not "
    "formal k-anonymity / l-diversity / t-closeness guarantees: comments are "
    "grouped by the risk flags they triggered plus a text-length bucket — "
    "properties of the anonymised text, not quasi-identifiers of the people "
    "behind the comments.  Treat every number below as a risk indicator."
)

if "run_results" not in st.session_state:
    st.info("No results yet — go to the main page, upload a file and press **Run**.")
    st.stop()

results_list = st.session_state["run_results"]

if len(results_list) > 1:
    file_names = [r["uploaded_name"] for r in results_list]
    selected_file = st.selectbox("Select file to analyse", file_names)
    r = next(res for res in results_list if res["uploaded_name"] == selected_file)
else:
    r = results_list[0]

level_enum     = r["level_enum"]
risk_threshold = r["risk_threshold"]
stats          = r["stats"]

if level_enum == ProtectionLevel.AGGREGATE:
    st.info(
        "**Aggregate level:** individual comments are not published.  The "
        "per-comment metrics below describe the *redacted comments sent to the "
        "model*, not the published theme summaries."
    )
    comments = comments_from_aggregate(
        r["raw_text"], stats.redacted_line_indices, stats.redacted_lines,
    )
else:
    comments = comments_from_records(r["raw_text"], r["records"])

has_risk = has_risk_scores(comments)
groups = heuristic_groups(comments)

tabs = st.tabs([
    "k-Grouping (heuristic)",
    "l-Diversity (heuristic)",
    "t-Closeness EMD (heuristic)",
    "Differential Privacy",
    "Re-ID Risk",
    "Flag Co-occurrence",
    "Privacy–Utility Tradeoff",
])


with tabs[0]:
    st.subheader("k-Anonymous Grouping (heuristic)")
    st.markdown(
        "**k-Anonymity** requires every record to be indistinguishable from at least "
        "**k − 1** others on its quasi-identifier (QI) attributes. "
        "If k = 5, an attacker who knows someone's QI profile (e.g. *female, BA History, "
        "2024, exchange student*) cannot narrow the source of a comment down to fewer "
        "than 5 people.\n\n"
        "**How groups are built here:** comments are grouped by the combination of "
        "*(risk flags triggered + text-length bucket)* — properties of the redaction "
        "output. For example, a comment that triggered the `Uniqueness claim` and "
        "`Temporal self-reference` heuristics and is 150–300 characters long belongs "
        "to the group `(Uniqueness claim, Temporal self-reference) / Long`. "
        "All comments in the same group share that flag/length profile."
    )
    st.caption(
        "⚠️ This is a heuristic proxy — the tool has no respondent table, so it "
        "cannot know actual quasi-identifier *values* (e.g. nationality, programme). "
        "A group size ≥ k here does NOT establish k-anonymity for the people behind "
        "the comments. Treat these charts as a risk indicator of the redaction "
        "output, not a formal guarantee."
    )

    k_slider = st.slider(
        "Target k", 1, 20, 5, key="k_slider",
        help="The minimum number of comments that should share each flag/length "
             "profile. k = 5 means no group should be smaller than 5. Red bars in "
             "the chart below fall short of this target.",
    )

    k = k_anonymity_stats(groups)
    satisfies = k.satisfies(k_slider)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Heuristic groups", k.group_count)
    c2.metric("k (minimum group size)", k.k_min,
              delta="✅ satisfies" if satisfies else "❌ violates",
              delta_color="normal" if satisfies else "inverse")
    c3.metric("Median group size", f"{k.k_median:.1f}")
    c4.metric("Singleton classes", k.singleton_count)

    col_hist, col_bar = st.columns(2)

    with col_hist:
        st.plotly_chart(fig_k_group_sizes_hist(k, k_slider), use_container_width=True)

    with col_bar:
        st.plotly_chart(fig_k_smallest_groups(groups, k_slider), use_container_width=True)

    st.markdown(
        "#### Group treemap\n"
        "Each rectangle is one heuristic group — comments that share the same "
        "flag/length profile. **Area** is proportional to group size "
        "(larger rectangle = more comments in the group). **Colour** goes from red "
        "(small, risky group) through yellow to green (large, safer group).\n\n"
        "What to look for: small red rectangles are privacy hotspots — those "
        "comments stand out because very few others share that exact "
        "flag/length combination."
    )
    if len(groups) <= 100:
        st.plotly_chart(fig_k_treemap(groups, comments), use_container_width=True)
    else:
        st.info(f"Treemap omitted — {len(groups)} classes would be unreadable.")


with tabs[1]:
    st.subheader("l-Diversity Analysis (heuristic)")
    st.markdown(
        "**l-Diversity** strengthens k-Anonymity by requiring each equivalence class "
        "to contain at least **l** distinct values of the sensitive attribute — so even "
        "if an attacker knows which group a comment belongs to, they still cannot "
        "determine its content.\n\n"
        "**Why k-Anonymity alone is not enough:**  \n"
        "Imagine 5 comments all sharing the same profile (k = 5 ✅), but all 5 "
        "are negative complaints about grading. An attacker knows *all* comments in "
        "that group are complaints — the sensitive attribute is fully exposed. "
        "l-Diversity requires the group to contain a mix of topics/sentiments.\n\n"
        "**Sensitive attribute used here:** re-identification **risk tier** "
        "(low / medium / high), derived from the per-comment risk scores. "
        "l = 1 means all comments in a group share the same risk tier (fails). "
        "l = 3 means three different tiers are represented. There are at most "
        f"{len(RISK_TIER_ORDER)} tiers (low, medium, high, plus unknown for unscored "
        "comments), so the target cannot exceed that."
    )
    st.caption(
        "Run the pipeline with **Flag** level to generate per-comment risk scores, "
        "which are required for this analysis.  The groups are the heuristic "
        "flag/length groups from the k tab, so this is an l-diversity-style "
        "diagnostic of the redaction output, not a formal guarantee."
    )

    if not has_risk:
        st.warning(
            "No risk scores available — run the pipeline with **Flag** level "
            "to generate per-comment risk assessments needed for l-Diversity."
        )
    else:
        n_tiers = len(RISK_TIER_ORDER)
        l_target = st.slider("Target l", 1, n_tiers, min(2, n_tiers), key="l_slider")

        l_stats = l_diversity_stats(groups)
        satisfies = l_stats.satisfies(l_target)

        c1, c2, c3 = st.columns(3)
        c1.metric("l (min distinct risk tiers per class)", l_stats.l_min,
                  delta="✅ satisfies" if satisfies else "❌ violates",
                  delta_color="normal" if satisfies else "inverse")
        c2.metric("Classes with l ≥ target", l_stats.meeting(l_target))
        c3.metric("Violating classes", l_stats.violating(l_target))

        col_pie, col_stack = st.columns(2)

        with col_pie:
            st.plotly_chart(fig_l_tier_pie(l_stats), use_container_width=True)

        with col_stack:
            st.plotly_chart(fig_l_tier_composition(groups), use_container_width=True)


with tabs[2]:
    st.subheader("t-Closeness Analysis (heuristic)")
    st.markdown(
        "**t-Closeness** goes one step further than l-Diversity. It requires the "
        "**distribution** of the sensitive attribute within each group to closely "
        "mirror the overall distribution in the full dataset.\n\n"
        "**Why l-Diversity is not enough:**  \n"
        "A group might have l = 3 (low, medium, high risk all present), but 90% of "
        "its comments are high-risk. An attacker knows comments in this group are "
        "probably high-risk — the distribution is skewed compared to the overall "
        "dataset. t-Closeness prevents this.\n\n"
        "**How it's measured:** the **Earth Mover's Distance** (EMD) between the "
        "group's sensitive-attribute distribution and the global one, as defined by "
        "Li, Li & Venkatasubramanian, *t-Closeness: Privacy Beyond k-Anonymity and "
        "l-Diversity* (ICDE 2007). The risk tier is ordinal (low < medium < high), "
        "so EMD is the L1 distance between the two cumulative distributions, "
        "normalised by the number of categories: moving one unit of mass by one "
        "tier costs 1/m. EMD = 0 means identical distributions (perfectly "
        "t-close); higher values mean the group's risk profile is unusual. With "
        "m = 4 tiers (low, medium, high, unknown) the maximum is (m − 1)/m = 0.75.\n\n"
        "**Example:** if globally 60% of comments are low-risk, a group where 95% "
        "are low-risk has a high EMD — it's not representative, and an attacker "
        "could exploit that skew.\n\n"
        "**Target t:** all groups should have EMD ≤ t (only meaningful up to 0.75 "
        "with four tiers)."
    )
    st.caption(
        "Run with **Flag** level to generate the risk scores needed for this "
        "analysis.  The groups are the heuristic flag/length groups from the k "
        "tab, so this is a t-closeness-style diagnostic of the redaction output, "
        "not a formal guarantee.  EMD is computed by "
        "`anonymizer.quasi_identifiers.earth_movers_distance`."
    )

    if not has_risk:
        st.warning(
            "No risk scores available — run with **Flag** level to generate "
            "risk assessments needed for t-Closeness."
        )
    else:
        t_target = st.slider(
            "Target t (max EMD)", 0.0, 0.75, 0.2, 0.05, key="t_slider",
        )

        tc = t_closeness_stats(comments, groups)
        satisfies = tc.satisfies(t_target)

        c1, c2, c3 = st.columns(3)
        c1.metric("Max EMD", f"{tc.max_emd:.3f}",
                  delta="✅ satisfies" if satisfies else "❌ violates",
                  delta_color="normal" if satisfies else "inverse")
        c2.metric("Mean EMD", f"{tc.mean_emd:.3f}")
        c3.metric("Violating classes", tc.violating(t_target))

        col_emd, col_global = st.columns(2)

        with col_emd:
            st.plotly_chart(fig_t_emd_hist(tc, t_target), use_container_width=True)

        with col_global:
            st.plotly_chart(fig_t_global_distribution(tc), use_container_width=True)

        st.plotly_chart(fig_t_size_vs_emd(groups, tc, t_target), use_container_width=True)


with tabs[3]:
    st.subheader("Differential Privacy Noise Distributions")
    st.markdown(
        "**Differential Privacy (DP)** adds calibrated random noise to published "
        "statistics so that no single person's data can be detected in the output.\n\n"
        "This dashboard lets you explore two noise mechanisms interactively. The plots "
        "are **illustrative**: they draw continuous Laplace/Gaussian noise, whereas "
        "the theme counts this tool publishes use the discrete **Geometric** mechanism "
        "(integer noise, pure ε-DP); the Laplace/Gaussian choice only applies to "
        "fractional statistics.\n\n"
        "- **Laplace** — pure ε-DP. Heavy-tailed distribution; occasional large "
        "outliers but a hard mathematical guarantee that holds with probability 1.\n"
        "- **Gaussian** — (ε,δ)-DP. Bell-curve shape; fewer extreme values but "
        "requires a small failure probability δ.\n\n"
        "The **count-noise simulator** at the bottom shows roughly what happens "
        "to a theme count (e.g. '5 comments mentioned poor feedback'): the histogram "
        "shows the range of values that would actually be published across 1,000 "
        "hypothetical runs — the green line is the true count, everything else is noise."
    )

    dp_col1, dp_col2 = st.columns(2)
    with dp_col1:
        epsilon_sim = st.slider(
            "ε (privacy budget)", 0.05, 10.0, 1.0, 0.05, key="dp_epsilon_sim",
            help="Lower ε = more noise = stronger privacy. Try dragging left to see "
                 "how the noise distributions widen and the count simulator spreads out.",
        )
        sensitivity_sim = st.slider(
            "Sensitivity (Δf)", 0.1, 10.0, 1.0, 0.1, key="dp_sens_sim",
            help="Maximum change one person can cause in the statistic. For 'number "
                 "of comments in a theme', one person adds or removes exactly 1 comment, "
                 "so Δf = 1. Increase to simulate multi-contribution scenarios.",
        )
    with dp_col2:
        delta_sim  = st.select_slider(
            "δ (Gaussian only)",
            options=[1e-6, 1e-5, 1e-4, 1e-3, 0.01, 0.05, 0.1],
            value=1e-5,
            key="dp_delta_sim",
            format_func=lambda x: f"{x:.0e}",
            help="Failure probability for Gaussian mechanism. Lower δ = safer but "
                 "noisier. Has no effect on the Laplace distribution.",
        )
        num_samples = st.select_slider(
            "Samples",
            options=[1_000, 5_000, 10_000, 50_000],
            value=10_000,
            key="dp_samples",
            help="Number of random draws to simulate. More samples = smoother curves.",
        )

    scales = noise_scales(sensitivity_sim, epsilon_sim, delta_sim)
    draws = draw_noise(scales, num_samples, count_draws=1_000)

    st.plotly_chart(fig_dp_noise_distributions(scales, draws), use_container_width=True)

    curves = utility_curves(
        sensitivity_sim, delta_sim, np.linspace(EPSILON_MIN, EPSILON_MAX, 200),
    )
    st.plotly_chart(fig_dp_privacy_budget(curves, epsilon_sim), use_container_width=True)

    st.markdown("#### Comment-count noise simulator")
    st.caption(
        "Illustrative only: draws continuous Laplace and Gaussian noise around a "
        "theme count. The tool itself publishes theme counts with the discrete "
        "Geometric mechanism (integer-valued noise of similar scale for Δf = 1)."
    )
    true_count = st.slider("True comment count (per theme)", 1, 200, 30, key="dp_true_count")
    sim = simulate_counts(draws, true_count)
    st.plotly_chart(fig_dp_count_noise(sim), use_container_width=True)

    c1, c2 = st.columns(2)
    c1.metric("Laplace MAE", f"{sim.laplace_mae:.2f}")
    c2.metric("Gaussian MAE", f"{sim.gaussian_mae:.2f}")


with tabs[4]:
    st.subheader("Re-identification Risk Analysis")
    st.markdown(
        "A **re-identification risk score** (0–1) estimates how likely it is that a "
        "specific comment could be linked back to its author — even after names and "
        "emails have been removed.\n\n"
        "The score is computed from:\n"
        "- **Quasi-identifier uniqueness** — rare combinations of attributes "
        "(e.g. the only exchange student from a given country) score high\n"
        "- **Cohort size** — the *approximate class size* setting is passed only to the "
        "LLM's risk prompt, so it influences the LLM's estimate; it is not part of "
        "the heuristic score\n"
        "- **Text specificity** — very detailed or unusual phrasing narrows "
        "the pool of possible authors\n\n"
        "**Score bands:**  \n"
        f"🟢 below {RISK_MEDIUM} Low — no pattern of concern found; still review before sharing  \n"
        f"🟡 {RISK_MEDIUM} to below {RISK_HIGH} Medium — consider paraphrasing  \n"
        f"🔴 {RISK_HIGH} and above High — suppress or paraphrase\n\n"
        "These bands (`risk_tier`) are separate from the **risk threshold** set in "
        "the sidebar (default 0.6), which decides which comments are flagged for "
        "manual review.\n\n"
        "The **violin plot** on the right breaks down risk by comment length — "
        "longer comments tend to be riskier because they contain more identifying detail."
    )

    if not has_risk:
        st.warning(
            "No risk scores available — run with **Flag** level to generate "
            "per-comment risk assessments."
        )
    else:
        reid = reid_risk_summary(comments)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Comments scored", reid.scored_count)
        c2.metric("Mean risk", f"{reid.mean:.3f}")
        c3.metric(f"High risk (≥{RISK_HIGH})", reid.high_count)
        c4.metric(f"Medium risk ({RISK_MEDIUM}–{RISK_HIGH})", reid.medium_count)

        col_hist, col_box = st.columns(2)

        with col_hist:
            st.plotly_chart(fig_reid_score_hist(reid, risk_threshold), use_container_width=True)

        with col_box:
            st.plotly_chart(fig_reid_length_violins(reid), use_container_width=True)

        st.plotly_chart(fig_reid_cdf(reid, risk_threshold), use_container_width=True)

        st.markdown("#### Top-10 highest-risk comments")
        st.caption(
            "Each card shows the full anonymised comment, its risk score, and the "
            "specific heuristic patterns that drove the score up. Expand to read."
        )
        _RISK_REASON_HELP = {
            "Uniqueness claim":                "Contains a phrase like 'I was the only…' — "
                                               "by definition singles out one individual.",
            "Demographic self-identification":  "Mentions being an international student or "
                                               "the youngest/oldest — narrows to a demographic minority.",
            "Specific academic background mentioned": "Mentions a specific academic background "
                                               "(e.g. STEM) that few in the cohort may share.",
            "Personal background detail":      "Refers to personal degree, major, home country, "
                                               "or previous university — cross-referenceable.",
            "Personal employment detail":      "Mentions a job, company, or employer — "
                                               "findable on LinkedIn or professional networks.",
            "Temporal self-reference":         "Gives a specific timeframe ('2 years ago', "
                                               "'last semester') that can narrow the author pool.",
            "First-person unique experience":  "Uses 'I have / I had / I studied…' — signals "
                                               "personal experience that distinguishes this author.",
            "Small-group reference":           "Mentions a group of N people — in a small "
                                               "cohort this can be triangulated.",
            "Specific event reference":        "References a particular lecture or class moment "
                                               "— instructors or classmates may recall who reacted.",
        }

        for rec in reid.top_comments:
            text    = rec.anon or rec.raw
            score   = rec.risk
            flags   = rec.flags
            tier    = "🔴" if score >= RISK_HIGH else ("🟡" if score >= RISK_MEDIUM else "🟢")
            flag_str = " · ".join(flags) if flags else "no specific flags"

            with st.expander(
                f"{tier} Line {rec.line} — Risk {score:.3f} — {flag_str}",
                expanded=False,
            ):
                st.markdown("**Full comment (anonymised):**")
                st.info(text)

                if flags:
                    st.markdown("**Why is this high risk?**")
                    for flag in flags:
                        explanation = _RISK_REASON_HELP.get(flag, "Matched a risk heuristic pattern.")
                        st.markdown(f"- **{flag}:** {explanation}")
                else:
                    st.caption(
                        "Risk score from LLM assessment — no specific heuristic patterns matched, "
                        "but the model judged the comment as identifiable from context."
                    )


with tabs[5]:
    st.subheader("Detection-Flag Co-occurrence Heatmap")
    st.markdown(
        "This heatmap shows how often pairs of detector labels (NAME, ORG, LOCATION, "
        "DATE, ID, EMAIL, PHONE, PROGRAM, COURSE_CODE, …) appear *in the same "
        "comment*. Labels are read from the placeholders (e.g. `[NAME]`, "
        "`[LOCATION_2]`) left in the anonymised text — the more they co-occur, the "
        "more identifying detail that comment carried.\n\n"
        "**How to read it:**  \n"
        "- The diagonal shows how many comments contain each flag at all  \n"
        "- Off-diagonal cells show co-occurrence counts — e.g. cell "
        "(NAME, ORG) = 12 means 12 comments mention both a person name "
        "*and* an organisation  \n"
        "- Bright/hot cells off the diagonal are risk hotspots: those "
        "combinations frequently narrow down authorship to a very small "
        "group\n\n"
        "**Example:** a comment mentioning `NAME + LOCATION + DATE` (a name, a place, "
        "and a date) is far more identifiable than one mentioning only a name."
    )

    cooc = cooccurrence_matrix(comments, stats.redactions_by_label)

    if not cooc.labels:
        st.info("No detection labels found. Run with a detection mode that produces labels.")
    else:
        if cooc.diagonal_fallback:
            st.info(
                "No co-occurrence data from risk flags — "
                "displaying diagonal counts from redactions_by_label instead."
            )
        st.plotly_chart(fig_cooccurrence_heatmap(cooc), use_container_width=True)

        if stats.redactions_by_label:
            st.plotly_chart(
                fig_redactions_by_label(stats.redactions_by_label), use_container_width=True,
            )


with tabs[6]:
    st.subheader("Privacy–Utility Tradeoff")
    st.markdown(
        "Every anonymisation technique sacrifices some information to gain privacy. "
        "This tab makes that tradeoff visible.\n\n"
        "**Radar chart** — compares the four pipeline levels across six dimensions "
        "(qualitative, hand-assigned scores out of 10 for illustration; no level, "
        "including Aggregate, carries a formal anonymity guarantee, and DP covers "
        "only the published counts):\n"
        "- **Privacy** — how strongly individual authorship is protected\n"
        "- **Utility** — how much of the original meaning is preserved\n"
        "- **Anonymity** — indicative strength of protection against re-identification "
        "(not a formal guarantee)\n"
        "- **k-Anon support** — how plausibly the output supports k-anonymity-style "
        "claims (not a formal k-anonymity guarantee)\n"
        "- **LLM independence** — whether the protection requires a language model\n"
        "- **Reversibility risk** — how easy it would be to undo the anonymisation\n\n"
        "**ε sweep** — shows how Laplace and Gaussian noise change as ε increases. "
        "Moving right (higher ε) means less noise, better utility, but weaker privacy. "
        "The two curves diverge because Gaussian requires extra noise to compensate "
        "for the δ failure allowance.\n\n"
        "**Corpus gauges** (bottom) — snapshot of the current run: mean risk score, "
        "fraction of high-risk comments, and redaction rate."
    )

    st.plotly_chart(fig_protection_radar(), use_container_width=True)

    st.markdown("#### Differential-privacy epsilon sweep")
    st.caption(
        "As ε increases, privacy weakens (less noise) but utility improves.  "
        "The curves show normalised utility (1 − noise_std/max_noise_std) and "
        "a heuristic privacy score (1 − ε/10)."
    )

    sens_sweep = st.slider("Sensitivity Δf for sweep", 0.1, 5.0, 1.0, 0.1, key="sweep_sens")
    d_sweep    = st.select_slider(
        "δ for sweep (Gaussian)",
        options=[1e-6, 1e-5, 1e-4, 1e-3],
        value=1e-5,
        key="sweep_delta",
        format_func=lambda x: f"{x:.0e}",
    )

    sweep = utility_curves(
        sens_sweep, d_sweep, np.linspace(EPSILON_MIN, EPSILON_MAX, 300),
    )

    st.plotly_chart(fig_utility_sweep(sweep), use_container_width=True)

    if has_risk:
        st.markdown("#### Corpus privacy profile (from current run)")

        profile = corpus_profile(
            [c.risk for c in comments if c.risk is not None],
            stats.modified_lines, stats.total_lines,
        )
        st.plotly_chart(fig_corpus_gauges(profile), use_container_width=True)

page_license_footer()
