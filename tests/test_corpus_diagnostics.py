from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from anonymizer import diagnostics as d
from anonymizer import dp_illustration as dp
from anonymizer.quasi_identifiers import RISK_HIGH, RISK_MEDIUM, RISK_TIER_ORDER

REPO_ROOT = Path(__file__).resolve().parent.parent

SHORT = "x" * 10
MEDIUM = "x" * 100
VERY_LONG = "x" * 400


def comment(line, raw=SHORT, risk=None, flags=(), anon=None) -> d.CorpusComment:
    return d.CorpusComment(
        line=line, raw=raw, anon=raw if anon is None else anon,
        risk=risk, flags=tuple(flags),
    )


def group(name: str, size: int) -> d.HeuristicGroup:
    comments = tuple(comment(i + 1) for i in range(size))
    return d.HeuristicGroup(flags=(name,), length_bucket="Short (<60)", comments=comments)


def test_text_length_bucket_boundaries() -> None:
    assert d.text_length_bucket("x" * 59) == "Short (<60)"
    assert d.text_length_bucket("x" * 60) == "Medium (60–150)"
    assert d.text_length_bucket("x" * 149) == "Medium (60–150)"
    assert d.text_length_bucket("x" * 150) == "Long (150–300)"
    assert d.text_length_bucket("x" * 299) == "Long (150–300)"
    assert d.text_length_bucket("x" * 300) == "Very long (300+)"


def test_detector_labels_come_from_placeholders_and_flags_within_the_label_set() -> None:
    c = comment(1, anon="[NAME] lives in [LOCATION_2] and [FOO] at [ORG]",
                flags=("Phone", "not a label"))
    assert c.detector_labels() == frozenset({"NAME", "LOCATION", "ORG", "PHONE"})


def test_comments_from_aggregate_maps_indices_to_one_based_lines() -> None:
    raw = "first\n\nthird\nfourth"
    got = d.comments_from_aggregate(raw, [0, 2, 9], ["A [NAME]", "B", "Z"])
    assert [(c.line, c.raw, c.anon) for c in got] == [
        (1, "first", "A [NAME]"),
        (3, "third", "B"),
    ]
    assert all(c.risk is None and c.flags == () for c in got)


def test_comments_from_records_reads_the_run_records() -> None:
    raw = "one\n\nthree"
    records = [SimpleNamespace(line_number=3, anonymized="[NAME] x",
                               risk_score=0.5, risk_flags=["Uniqueness claim"])]
    (got,) = d.comments_from_records(raw, records)
    assert got == d.CorpusComment(
        line=3, raw="three", anon="[NAME] x", risk=0.5,
        flags=("Uniqueness claim",),
    )


def test_has_risk_scores() -> None:
    assert not d.has_risk_scores([comment(1), comment(2)])
    assert d.has_risk_scores([comment(1), comment(2, risk=0.0)])


def test_heuristic_groups_key_on_flag_set_and_length_bucket() -> None:
    comments = [
        comment(1, SHORT, flags=("A", "B")),
        comment(2, SHORT, flags=("B", "A")),
        comment(3, SHORT, flags=("A",)),
        comment(4, SHORT, flags=()),
        comment(5, MEDIUM, flags=("A", "B")),
    ]
    groups = d.heuristic_groups(comments)
    assert [g.key for g in groups] == [
        (("A", "B"), "Short (<60)"),
        (("A",), "Short (<60)"),
        (("none",), "Short (<60)"),
        (("A", "B"), "Medium (60–150)"),
    ]
    assert [g.size for g in groups] == [2, 1, 1, 1]
    assert groups[0].lines == (1, 2)


def test_smallest_and_largest_groups_are_stable() -> None:
    groups = [group("a", 3), group("b", 1), group("c", 3), group("d", 2)]
    assert [g.flags for g in d.largest_groups(groups, 2)] == [("a",), ("c",)]
    assert [g.size for g in d.smallest_groups(groups, 2)] == [1, 2]


def test_group_tier_counts_are_zero_filled_in_tier_order() -> None:
    g = d.HeuristicGroup(
        flags=("A",), length_bucket="Short (<60)",
        comments=(comment(1, risk=0.1), comment(2, risk=0.1), comment(3)),
    )
    counts = g.tier_counts()
    assert list(counts) == list(RISK_TIER_ORDER)
    assert counts == {"low": 2, "medium": 0, "high": 0, "unknown": 1}
    assert g.distinct_tiers == 2


def test_k_anonymity_stats() -> None:
    groups = [group("a", 1), group("b", 1), group("c", 2), group("d", 5)]
    k = d.k_anonymity_stats(groups)
    assert k.group_sizes == (1, 1, 2, 5)
    assert k.group_count == 4
    assert k.k_min == 1
    assert k.k_median == pytest.approx(1.5)
    assert k.singleton_count == 2
    assert k.satisfies(1) and not k.satisfies(2)


def test_k_anonymity_median_of_odd_count_and_empty_input() -> None:
    assert d.k_anonymity_stats([group("a", 1), group("b", 2), group("c", 9)]).k_median == 2.0
    empty = d.k_anonymity_stats([])
    assert (empty.group_count, empty.k_min, empty.k_median, empty.singleton_count) == (0, 0, 0.0, 0)


def test_l_diversity_counts_distinct_tiers_per_group() -> None:
    spread = d.HeuristicGroup(
        flags=("A",), length_bucket="Short (<60)",
        comments=(comment(1, risk=0.1), comment(2, risk=0.5), comment(3, risk=0.9)),
    )
    uniform = d.HeuristicGroup(
        flags=("B",), length_bucket="Short (<60)",
        comments=(comment(4, risk=0.1), comment(5, risk=0.1)),
    )
    unscored = d.HeuristicGroup(
        flags=("C",), length_bucket="Short (<60)", comments=(comment(6),),
    )
    l = d.l_diversity_stats([spread, uniform, unscored])
    assert l.distinct_per_group == (3, 1, 1)
    assert l.l_min == 1
    assert l.counts == {1: 2, 3: 1}
    assert l.meeting(2) == 1
    assert l.violating(2) == 2
    assert l.satisfies(1) and not l.satisfies(2)


def test_t_closeness_matches_hand_worked_emd() -> None:
    comments = [comment(1, risk=0.1), comment(2, risk=0.1),
                comment(3, risk=0.1), comment(4, risk=0.9)]
    groups = [
        d.HeuristicGroup(("A",), "Short (<60)", tuple(comments[:3])),
        d.HeuristicGroup(("B",), "Short (<60)", tuple(comments[3:])),
    ]
    tc = d.t_closeness_stats(comments, groups)
    assert tc.global_distribution == {"low": 0.75, "medium": 0.0, "high": 0.25, "unknown": 0.0}
    assert tc.group_emd == pytest.approx((0.125, 0.375))
    assert tc.max_emd == pytest.approx(0.375)
    assert tc.mean_emd == pytest.approx(0.25)
    assert tc.satisfies(0.375) and not tc.satisfies(0.2)
    assert tc.violating(0.2) == 1


def test_t_closeness_empty_groups_are_zero() -> None:
    tc = d.t_closeness_stats([comment(1, risk=0.1)], [])
    assert tc.group_emd == ()
    assert (tc.max_emd, tc.mean_emd) == (0.0, 0.0)


def _risk_fixture() -> list[d.CorpusComment]:
    return [
        comment(1, SHORT, risk=0.1),
        comment(2, MEDIUM, risk=0.5),
        comment(3, SHORT, risk=0.7),
        comment(4, SHORT, risk=None),
        comment(5, SHORT, risk=0.9),
        comment(6, VERY_LONG, risk=0.4),
    ]


def test_reid_risk_summary_aggregates_scored_comments() -> None:
    r = d.reid_risk_summary(_risk_fixture(), top=2)
    assert r.scores == (0.1, 0.5, 0.7, 0.9, 0.4)
    assert r.scored_count == 5
    assert r.mean == pytest.approx(0.52)
    assert r.high_count == 2
    assert r.medium_count == 2
    assert r.sorted_scores == (0.1, 0.4, 0.5, 0.7, 0.9)
    assert r.cdf == pytest.approx((0.2, 0.4, 0.6, 0.8, 1.0))
    assert list(r.scores_by_length) == ["Medium (60–150)", "Short (<60)", "Very long (300+)"]
    assert r.scores_by_length["Short (<60)"] == (0.1, 0.7, 0.9)
    assert r.scores_by_length["Medium (60–150)"] == (0.5,)
    assert [c.line for c in r.top_comments] == [5, 3]


def test_reid_risk_band_boundaries_are_inclusive_at_the_lower_bound() -> None:
    r = d.reid_risk_summary([comment(1, risk=RISK_MEDIUM), comment(2, risk=RISK_HIGH)])
    assert (r.medium_count, r.high_count) == (1, 1)


def test_reid_risk_summary_of_nothing_is_empty() -> None:
    r = d.reid_risk_summary([comment(1), comment(2)])
    assert r.scores == () and r.cdf == () and r.top_comments == ()
    assert (r.mean, r.high_count, r.medium_count) == (0.0, 0, 0)


def test_corpus_profile_gauges() -> None:
    p = d.corpus_profile([0.2, 0.8, 0.9, 0.5], modified_lines=3, total_lines=4)
    assert p.mean_risk == pytest.approx(0.6)
    assert p.high_risk_fraction == pytest.approx(0.5)
    assert p.redaction_rate == pytest.approx(0.75)


def test_corpus_profile_has_no_division_by_zero() -> None:
    p = d.corpus_profile([], modified_lines=0, total_lines=0)
    assert (p.mean_risk, p.high_risk_fraction, p.redaction_rate) == (0.0, 0.0, 0.0)


def test_cooccurrence_counts_label_pairs_symmetrically() -> None:
    comments = [
        comment(1, anon="[NAME] at [ORG]", flags=("Phone",)),
        comment(2, anon="[NAME] again"),
        comment(3, anon="nothing to see"),
    ]
    m = d.cooccurrence_matrix(comments, {"NAME": 9})
    assert m.labels == ("NAME", "ORG", "PHONE")
    assert m.counts == ((2, 1, 1), (1, 1, 1), (1, 1, 1))
    assert m.diagonal_fallback is False


def test_cooccurrence_falls_back_to_redaction_counts_on_the_diagonal() -> None:
    m = d.cooccurrence_matrix([comment(1, anon="no labels here")], {"NAME": 3, "ORG": 0})
    assert m.labels == ("NAME", "ORG")
    assert m.counts == ((3, 0), (0, 0))
    assert m.diagonal_fallback is True


def test_cooccurrence_with_no_labels_at_all_is_empty() -> None:
    m = d.cooccurrence_matrix([comment(1, anon="plain")], {})
    assert (m.labels, m.counts, m.diagonal_fallback) == ((), (), False)


def test_noise_scales_use_the_textbook_formulas() -> None:
    s = dp.noise_scales(2.0, 0.5, 1e-5)
    assert s.laplace_scale == pytest.approx(4.0)
    assert s.gaussian_sigma == pytest.approx(
        4.0 * math.sqrt(2 * math.log(1.25 / 1e-5)), rel=1e-15
    )


def test_noise_scales_clamp_a_zero_delta() -> None:
    s = dp.noise_scales(1.0, 1.0, 0.0)
    assert s.gaussian_sigma == pytest.approx(math.sqrt(2 * math.log(1.25 / 1e-10)), rel=1e-15)


def test_draw_noise_keeps_the_generator_order_the_page_always_used() -> None:
    scales = dp.noise_scales(1.0, 2.0, 1e-5)
    draws = dp.draw_noise(scales, num_samples=5, count_draws=3)
    rng = np.random.default_rng(42)
    np.testing.assert_array_equal(draws.laplace, rng.laplace(0, scales.laplace_scale, 5))
    np.testing.assert_array_equal(draws.gaussian, rng.normal(0, scales.gaussian_sigma, 5))
    np.testing.assert_array_equal(draws.laplace_count, rng.laplace(0, scales.laplace_scale, 3))
    np.testing.assert_array_equal(draws.gaussian_count, rng.normal(0, scales.gaussian_sigma, 3))


def test_draw_noise_is_deterministic_for_a_seed() -> None:
    scales = dp.noise_scales(1.0, 1.0, 1e-5)
    a = dp.draw_noise(scales, 10, 10)
    b = dp.draw_noise(scales, 10, 10)
    np.testing.assert_array_equal(a.laplace, b.laplace)
    assert dp.DP_SAMPLE_SEED == 42


def test_simulate_counts_adds_the_true_count_and_reports_mae() -> None:
    draws = dp.NoiseDraws(
        laplace=np.zeros(2),
        gaussian=np.zeros(2),
        laplace_count=np.array([1.0, -2.0]),
        gaussian_count=np.array([0.5, 0.5]),
    )
    sim = dp.simulate_counts(draws, true_count=10)
    np.testing.assert_array_equal(sim.laplace, [11.0, 8.0])
    np.testing.assert_array_equal(sim.gaussian, [10.5, 10.5])
    assert sim.laplace_mae == pytest.approx(1.5)
    assert sim.gaussian_mae == pytest.approx(0.5)


def test_utility_curves_normalise_against_their_maximum() -> None:
    eps = np.array([0.5, 1.0, 2.0])
    curves = dp.utility_curves(1.0, 1e-5, eps)
    np.testing.assert_allclose(curves.laplace_std, [2.0, 1.0, 0.5])
    np.testing.assert_allclose(curves.laplace_utility, [0.0, 0.5, 0.75])
    np.testing.assert_allclose(curves.gaussian_utility, curves.laplace_utility)
    expected_sigma = (1.0 / eps) * np.sqrt(2 * np.log(1.25 / 1e-5))
    np.testing.assert_allclose(curves.gaussian_std, expected_sigma)
    np.testing.assert_allclose(curves.privacy_score, [0.75, 0.5, 0.0])


def test_balance_epsilon_is_where_privacy_meets_laplace_utility() -> None:
    curves = dp.utility_curves(1.0, 1e-5, np.array([0.5, 1.0, 2.0]))
    assert curves.balance_epsilon == pytest.approx(1.0)


def test_radar_scores_are_the_reviewed_values() -> None:
    assert list(d.PROTECTION_LEVEL_RADAR) == ["Redact", "Flag", "Paraphrase", "Aggregate"]
    assert d.PROTECTION_LEVEL_RADAR == {
        "Redact": {"Privacy": 3, "Utility": 9, "Anonymity": 2, "k-Anon support": 4,
                   "LLM independence": 10, "Reversibility risk": 7},
        "Flag": {"Privacy": 5, "Utility": 8, "Anonymity": 3, "k-Anon support": 5,
                 "LLM independence": 7, "Reversibility risk": 6},
        "Paraphrase": {"Privacy": 8, "Utility": 7, "Anonymity": 7, "k-Anon support": 7,
                       "LLM independence": 2, "Reversibility risk": 3},
        "Aggregate": {"Privacy": 10, "Utility": 4, "Anonymity": 8, "k-Anon support": 8,
                      "LLM independence": 1, "Reversibility risk": 1},
    }


def test_diagnostics_module_imports_no_streamlit_or_plotly() -> None:
    code = (
        "import sys, anonymizer.diagnostics; "
        "bad = [m for m in ('streamlit', 'plotly') if m in sys.modules]; "
        "sys.exit(1 if bad else 0)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr
