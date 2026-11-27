from __future__ import annotations

import json
import math
import statistics

import pytest

from anonymizer.aggregator import AggregationResult, Aggregator, ThemeSummary
from anonymizer.dp import DPConfig
from anonymizer.llm.base import BaseLLMBackend


class _FakeLLM(BaseLLMBackend):
    def __init__(self, reply: str = "ok") -> None:
        self.reply = reply

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        return self.reply


def _apply(
    agg: Aggregator,
    themes: list[ThemeSummary],
    n_comments: int | None = None,
) -> list[ThemeSummary]:
    if n_comments is None:
        n_comments = max((i for t in themes for i in t.source_indices), default=0)
    result = AggregationResult(
        themes=tuple(themes),
        comments=tuple(f"comment {i}" for i in range(1, n_comments + 1)),
        positions=tuple(range(n_comments)),
        theme_positions=tuple(() for _ in themes),
    )
    return list(agg.apply_dp(result).themes)


def _theme(indices: tuple[int, ...], comment_count: int = 99) -> ThemeSummary:
    return ThemeSummary(
        theme="Theme",
        summary="Summary text.",
        comment_count=comment_count,
        sentiment="neutral",
        source_indices=indices,
    )


def test_count_noise_unbiased_and_geometric_scale() -> None:
    dp = DPConfig(epsilon=1.0, seed=42)
    n = 20000
    draws = [dp.add_noise_to_count(1000) - 1000 for _ in range(n)]

    mean = statistics.fmean(draws)
    std = statistics.pstdev(draws)
    assert 0.9 < std < 1.9
    assert abs(mean) < 5 * std / math.sqrt(n)


def test_count_noise_scale_inversely_proportional_to_epsilon() -> None:
    dp_a = DPConfig(epsilon=1.0, seed=42)
    dp_b = DPConfig(epsilon=0.5, seed=42)
    n = 20000
    std_a = statistics.pstdev([dp_a.add_noise_to_count(1000) for _ in range(n)])
    std_b = statistics.pstdev([dp_b.add_noise_to_count(1000) for _ in range(n)])
    assert 1.6 < std_b / std_a < 2.4


def test_count_noise_is_integer_and_clamped_non_negative() -> None:
    dp = DPConfig(epsilon=0.2, seed=7)
    for _ in range(200):
        noisy = dp.add_noise_to_count(0)
        assert isinstance(noisy, int)
        assert noisy >= 0


def test_count_mechanism_is_diffprivlib_geometric() -> None:
    from diffprivlib.mechanisms import Geometric

    assert isinstance(DPConfig(epsilon=1.0, seed=0)._count_mechanism(), Geometric)


def test_non_integer_count_sensitivity_is_rejected() -> None:
    dp = DPConfig(epsilon=1.0, sensitivity=1.5, seed=0)
    with pytest.raises(ValueError, match="integer-valued"):
        dp.add_noise_to_count(3)


def test_same_seed_reproduces_same_noise() -> None:
    a = DPConfig(epsilon=1.0, seed=123)
    b = DPConfig(epsilon=1.0, seed=123)
    assert [a.add_noise_to_count(7) for _ in range(5)] == [
        b.add_noise_to_count(7) for _ in range(5)
    ]


def test_fraction_noise_calibrated_to_denominator() -> None:
    dp = DPConfig(epsilon=1.0, mechanism="laplace", seed=7)
    n = 20000
    draws = [dp.add_noise_to_fraction(0.5, denominator=100) for _ in range(n)]

    expected_std = 0.01 * math.sqrt(2)
    std = statistics.pstdev(draws)
    assert 0.5 * expected_std < std < 2.0 * expected_std
    assert all(0.0 <= v <= 1.0 for v in draws)
    assert abs(statistics.fmean(draws) - 0.5) < 5 * std / math.sqrt(n)


def test_fraction_gaussian_analytic_runs_and_is_calibrated_at_high_epsilon() -> None:
    dp = DPConfig(epsilon=8.0, delta=1e-5, mechanism="gaussian", seed=3)
    n = 20000
    draws = [dp.add_noise_to_fraction(0.5, denominator=100) for _ in range(n)]

    std = statistics.pstdev(draws)
    assert 0.002 < std < 0.03
    assert all(0.0 <= v <= 1.0 for v in draws)
    assert abs(statistics.fmean(draws) - 0.5) < 5 * std / math.sqrt(n)


def test_fraction_rejects_bad_denominator() -> None:
    dp = DPConfig(epsilon=1.0, seed=0)
    with pytest.raises(ValueError, match="denominator"):
        dp.add_noise_to_fraction(0.5, denominator=0)


def test_suppression_uses_noised_count_not_true_count() -> None:
    true_count = 4
    dp = Aggregator(llm=_FakeLLM(), dp=DPConfig(epsilon=1.0, min_group_size=4, seed=1))
    oracle = DPConfig(epsilon=1.0, seed=1)
    noise = oracle.add_noise_to_count(1000) - 1000
    assert noise < 0, "chosen seed must draw negative noise to distinguish"

    (result,) = _apply(dp, [_theme(tuple(range(1, true_count + 1)))])
    assert result.suppressed is (true_count + noise < 4)
    assert result.suppressed is True


def test_positive_noise_can_publish_below_threshold_theme() -> None:
    dp = Aggregator(
        llm=_FakeLLM(),
        dp=DPConfig(epsilon=1.0, min_group_size=3, seed=0),
    )
    (result,) = _apply(dp, [_theme((1,))])

    assert result.suppressed is False
    assert result.noisy is True
    assert result.comment_count == 3


def test_should_suppress_documents_noised_count_contract() -> None:
    dp = DPConfig(epsilon=1.0, min_group_size=3, seed=0)
    assert dp.should_suppress(2) is True
    assert dp.should_suppress(3) is False


def test_count_comes_from_source_indices_not_self_reported_count() -> None:
    dp = DPConfig(epsilon=50.0, min_group_size=1, seed=0)
    agg = Aggregator(llm=_FakeLLM(), dp=dp)
    ts = _theme((1, 2, 3, 4, 5), comment_count=99)

    (result,) = _apply(agg, [ts], n_comments=30)

    assert result.comment_count == 5
    assert result.noisy is True


def test_count_deduplicates_and_drops_out_of_range_indices() -> None:
    dp = DPConfig(epsilon=50.0, min_group_size=1, seed=0)
    agg = Aggregator(llm=_FakeLLM(), dp=dp)
    ts = _theme((1, 1, 2, 99), comment_count=40)

    (result,) = _apply(agg, [ts], n_comments=5)

    assert result.comment_count == 2


def test_theme_without_indices_is_suppressed_fail_closed() -> None:
    dp = DPConfig(epsilon=50.0, min_group_size=1, seed=0)
    agg = Aggregator(llm=_FakeLLM(), dp=dp)

    (result,) = _apply(agg, [_theme((), comment_count=12)])

    assert result.suppressed is True
    assert result.comment_count == 0


def test_aggregate_end_to_end_counts_from_indices() -> None:
    reply = json.dumps({"themes": [
        {
            "name": "Assessment",
            "summary": "Students asked for clearer rubrics.",
            "comment_count": 42,
            "source_indices": [1, 2, 3],
        }
    ]})
    agg = Aggregator(
        llm=_FakeLLM(reply),
        dp=DPConfig(epsilon=50.0, min_group_size=1, seed=0),
    )
    summaries, filtered = agg.aggregate(
        ["no rubrics at all", "rubrics please", "when will we get rubrics"]
    )

    assert len(filtered) == 3
    assert summaries[0].noisy is True
    assert summaries[0].comment_count == 3


def test_accountant_spends_per_count_and_fails_closed() -> None:
    from diffprivlib.accountant import BudgetError

    dp = DPConfig(epsilon=1.0, seed=0)
    acc = dp.make_accountant(3)
    for _ in range(3):
        dp.add_noise_to_count(5, accountant=acc)
    assert acc.total()[0] == pytest.approx(3.0)

    with pytest.raises(BudgetError):
        dp.add_noise_to_count(5, accountant=acc)


def test_accountant_fractional_epsilon_composition() -> None:
    dp = DPConfig(epsilon=0.1, seed=0)
    acc = dp.make_accountant(9)
    for _ in range(9):
        dp.add_noise_to_count(5, accountant=acc)
    assert acc.total()[0] == pytest.approx(0.9)


def test_gaussian_fraction_release_spends_delta() -> None:
    dp = DPConfig(epsilon=2.0, delta=1e-5, mechanism="gaussian", seed=0)
    acc = dp.make_accountant(2)
    dp.add_noise_to_fraction(0.5, denominator=10, accountant=acc)

    assert acc.total()[0] == pytest.approx(2.0)
    assert acc.total()[1] == pytest.approx(1e-5)


def test_apply_dp_accounts_every_theme_in_one_run() -> None:
    dp = DPConfig(epsilon=0.5, seed=0)
    agg = Aggregator(llm=_FakeLLM(), dp=dp)
    themes = [_theme((1, 2, 3), comment_count=3), _theme((4, 5), comment_count=2)]

    results = _apply(agg, themes, n_comments=5)

    assert agg.last_budget_accountant is not None
    assert agg.last_budget_accountant.total()[0] == pytest.approx(1.0)
    assert all(r.noisy is True for r in results)


def test_apply_dp_clears_caller_positions_of_suppressed_theme() -> None:
    agg = Aggregator(llm=_FakeLLM(), dp=DPConfig(epsilon=50.0, min_group_size=3, seed=0))
    result = AggregationResult(
        themes=(_theme((1, 2, 3, 4, 5), comment_count=5), _theme((6,), comment_count=1)),
        comments=tuple(f"comment {i}" for i in range(1, 7)),
        positions=(0, 1, 2, 3, 4, 5),
        theme_positions=((0, 1, 2, 3, 4), (5,)),
    )

    out = agg.apply_dp(result)

    assert [t.suppressed for t in out.themes] == [False, True]
    assert out.theme_positions == ((0, 1, 2, 3, 4), ())
    assert out.comments == result.comments
    assert out.positions == result.positions


def test_apply_dp_is_identity_without_dp_config() -> None:
    agg = Aggregator(llm=_FakeLLM())
    result = AggregationResult(
        themes=(_theme((1, 2), comment_count=2),),
        comments=("a", "b"),
        positions=(0, 1),
        theme_positions=((0, 1),),
    )

    assert agg.apply_dp(result) is result
