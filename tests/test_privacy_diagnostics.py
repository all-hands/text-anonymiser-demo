from __future__ import annotations

import pytest

from anonymizer.quasi_identifiers import (
    RISK_TIER_ORDER,
    earth_movers_distance,
    group_into_equivalence_classes,
    normalized_distribution,
    qi_class_key,
    risk_tier,
)

TIERS = ["low", "medium", "high"]


def dist(**kwargs: float) -> dict[str, float]:
    return dict(kwargs)


def test_emd_identical_distributions_is_zero():
    p = dist(low=0.2, medium=0.5, high=0.3)
    assert earth_movers_distance(p, p, TIERS) == 0.0


def test_emd_opposite_extremes_is_max_possible():
    p = dist(low=1.0)
    q = dist(high=1.0)
    assert earth_movers_distance(p, q, TIERS) == pytest.approx(2 / 3)


def test_emd_one_unit_moved_one_category_costs_one_over_m():
    p = dist(low=1.0)
    q = dist(medium=1.0)
    assert earth_movers_distance(p, q, TIERS) == pytest.approx(1 / 3)


def test_emd_half_mass_one_step():
    p = dist(low=0.5, high=0.5)
    q = dist(low=0.5, medium=0.5)
    assert earth_movers_distance(p, q, TIERS) == pytest.approx(0.5 / 3)


def test_emd_is_symmetric():
    p = dist(low=0.6, medium=0.1, high=0.3)
    q = dist(low=0.1, medium=0.7, high=0.2)
    assert earth_movers_distance(p, q, TIERS) == pytest.approx(
        earth_movers_distance(q, p, TIERS)
    )


def test_emd_missing_categories_count_as_zero():
    p = dist(low=0.25, medium=0.5, high=0.25)
    q = dist(high=1.0)
    expected = (abs(0.25 - 0.0) + abs(0.75 - 0.0)) / 3
    assert earth_movers_distance(p, q, TIERS) == pytest.approx(expected)


def test_emd_max_with_four_tiers_including_unknown():
    p = dist(low=1.0)
    q = dist(unknown=1.0)
    assert earth_movers_distance(p, q, RISK_TIER_ORDER) == pytest.approx(0.75)


def test_emd_rejects_bad_inputs():
    p = dist(low=1.0)
    with pytest.raises(ValueError, match="non-empty"):
        earth_movers_distance(p, p, [])
    with pytest.raises(ValueError, match="unique"):
        earth_movers_distance(p, p, ["low", "low"])
    with pytest.raises(ValueError, match="outside the category order"):
        earth_movers_distance(dist(severe=1.0), p, TIERS)
    with pytest.raises(ValueError, match="outside the category order"):
        earth_movers_distance(p, {"TIERS": 1.0}, TIERS)
    with pytest.raises(ValueError, match="negative"):
        earth_movers_distance({"low": -1.0}, p, TIERS)


def test_normalized_distribution_proportions_and_zero_fill():
    d = normalized_distribution(
        ["low", "low", "high", "high", "high", "high"], TIERS
    )
    assert d == {"low": 2 / 6, "medium": 0.0, "high": 4 / 6}


def test_normalized_distribution_follows_category_order():
    d = normalized_distribution(["high", "low"], TIERS)
    assert list(d) == TIERS


def test_normalized_distribution_rejects_bad_inputs():
    with pytest.raises(ValueError, match="non-empty"):
        normalized_distribution([], TIERS)
    with pytest.raises(ValueError, match="unique"):
        normalized_distribution(["low"], ["low", "low"])
    with pytest.raises(ValueError, match="not in categories"):
        normalized_distribution(["severe"], TIERS)
    with pytest.raises(ValueError, match="non-empty"):
        normalized_distribution(["low"], [])


def test_class_key_is_flag_order_insensitive():
    assert qi_class_key(["B", "A"], "Long") == (("A", "B"), "Long")


def test_class_key_collapses_duplicate_flags():
    assert qi_class_key(["A", "A", "B"], "Long") == (("A", "B"), "Long")


def test_class_key_empty_flags_marker():
    assert qi_class_key([], "Short (<60)") == (("none",), "Short (<60)")


def test_grouping_collects_values_per_class_in_input_order():
    grouped = group_into_equivalence_classes(
        [
            (["A"], "Long", 1),
            (["B"], "Long", 2),
            (["A"], "Long", 3),
            ([], "Short (<60)", 4),
            (["A", "B"], "Long", 5),
        ]
    )
    assert grouped == {
        (("A",), "Long"): [1, 3],
        (("B",), "Long"): [2],
        (("none",), "Short (<60)"): [4],
        (("A", "B"), "Long"): [5],
    }


def test_grouping_deduplicates_the_three_page_uses():
    recs = [
        (["A"], "Long", 1, "low"),
        (["A"], "Long", 2, "high"),
        ([], "Short (<60)", 3, "low"),
    ]
    by_line = group_into_equivalence_classes(
        (flags, bucket, line) for flags, bucket, line, _ in recs
    )
    by_tier = group_into_equivalence_classes(
        (flags, bucket, tier) for flags, bucket, _, tier in recs
    )
    assert set(by_line) == set(by_tier)
    assert by_line[(("A",), "Long")] == [1, 2]
    assert by_tier[(("A",), "Long")] == ["low", "high"]


@pytest.mark.parametrize(
    ("score", "tier"),
    [
        (0.0, "low"),
        (0.39, "low"),
        (0.4, "medium"),
        (0.69, "medium"),
        (0.7, "high"),
        (1.0, "high"),
        (None, "unknown"),
    ],
)
def test_risk_tier_boundaries(score, tier):
    assert risk_tier(score) == tier


def test_risk_tier_order_places_unknown_last():
    assert RISK_TIER_ORDER == ("low", "medium", "high", "unknown")


def test_page_composition_representative_group_closer_than_skewed_group():
    global_tiers = ["low", "low", "high", "high", "high", "high"]
    classes = {
        (("none",), "Long"): ["low", "high"],
        (("A",), "Long"): ["high", "high", "high", "high"],
    }
    g = normalized_distribution(global_tiers, TIERS)
    per_class = {
        key: earth_movers_distance(normalized_distribution(tiers, TIERS), g, TIERS)
        for key, tiers in classes.items()
    }
    assert 0.0 < per_class[(("none",), "Long")] < per_class[(("A",), "Long")]
    assert earth_movers_distance(g, g, TIERS) == 0.0
