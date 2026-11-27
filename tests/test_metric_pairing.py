from __future__ import annotations

from benchmark import config
from benchmark.metrics.base import (
    PAIRED,
    TRANSFORMED_ONLY,
    BaseMetric,
    MetricResult,
    non_empty_pairs,
    non_empty_texts,
)


class PairedFake(BaseMetric):
    def name(self) -> str:
        return "paired_fake"

    def compute(self, originals: list[str], transformed: list[str]) -> MetricResult:
        return MetricResult(self.name(), float(len(non_empty_pairs(originals, transformed))), "higher_is_better")


class TransformedOnlyFake(PairedFake):
    pairing = TRANSFORMED_ONLY

    def name(self) -> str:
        return "transformed_only_fake"


def test_default_pairing_is_paired() -> None:
    assert BaseMetric.pairing == PAIRED
    assert PairedFake().pairing == PAIRED


def test_paired_metric_accepts_parallel_lists() -> None:
    assert PairedFake().pairing_mismatch(["a", "b"], ["x", "y"]) is None
    assert PairedFake().pairing_mismatch([], []) is None


def test_paired_metric_rejects_unequal_lists_with_reason() -> None:
    reason = PairedFake().pairing_mismatch(["a", "b", "c"], ["summary"])
    assert reason is not None
    assert "1:1" in reason
    assert "3 originals" in reason
    assert "1 transformed" in reason


def test_transformed_only_metric_accepts_any_shape() -> None:
    assert TransformedOnlyFake().pairing_mismatch(["a", "b", "c"], ["summary"]) is None


def test_non_empty_pairs_skips_pairs_blank_on_either_side() -> None:
    assert non_empty_pairs(["a", " ", "c", "d"], ["x", "y", "\n", "w"]) == [("a", "x"), ("d", "w")]


def test_non_empty_texts_skips_blank_texts() -> None:
    assert non_empty_texts(["a", "", "  ", "b"]) == ["a", "b"]


def test_registered_metrics_declare_their_pairing() -> None:
    config._ensure_metric_registry()
    declared = {name: factory.pairing for name, factory in config._METRIC_FACTORIES.items()}
    assert declared["perplexity"] == TRANSFORMED_ONLY
    assert declared["fluency"] == TRANSFORMED_ONLY
    for name in (
        "embedding_distance",
        "semantic_similarity",
        "sentiment_preservation",
        "authorship_resistance",
        "reidentification_attack",
        "bert_score",
    ):
        assert declared[name] == PAIRED, name
