from __future__ import annotations

import ast
from pathlib import Path

import pytest

from benchmark import config
from benchmark.adapters.base import ModelAdapter, ModelInfo
from benchmark.metrics.base import BaseMetric, MetricResult, MetricSuite
from benchmark.metrics.privacy import EmbeddingDistance
from benchmark.metrics.quality import Fluency, Perplexity
from benchmark.metrics.utility import SemanticSimilarity, SentimentPreservation
from benchmark.suite import BenchmarkSuite
from benchmark.tasks.base import BenchmarkTask, TaskResult

BASE_PATH = Path(__file__).resolve().parents[1] / "benchmark" / "metrics" / "base.py"

DEFAULT_CLASSES = [
    EmbeddingDistance,
    SemanticSimilarity,
    SentimentPreservation,
    Perplexity,
    Fluency,
]


class FakeMetric(BaseMetric):
    def name(self) -> str:
        return "fake_length_gap"

    def compute(self, originals: list[str], transformed: list[str]) -> MetricResult:
        gap = sum(abs(len(o) - len(t)) for o, t in zip(originals, transformed, strict=True))
        return MetricResult(name=self.name(), value=float(gap), direction="lower_is_better")


class FakeAdapter(ModelAdapter):
    def info(self) -> ModelInfo:
        return ModelInfo(name="fake-model", backend="fake")

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        return ""


class DropLastCharTask(BenchmarkTask):
    def name(self) -> str:
        return "drop_last_char"

    def run(self, adapter: ModelAdapter, texts: list[str]) -> TaskResult:
        return TaskResult(
            task_name=self.name(),
            model_name=adapter.info().name,
            originals=list(texts),
            transformed=[t[:-1] for t in texts],
        )


def test_base_module_imports_nothing_local() -> None:
    tree = ast.parse(BASE_PATH.read_text(encoding="utf-8"))
    allowed_roots = {"__future__", "abc", "dataclasses", "typing"}
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"relative import in base.py: from {'.' * node.level}{node.module}"
            imported.add(node.module or "")
        elif isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
    roots = {name.split(".")[0] for name in imported}
    assert roots <= allowed_roots, f"base.py imports beyond stdlib: {sorted(roots - allowed_roots)}"


def test_default_metric_set_is_declared_in_config_as_data() -> None:
    assert config.DEFAULT_METRICS == (
        "embedding_distance",
        "semantic_similarity",
        "sentiment_preservation",
        "perplexity",
        "fluency",
    )
    config._ensure_metric_registry()
    assert all(name in config._METRIC_FACTORIES for name in config.DEFAULT_METRICS)


def test_default_metric_suite_is_built_from_the_default_set() -> None:
    suite = config.default_metric_suite()
    assert [type(m) for m in suite.metrics] == DEFAULT_CLASSES


def test_build_metrics_without_section_uses_default_set() -> None:
    suite = config.build_metrics({})
    assert [type(m) for m in suite.metrics] == DEFAULT_CLASSES


def test_registry_feeds_suite_with_fake_metric(monkeypatch: pytest.MonkeyPatch) -> None:
    config._ensure_metric_registry()
    monkeypatch.setitem(config._METRIC_FACTORIES, "fake_length_gap", FakeMetric)

    suite = config.build_metrics({"metrics": ["fake_length_gap"]})
    results = suite.evaluate(["abc", "defg"], ["ab", "def"])

    assert [(r.name, r.value) for r in results] == [("fake_length_gap", 2.0)]


def test_unknown_metric_name_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown metric 'no_such_metric'"):
        config.build_metrics({"metrics": ["no_such_metric"]})


def test_benchmark_run_evaluates_with_supplied_suite() -> None:
    suite = BenchmarkSuite(
        models=[FakeAdapter()],
        tasks=[DropLastCharTask()],
        metrics=MetricSuite([FakeMetric()]),
        corpus=["abc", "defg"],
    )
    run = suite.run(warmup=False)

    assert len(run.results) == 1
    result = run.results[0]
    assert result.model_name == "fake-model"
    assert result.task_name == "drop_last_char"
    assert [(m.name, m.value) for m in result.metrics] == [("fake_length_gap", 2.0)]


def test_benchmark_suite_defaults_to_config_default_set() -> None:
    suite = BenchmarkSuite(models=[], tasks=[], corpus=[])
    assert [type(m) for m in suite._metrics.metrics] == DEFAULT_CLASSES
