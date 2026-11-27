from __future__ import annotations

from benchmark.adapters.base import ModelAdapter, ModelInfo
from benchmark.metrics.base import (
    TRANSFORMED_ONLY,
    BaseMetric,
    MetricResult,
    MetricSuite,
)
from benchmark.suite import BenchmarkSuite
from benchmark.tasks.base import BenchmarkTask, TaskResult


class CountingPaired(BaseMetric):
    def __init__(self) -> None:
        self.calls = 0

    def name(self) -> str:
        return "counting_paired"

    def compute(self, originals: list[str], transformed: list[str]) -> MetricResult:
        self.calls += 1
        return MetricResult(self.name(), float(len(transformed)), "higher_is_better")


class CountingTransformedOnly(CountingPaired):
    pairing = TRANSFORMED_ONLY

    def name(self) -> str:
        return "counting_transformed_only"


class FakeAdapter(ModelAdapter):
    def info(self) -> ModelInfo:
        return ModelInfo(name="fake-model", backend="fake")

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        return ""


class OneOutputTask(BenchmarkTask):
    def name(self) -> str:
        return "one_output"

    def run(self, adapter: ModelAdapter, texts: list[str]) -> TaskResult:
        return TaskResult(
            task_name=self.name(),
            model_name=adapter.info().name,
            originals=list(texts),
            transformed=["one summary of everything"],
            metadata={"n_comments": len(texts)},
        )


class EchoTask(BenchmarkTask):
    def name(self) -> str:
        return "echo"

    def run(self, adapter: ModelAdapter, texts: list[str]) -> TaskResult:
        return TaskResult(
            task_name=self.name(),
            model_name=adapter.info().name,
            originals=list(texts),
            transformed=list(texts),
        )


def _run(task: BenchmarkTask, *metrics: BaseMetric):
    suite = BenchmarkSuite(
        models=[FakeAdapter()],
        tasks=[task],
        metrics=MetricSuite(list(metrics)),
        corpus=["a", "b", "c"],
    )
    return suite.run(warmup=False).results[0]


def test_paired_metric_is_skipped_on_n_to_one_output_with_reason() -> None:
    paired, solo = CountingPaired(), CountingTransformedOnly()
    result = _run(OneOutputTask(), paired, solo)

    assert paired.calls == 0
    assert solo.calls == 1
    assert [m.name for m in result.metrics] == ["counting_transformed_only"]
    skipped = result.metadata["skipped_metrics"]
    assert set(skipped) == {"counting_paired"}
    assert "3 originals vs 1 transformed" in skipped["counting_paired"]
    assert result.metadata["n_comments"] == 3


def test_one_to_one_task_runs_every_metric_and_records_no_skips() -> None:
    paired, solo = CountingPaired(), CountingTransformedOnly()
    result = _run(EchoTask(), paired, solo)

    assert (paired.calls, solo.calls) == (1, 1)
    assert [m.name for m in result.metrics] == ["counting_paired", "counting_transformed_only"]
    assert "skipped_metrics" not in result.metadata


def test_skip_does_not_mutate_the_task_metadata() -> None:
    tr = OneOutputTask().run(FakeAdapter(), ["a", "b"])
    suite = BenchmarkSuite(models=[], tasks=[], metrics=MetricSuite([CountingPaired()]))
    results, skipped = suite._evaluate(tr)
    assert results == []
    assert "counting_paired" in skipped
    assert "skipped_metrics" not in tr.metadata
