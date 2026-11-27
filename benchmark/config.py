from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from benchmark.adapters.base import ModelAdapter
from benchmark.metrics.base import MetricSuite
from benchmark.tasks.base import BenchmarkTask

_ADAPTER_FACTORIES: dict[str, type] = {}


def _register_builtins() -> None:
    from anonymizer.plugins import discover_benchmark_adapters
    from benchmark.adapters.claude import ClaudeAdapter
    from benchmark.adapters.huggingface import HuggingFaceAdapter
    from benchmark.adapters.ollama import OllamaAdapter
    from benchmark.adapters.openai_compat import OpenAICompatAdapter

    _ADAPTER_FACTORIES.update({
        "ollama": OllamaAdapter,
        "claude": ClaudeAdapter,
        "openai_compat": OpenAICompatAdapter,
        "openai": OpenAICompatAdapter,
        "huggingface": HuggingFaceAdapter,
        "hf": HuggingFaceAdapter,
    })
    _ADAPTER_FACTORIES.update(discover_benchmark_adapters())


def register_adapter(name: str, cls: type) -> None:
    _ADAPTER_FACTORIES[name] = cls


_TASK_FACTORIES: dict[str, type] = {}


def _register_builtin_tasks() -> None:
    from benchmark.tasks.adversarial import AdversarialRobustnessTask
    from benchmark.tasks.paraphrase import ParaphraseTask
    from benchmark.tasks.risk_scoring import RiskScoringTask
    from benchmark.tasks.summarization import SummarizationTask

    _TASK_FACTORIES.update({
        "paraphrase": ParaphraseTask,
        "risk_scoring": RiskScoringTask,
        "summarization": SummarizationTask,
        "adversarial_robustness": AdversarialRobustnessTask,
    })


def register_task(name: str, cls: type) -> None:
    _TASK_FACTORIES[name] = cls


def task_names() -> list[str]:
    _ensure_registries()
    return sorted(_TASK_FACTORIES)


_METRIC_FACTORIES: dict[str, type] = {}


def _register_builtin_metrics() -> None:
    from benchmark.metrics.privacy import AuthorshipResistance, EmbeddingDistance
    from benchmark.metrics.quality import Fluency, Perplexity
    from benchmark.metrics.reidentification import ReidentificationAttack
    from benchmark.metrics.utility import (
        BERTScoreMetric,
        SemanticSimilarity,
        SentimentPreservation,
    )

    _METRIC_FACTORIES.update({
        "embedding_distance": EmbeddingDistance,
        "authorship_resistance": AuthorshipResistance,
        "reidentification_attack": ReidentificationAttack,
        "semantic_similarity": SemanticSimilarity,
        "sentiment_preservation": SentimentPreservation,
        "bert_score": BERTScoreMetric,
        "perplexity": Perplexity,
        "fluency": Fluency,
    })


def register_metric(name: str, cls: type) -> None:
    _METRIC_FACTORIES[name] = cls


DEFAULT_METRICS: tuple[str, ...] = (
    "embedding_distance",
    "semantic_similarity",
    "sentiment_preservation",
    "perplexity",
    "fluency",
)


def default_metric_suite() -> MetricSuite:
    _ensure_metric_registry()
    return MetricSuite([_METRIC_FACTORIES[name]() for name in DEFAULT_METRICS])


def _ensure_metric_registry() -> None:
    if not _METRIC_FACTORIES:
        _register_builtin_metrics()


def _ensure_registries() -> None:
    if not _ADAPTER_FACTORIES:
        _register_builtins()
    if not _TASK_FACTORIES:
        _register_builtin_tasks()
    _ensure_metric_registry()


def load_config(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def build_adapters(config: dict) -> list[ModelAdapter]:
    _ensure_registries()
    adapters: list[ModelAdapter] = []

    for entry in config.get("models", []):
        entry = dict(entry)
        backend = entry.pop("backend")
        cls = _ADAPTER_FACTORIES.get(backend)
        if cls is None:
            raise ValueError(
                f"Unknown adapter backend '{backend}'. "
                f"Available: {', '.join(sorted(_ADAPTER_FACTORIES))}"
            )
        adapters.append(cls(**entry))

    return adapters


def build_tasks(config: dict) -> list[BenchmarkTask]:
    _ensure_registries()
    tasks: list[BenchmarkTask] = []

    task_list = config.get("tasks", ["paraphrase"])
    for entry in task_list:
        if isinstance(entry, str):
            name, params = entry, {}
        else:
            entry = dict(entry)
            name = entry.pop("name")
            params = entry

        cls = _TASK_FACTORIES.get(name)
        if cls is None:
            raise ValueError(
                f"Unknown task '{name}'. "
                f"Available: {', '.join(sorted(_TASK_FACTORIES))}"
            )
        tasks.append(cls(**params))

    return tasks


def build_metrics(config: dict) -> MetricSuite:
    _ensure_registries()

    metric_list = config.get("metrics")
    if metric_list is None:
        return default_metric_suite()

    suite = MetricSuite()
    for entry in metric_list:
        if isinstance(entry, str):
            name, params = entry, {}
        else:
            entry = dict(entry)
            name = entry.pop("name")
            params = entry

        cls = _METRIC_FACTORIES.get(name)
        if cls is None:
            raise ValueError(
                f"Unknown metric '{name}'. "
                f"Available: {', '.join(sorted(_METRIC_FACTORIES))}"
            )
        suite.add(cls(**params))

    return suite
