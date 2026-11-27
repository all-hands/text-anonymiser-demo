from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, str] = {
    "BenchmarkRun": "benchmark.results",
    "BenchmarkTask": "benchmark.tasks.base",
    "MetricResult": "benchmark.metrics.base",
    "ModelAdapter": "benchmark.adapters.base",
    "ModelInfo": "benchmark.adapters.base",
    "ModelTaskResult": "benchmark.results",
    "TaskResult": "benchmark.tasks.base",
}

__all__ = [
    "BenchmarkRun",
    "BenchmarkTask",
    "MetricResult",
    "ModelAdapter",
    "ModelInfo",
    "ModelTaskResult",
    "TaskResult",
]


def __getattr__(name: str) -> Any:
    try:
        module_name = _EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
