from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from benchmark.adapters.base import ModelAdapter


@dataclass
class TaskResult:
    task_name: str
    model_name: str
    originals: list[str]
    transformed: list[str]
    elapsed_seconds: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


class BenchmarkTask(ABC):
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def run(self, adapter: ModelAdapter, texts: list[str]) -> TaskResult: ...
