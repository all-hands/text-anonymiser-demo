from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal

Pairing = Literal["paired", "transformed_only"]
"""How a metric reads its two input lists.

``"paired"``
    ``originals[i]`` and ``transformed[i]`` describe the same item: the two
    lists must be parallel and of equal length (1:1).  Pairs where either
    side is blank are skipped (see :func:`non_empty_pairs`).
``"transformed_only"``
    Only ``transformed`` is read; ``originals`` may have any length.  Blank
    transformed texts are skipped (see :func:`non_empty_texts`).
"""

PAIRED: Pairing = "paired"
TRANSFORMED_ONLY: Pairing = "transformed_only"


def non_empty_pairs(
    originals: list[str], transformed: list[str]
) -> list[tuple[str, str]]:
    return [
        (o, t) for o, t in zip(originals, transformed)
        if o.strip() and t.strip()
    ]


def non_empty_texts(texts: list[str]) -> list[str]:
    return [t for t in texts if t.strip()]


NOT_AVAILABLE = float("nan")


@dataclass(frozen=True)
class MetricResult:
    name: str
    value: float
    direction: str
    details: dict[str, Any] = field(default_factory=dict)


class BaseMetric(ABC):
    pairing: ClassVar[Pairing] = PAIRED

    def pairing_mismatch(
        self, originals: list[str], transformed: list[str]
    ) -> str | None:
        if self.pairing == PAIRED and len(originals) != len(transformed):
            return (
                f"needs parallel 1:1 lists, got {len(originals)} originals "
                f"vs {len(transformed)} transformed"
            )
        return None

    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def compute(
        self, originals: list[str], transformed: list[str]
    ) -> MetricResult: ...


class MetricSuite:
    def __init__(self, metrics: list[BaseMetric] | None = None) -> None:
        self._metrics = metrics or []

    @property
    def metrics(self) -> list[BaseMetric]:
        return self._metrics

    def add(self, metric: BaseMetric) -> None:
        self._metrics.append(metric)

    def evaluate(
        self, originals: list[str], transformed: list[str]
    ) -> list[MetricResult]:
        return [m.compute(originals, transformed) for m in self._metrics]
