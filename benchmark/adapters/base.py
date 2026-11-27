from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ModelInfo:
    name: str
    backend: str
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def slug(self) -> str:
        return self.name.replace("/", "--").replace(" ", "_").lower()


class ModelAdapter(ABC):
    @abstractmethod
    def info(self) -> ModelInfo: ...

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> str: ...

    def generate_batch(
        self, system_prompt: str, user_prompts: list[str]
    ) -> list[str]:
        return [self.generate(system_prompt, p) for p in user_prompts]

    def warmup(self) -> None: ...

    def __repr__(self) -> str:
        return f"<{type(self).__name__} model={self.info().name!r}>"
