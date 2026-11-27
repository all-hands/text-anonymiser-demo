from __future__ import annotations

from anonymizer.llm import ClaudeBackend

from .base import ModelAdapter, ModelInfo


class ClaudeAdapter(ModelAdapter):
    def __init__(
        self,
        model: str = "claude-sonnet-5-5",
        api_key: str | None = None,
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ) -> None:
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._backend = ClaudeBackend(
            model=model,
            api_key=api_key,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def info(self) -> ModelInfo:
        return ModelInfo(
            name=self._model,
            backend="claude",
            params={"temperature": self._temperature, "max_tokens": self._max_tokens},
        )

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        return self._backend.complete(system_prompt, user_prompt)
