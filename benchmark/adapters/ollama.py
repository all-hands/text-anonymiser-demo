from __future__ import annotations

from anonymizer.llm import DEFAULT_OLLAMA_URL, OllamaBackend

from .base import ModelAdapter, ModelInfo


class OllamaAdapter(ModelAdapter):
    def __init__(
        self,
        model: str = "llama3.1",
        base_url: str = DEFAULT_OLLAMA_URL,
        temperature: float = 0.3,
    ) -> None:
        self._model = model
        self._base_url = base_url
        self._temperature = temperature
        self._backend = OllamaBackend(
            model=model, base_url=base_url, temperature=temperature
        )

    def info(self) -> ModelInfo:
        return ModelInfo(
            name=self._model,
            backend="ollama",
            params={"base_url": self._base_url, "temperature": self._temperature},
        )

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        return self._backend.complete(system_prompt, user_prompt)

    def warmup(self) -> None:
        self.generate("You are a helpful assistant.", "Hi")
