from __future__ import annotations

from .base import ModelAdapter, ModelInfo


class OpenAICompatAdapter(ModelAdapter):
    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "no-key",
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ) -> None:
        from openai import OpenAI

        self._model = model
        self._base_url = base_url
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._client = OpenAI(base_url=base_url, api_key=api_key)

    def info(self) -> ModelInfo:
        return ModelInfo(
            name=self._model,
            backend="openai_compat",
            params={
                "base_url": self._base_url,
                "temperature": self._temperature,
                "max_tokens": self._max_tokens,
            },
        )

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        response = self._client.chat.completions.create(
            model=self._model,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.choices[0].message.content or ""
