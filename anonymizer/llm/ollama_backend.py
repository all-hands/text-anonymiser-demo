from __future__ import annotations

import asyncio
from collections.abc import Mapping

from .base import BaseLLMBackend

REQUEST_TIMEOUT = 300.0
CONNECT_RETRIES = 2
DEFAULT_OLLAMA_URL = "http://localhost:11434"


class OllamaBackend(BaseLLMBackend):
    def __init__(
        self,
        model: str = "llama3.2",
        base_url: str = DEFAULT_OLLAMA_URL,
        temperature: float = 0.0,
    ) -> None:
        import httpx
        import ollama as _ollama

        self._base_url = base_url
        self._model = model
        self._temperature = temperature
        self._client = _ollama.Client(
            host=base_url,
            timeout=REQUEST_TIMEOUT,
            transport=httpx.HTTPTransport(retries=CONNECT_RETRIES),
        )
        self._async_client: object | None = None
        self._async_client_loop: object | None = None

    def _messages(self, system_prompt: str, user_prompt: str) -> list[dict]:
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        response = self._client.chat(
            model=self._model,
            messages=self._messages(system_prompt, user_prompt),
            options={"temperature": self._temperature},
        )
        return response.message.content

    def complete_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: Mapping[str, object],
    ) -> str:
        response = self._client.chat(
            model=self._model,
            messages=self._messages(system_prompt, user_prompt),
            format=dict(schema),
            options={"temperature": self._temperature},
        )
        return response.message.content

    def free_memory(self) -> None:
        try:
            self._client.generate(model=self._model, keep_alive=0)
        except Exception:  # noqa: BLE001, S110
            pass

    async def acomplete(self, system_prompt: str, user_prompt: str) -> str:
        client = self._async_client_for_loop()
        response = await client.chat(
            model=self._model,
            messages=self._messages(system_prompt, user_prompt),
            options={"temperature": self._temperature},
        )
        return response.message.content

    def _async_client_for_loop(self):
        import httpx
        import ollama as _ollama

        loop = asyncio.get_running_loop()
        if self._async_client is None or self._async_client_loop is not loop:
            self._async_client = _ollama.AsyncClient(
                host=self._base_url,
                timeout=REQUEST_TIMEOUT,
                transport=httpx.AsyncHTTPTransport(retries=CONNECT_RETRIES),
            )
            self._async_client_loop = loop
        return self._async_client
