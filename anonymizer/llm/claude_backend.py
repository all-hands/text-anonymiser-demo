from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Mapping

from .base import BaseLLMBackend

THIRD_PARTY_API_NOTICE = (
    "NOTICE: the Claude provider sends your redacted (not guaranteed "
    "anonymous) text to Anthropic's API, a third party. Make sure this is "
    "permitted for your data before continuing."
)

REQUEST_TIMEOUT = 300.0
MAX_RETRIES = 2

_STRUCTURED_TOOL_NAME = "report_structured_output"


class ClaudeBackend(BaseLLMBackend):
    def __init__(
        self,
        model: str = "claude-sonnet-5-5",
        api_key: str | None = None,
        max_tokens: int = 8192,
        temperature: float | None = None,
    ) -> None:
        import anthropic as _anthropic

        resolved_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not resolved_key:
            raise ValueError(
                "Anthropic API key required.  Pass api_key= or set "
                "the ANTHROPIC_API_KEY environment variable."
            )

        self._api_key = resolved_key
        self._client = _anthropic.Anthropic(
            api_key=resolved_key,
            timeout=REQUEST_TIMEOUT,
            max_retries=MAX_RETRIES,
        )
        self._model = model
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._async_client: object | None = None
        self._async_client_loop: object | None = None

    def _request_kwargs(self) -> dict:
        kwargs: dict = {
            "model": self._model,
            "max_tokens": self._max_tokens,
        }
        if self._temperature is not None:
            kwargs["temperature"] = self._temperature
        return kwargs

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        message = self._client.messages.create(
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
            **self._request_kwargs(),
        )
        return message.content[0].text

    def complete_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: Mapping[str, object],
    ) -> str:
        message = self._client.messages.create(
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
            tools=[{
                "name": _STRUCTURED_TOOL_NAME,
                "description": "Report the response in the required structure.",
                "input_schema": dict(schema),
            }],
            tool_choice={"type": "tool", "name": _STRUCTURED_TOOL_NAME},
            **self._request_kwargs(),
        )
        for block in message.content:
            if getattr(block, "type", None) == "tool_use":
                return json.dumps(block.input)
        return "".join(
            block.text for block in message.content
            if getattr(block, "type", None) == "text"
        )

    async def acomplete(self, system_prompt: str, user_prompt: str) -> str:
        client = self._async_client_for_loop()
        message = await client.messages.create(
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
            **self._request_kwargs(),
        )
        return message.content[0].text

    def _async_client_for_loop(self):
        import anthropic as _anthropic

        loop = asyncio.get_running_loop()
        if self._async_client is None or self._async_client_loop is not loop:
            self._async_client = _anthropic.AsyncAnthropic(
                api_key=self._api_key,
                timeout=REQUEST_TIMEOUT,
                max_retries=MAX_RETRIES,
            )
            self._async_client_loop = loop
        return self._async_client
