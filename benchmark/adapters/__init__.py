from __future__ import annotations

from importlib import import_module
from typing import Any

from .base import ModelAdapter, ModelInfo

_LAZY: dict[str, str] = {
    "ClaudeAdapter": ".claude",
    "HuggingFaceAdapter": ".huggingface",
    "OllamaAdapter": ".ollama",
    "OpenAICompatAdapter": ".openai_compat",
}

__all__ = [
    "ClaudeAdapter",
    "HuggingFaceAdapter",
    "ModelAdapter",
    "ModelInfo",
    "OllamaAdapter",
    "OpenAICompatAdapter",
]


def __getattr__(name: str) -> Any:
    try:
        module_path = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(import_module(module_path, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
