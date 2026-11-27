from __future__ import annotations

import importlib.metadata
import warnings

_LLM_BACKEND_GROUP = "text_anonymiser.llm_backends"
_BENCHMARK_ADAPTER_GROUP = "text_anonymiser.benchmark_adapters"


def discover_llm_backends() -> dict[str, type]:
    return _load_entry_points(_LLM_BACKEND_GROUP)


def discover_benchmark_adapters() -> dict[str, type]:
    return _load_entry_points(_BENCHMARK_ADAPTER_GROUP)


def _load_entry_points(group: str) -> dict[str, type]:
    discovered: dict[str, type] = {}
    try:
        eps = importlib.metadata.entry_points(group=group)
    except TypeError:
        eps = importlib.metadata.entry_points().get(group, [])  # type: ignore[call-overload]

    for ep in eps:
        try:
            cls = ep.load()
            discovered[ep.name] = cls
        except Exception as exc:  # noqa: BLE001
            warnings.warn(
                f"Failed to load plugin '{ep.name}' from group '{group}': {exc}",
                ImportWarning,
                stacklevel=2,
            )
    return discovered
