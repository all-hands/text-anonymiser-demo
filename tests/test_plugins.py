from __future__ import annotations

import pytest

from anonymizer import plugins


class _FakeBackend: ...


class _FakeEntryPoint:
    def __init__(self, name: str, cls: type | Exception) -> None:
        self.name = name
        self._cls = cls

    def load(self) -> type:
        if isinstance(self._cls, Exception):
            raise self._cls
        return self._cls


def test_entry_point_group_names_follow_the_package() -> None:
    assert plugins._LLM_BACKEND_GROUP == "text_anonymiser.llm_backends"
    assert plugins._BENCHMARK_ADAPTER_GROUP == "text_anonymiser.benchmark_adapters"


@pytest.mark.parametrize(
    ("discover", "expected_group"),
    [
        (plugins.discover_llm_backends, "text_anonymiser.llm_backends"),
        (plugins.discover_benchmark_adapters, "text_anonymiser.benchmark_adapters"),
    ],
)
def test_discovery_queries_the_renamed_group(
    monkeypatch: pytest.MonkeyPatch, discover, expected_group: str
) -> None:
    seen: list[str] = []
    monkeypatch.setattr(
        plugins.importlib.metadata,
        "entry_points",
        lambda *, group: seen.append(group) or [],
    )
    assert discover() == {}
    assert seen == [expected_group]


def test_discovery_loads_entry_point_classes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        plugins.importlib.metadata,
        "entry_points",
        lambda *, group: [_FakeEntryPoint("my_backend", _FakeBackend)],
    )
    assert plugins.discover_llm_backends() == {"my_backend": _FakeBackend}


def test_discovery_warns_and_skips_broken_plugins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broken = _FakeEntryPoint("broken", ImportError("no module"))
    good = _FakeEntryPoint("good", _FakeBackend)
    monkeypatch.setattr(
        plugins.importlib.metadata,
        "entry_points",
        lambda *, group: [broken, good],
    )
    with pytest.warns(ImportWarning, match="broken"):
        discovered = plugins.discover_llm_backends()
    assert discovered == {"good": _FakeBackend}
