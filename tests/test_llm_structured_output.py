from __future__ import annotations

import asyncio
import json
import sys
import types
from types import SimpleNamespace

import pytest

from anonymizer.aggregator import (
    AggregationParseError,
    Aggregator,
    SubTheme,
    ThemesModel,
    ThemeSummary,
)
from anonymizer.llm.base import BaseLLMBackend


class _ScriptedLLM(BaseLLMBackend):
    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[str, str, dict | None]] = []

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt, None))
        return self.replies.pop(0) if self.replies else ""

    def complete_structured(self, system_prompt, user_prompt, schema):
        self.calls.append((system_prompt, user_prompt, dict(schema)))
        return self.replies.pop(0) if self.replies else ""


_VALID_REPLY = json.dumps({"themes": [
    {
        "name": "Assessment & Grading",
        "summary": "Students asked for clearer rubrics and fairer grading.",
        "subthemes": [
            {"name": "Lack of rubrics", "source_indices": [1, 2]},
            {"name": "Exam-content mismatch", "source_indices": [3]},
        ],
        "recommendations": ["Publish rubrics with each assignment"],
        "comment_count": 3,
        "source_indices": [1, 2, 3],
    },
    {
        "name": "Teaching Quality",
        "summary": "Praise for clear lectures.",
        "comment_count": 1,
        "source_indices": [4],
    },
]})


def test_valid_structured_reply_converts_to_theme_summaries() -> None:
    llm = _ScriptedLLM(_VALID_REPLY)
    summaries, filtered = Aggregator(llm=llm).aggregate(
        ["no rubrics at all", "rubrics please", "mismatched exam", "great lectures"]
    )

    assert len(filtered) == 4
    assert len(summaries) == 2
    first = summaries[0]
    assert first.theme == "Assessment & Grading"
    assert first.summary.startswith("Students asked")
    assert first.comment_count == 3
    assert first.source_indices == (1, 2, 3)
    assert first.subthemes == (
        SubTheme(name="Lack of rubrics", source_indices=(1, 2)),
        SubTheme(name="Exam-content mismatch", source_indices=(3,)),
    )
    assert first.recommendations == ("Publish rubrics with each assignment",)
    assert all(ts.sentiment == "neutral" for ts in summaries)


def test_retry_recovers_after_one_invalid_reply() -> None:
    llm = _ScriptedLLM("not json at all", _VALID_REPLY)
    summaries, _ = Aggregator(llm=llm).aggregate(["a comment about rubrics"])

    assert [ts.theme for ts in summaries] == ["Assessment & Grading", "Teaching Quality"]
    assert len(llm.calls) == 2
    assert all(
        call[2] is not None and "themes" in call[2]["properties"] for call in llm.calls
    )


def test_invalid_reply_raises_after_one_retry_with_excerpt() -> None:
    garbage = "Sorry, I cannot summarise these comments."
    llm = _ScriptedLLM(garbage, garbage)

    with pytest.raises(AggregationParseError, match="2 attempts") as excinfo:
        Aggregator(llm=llm).aggregate(["a comment"])

    assert len(llm.calls) == 2
    assert "cannot summarise" in str(excinfo.value)


def test_fenced_json_is_rejected_not_repaired() -> None:
    fenced = "```json\n" + _VALID_REPLY + "\n```"
    llm = _ScriptedLLM(fenced, fenced)

    with pytest.raises(AggregationParseError):
        Aggregator(llm=llm).aggregate(["a comment"])


def test_prose_reply_is_rejected_not_guessed() -> None:
    prose = (
        "Assessment: students asked for clearer rubrics and fairer grading.\n"
        "Teaching Quality: praise for clear and well-structured lectures.\n"
    )
    llm = _ScriptedLLM(prose, prose)

    with pytest.raises(AggregationParseError):
        Aggregator(llm=llm).aggregate(["a comment", "another comment"])


def test_empty_themes_list_is_rejected() -> None:
    llm = _ScriptedLLM('{"themes": []}', '{"themes": []}')

    with pytest.raises(AggregationParseError):
        Aggregator(llm=llm).aggregate(["a comment"])


def test_themes_model_schema_has_expected_properties() -> None:
    schema = ThemesModel.model_json_schema()
    props = schema["$defs"]["ThemeModel"]["properties"]
    assert set(props) == {
        "name", "summary", "subthemes", "recommendations",
        "comment_count", "source_indices",
    }
    assert schema["properties"]["themes"]["minItems"] == 1


def test_base_backend_complete_structured_delegates_to_complete() -> None:
    class _Plain(BaseLLMBackend):
        def complete(self, system_prompt, user_prompt):
            return _VALID_REPLY

    backend = _Plain()
    assert backend.complete_structured("s", "u", {"type": "object"}) == _VALID_REPLY


def _assign_locally(themes: list[ThemeSummary], comments: list[str]) -> list[ThemeSummary]:
    reply = json.dumps({"themes": [
        {"name": t.theme, "summary": t.summary, "comment_count": t.comment_count}
        for t in themes
    ]})
    return list(Aggregator(llm=_ScriptedLLM(reply)).aggregate_result(comments).themes)


def _two_themes() -> list[ThemeSummary]:
    return [
        ThemeSummary(theme="Examination logistics",
                     summary="Rooms, scheduling and exam timing.",
                     comment_count=1, sentiment="neutral"),
        ThemeSummary(theme="Преподавание",
                     summary="Качество преподавания и материалы курса.",
                     comment_count=1, sentiment="neutral"),
    ]


def test_cyrillic_comment_matches_cyrillic_theme_not_theme_zero() -> None:
    comments = ["Преподавание было очень хорошим и понятным."]
    summaries = _assign_locally(_two_themes(), comments)

    assert summaries[0].source_indices == ()
    assert summaries[1].source_indices == (1,)


def test_diacritic_dutch_comment_keeps_its_tokens() -> None:
    themes = [
        ThemeSummary(theme="Examen",
                     summary="Planning en locatie van het tentamen.",
                     comment_count=1, sentiment="neutral"),
        ThemeSummary(theme="Docenten",
                     summary="De uitleg van de docent was duidelijk.",
                     comment_count=1, sentiment="neutral"),
    ]
    comments = ["De docent gaf een zeer duidelijke uitleg tijdens de hoorcollege."]
    summaries = _assign_locally(themes, comments)

    assert summaries[0].source_indices == ()
    assert summaries[1].source_indices == (1,)


def test_english_comment_still_assigns_by_overlap() -> None:
    themes = _two_themes()
    summaries = _assign_locally(
        themes, ["The exam room was too small and badly scheduled."]
    )

    assert summaries[0].source_indices == (1,)
    assert summaries[1].source_indices == ()


class _FakeOllamaModule(types.ModuleType):
    def __init__(self, reply: str, transports: list) -> None:
        super().__init__("ollama")
        self.sync_clients: list = []
        self.async_clients: list = []
        self.chat_calls: list[dict] = []
        self.transports = transports
        self.reply = reply
        outer = self

        class Client:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
                outer.sync_clients.append(self)

            def chat(self, **kwargs):
                outer.chat_calls.append(kwargs)
                return SimpleNamespace(message=SimpleNamespace(content=outer.reply))

        class AsyncClient(Client):
            def __init__(self, **kwargs):
                self.kwargs = kwargs
                outer.async_clients.append(self)

            async def chat(self, **kwargs):
                kwargs["_client"] = self
                outer.chat_calls.append(kwargs)
                return SimpleNamespace(message=SimpleNamespace(content=outer.reply))

        self.Client = Client
        self.AsyncClient = AsyncClient


class _FakeHttpxModule(types.ModuleType):
    def __init__(self) -> None:
        super().__init__("httpx")
        self.transports: list[SimpleNamespace] = []
        outer = self

        def _transport(**kwargs):
            t = SimpleNamespace(**kwargs)
            outer.transports.append(t)
            return t

        self.HTTPTransport = _transport
        self.AsyncHTTPTransport = _transport


@pytest.fixture
def fake_ollama(monkeypatch):
    def _install(reply: str = _VALID_REPLY) -> _FakeOllamaModule:
        httpx = _FakeHttpxModule()
        mod = _FakeOllamaModule(reply, httpx.transports)
        monkeypatch.setitem(sys.modules, "ollama", mod)
        monkeypatch.setitem(sys.modules, "httpx", httpx)
        return mod
    return _install


class _FakeAnthropicModule(types.ModuleType):
    def __init__(self, content_blocks: list) -> None:
        super().__init__("anthropic")
        self.init_kwargs: list[dict] = []
        self.async_init_kwargs: list[dict] = []
        self.create_calls: list[dict] = []
        self.content_blocks = content_blocks
        outer = self

        class _Messages:
            def create(self, **kwargs):
                outer.create_calls.append(kwargs)
                return SimpleNamespace(content=list(outer.content_blocks))

        class _AsyncMessages(_Messages):
            async def create(self, **kwargs):
                return _Messages.create(self, **kwargs)

        class Anthropic:
            def __init__(self, **kwargs):
                outer.init_kwargs.append(kwargs)
                self.messages = _Messages()

        class AsyncAnthropic:
            def __init__(self, **kwargs):
                outer.async_init_kwargs.append(kwargs)
                self.messages = _AsyncMessages()

        self.Anthropic = Anthropic
        self.AsyncAnthropic = AsyncAnthropic


def _tool_use_block(payload: dict, name: str = "report_structured_output"):
    return SimpleNamespace(type="tool_use", name=name, input=payload, id="t1")


def _text_block(text: str):
    return SimpleNamespace(type="text", text=text)


@pytest.fixture
def fake_anthropic(monkeypatch):
    def _install(content_blocks: list) -> _FakeAnthropicModule:
        mod = _FakeAnthropicModule(content_blocks)
        monkeypatch.setitem(sys.modules, "anthropic", mod)
        return mod
    return _install


def test_ollama_backend_sets_explicit_timeout_and_connect_retries(fake_ollama) -> None:
    from anonymizer.llm.ollama_backend import (
        CONNECT_RETRIES,
        REQUEST_TIMEOUT,
        OllamaBackend,
    )

    mod = fake_ollama()
    OllamaBackend(model="m1", base_url="http://ollama:11434")

    assert REQUEST_TIMEOUT == 300.0
    assert CONNECT_RETRIES == 2
    (client,) = mod.sync_clients
    assert client.kwargs["host"] == "http://ollama:11434"
    assert client.kwargs["timeout"] == 300.0
    assert client.kwargs["transport"].retries == 2


def test_ollama_complete_structured_passes_schema_and_temperature(fake_ollama) -> None:
    mod = fake_ollama()
    from anonymizer.llm.ollama_backend import OllamaBackend

    backend = OllamaBackend(model="m1", temperature=0.25)
    schema = ThemesModel.model_json_schema()
    raw = backend.complete_structured("sys", "user", schema)

    assert raw == _VALID_REPLY
    (call,) = mod.chat_calls
    assert call["format"] == schema
    assert call["model"] == "m1"
    assert call["options"] == {"temperature": 0.25}
    assert call["messages"][0]["content"] == "sys"


def test_ollama_acomplete_reuses_one_client_per_loop(fake_ollama) -> None:
    mod = fake_ollama()
    from anonymizer.llm.ollama_backend import OllamaBackend

    backend = OllamaBackend(model="m1")

    async def three():
        return [await backend.acomplete("s", f"u{i}") for i in range(3)]

    asyncio.run(three())
    assert len(mod.async_clients) == 1
    assert {c["_client"] for c in mod.chat_calls} == {mod.async_clients[0]}
    assert mod.async_clients[0].kwargs["timeout"] == 300.0
    assert mod.async_clients[0].kwargs["transport"].retries == 2

    asyncio.run(backend.acomplete("s", "u"))
    assert len(mod.async_clients) == 2


def test_claude_backend_sets_timeout_and_retries(fake_anthropic) -> None:
    mod = fake_anthropic([_text_block("ok")])
    from anonymizer.llm.claude_backend import ClaudeBackend

    ClaudeBackend(api_key="k", model="claude-x")

    (kwargs,) = mod.init_kwargs
    assert kwargs["api_key"] == "k"
    assert kwargs["timeout"] == 300.0
    assert kwargs["max_retries"] == 2


def test_claude_complete_structured_uses_forced_tool_use(fake_anthropic) -> None:
    payload = json.loads(_VALID_REPLY)
    mod = fake_anthropic([_tool_use_block(payload)])
    from anonymizer.llm.claude_backend import ClaudeBackend

    backend = ClaudeBackend(api_key="k", model="claude-x", temperature=0.3)
    schema = ThemesModel.model_json_schema()
    raw = backend.complete_structured("sys", "user", schema)

    assert json.loads(raw) == payload
    (call,) = mod.create_calls
    assert call["tool_choice"] == {"type": "tool", "name": "report_structured_output"}
    (tool,) = call["tools"]
    assert tool["input_schema"] == schema
    assert tool["name"] == "report_structured_output"
    assert call["temperature"] == 0.3
    assert call["system"] == "sys"


def test_claude_structured_missing_tool_block_returns_text(fake_anthropic) -> None:
    fake_anthropic([_text_block("I would rather write prose.")])
    from anonymizer.llm.claude_backend import ClaudeBackend

    backend = ClaudeBackend(api_key="k")
    raw = backend.complete_structured("sys", "user", {"type": "object"})

    assert raw == "I would rather write prose."


def test_claude_temperature_omitted_when_unset(fake_anthropic) -> None:
    mod = fake_anthropic([_text_block("ok")])
    from anonymizer.llm.claude_backend import ClaudeBackend

    assert ClaudeBackend(api_key="k").complete("sys", "user") == "ok"
    assert "temperature" not in mod.create_calls[0]


def test_claude_acomplete_reuses_one_client_per_loop(fake_anthropic) -> None:
    mod = fake_anthropic([_text_block("ok")])
    from anonymizer.llm.claude_backend import ClaudeBackend

    backend = ClaudeBackend(api_key="k")

    async def two():
        return [await backend.acomplete("s", f"u{i}") for i in range(2)]

    asyncio.run(two())
    assert len(mod.async_init_kwargs) == 1
    assert mod.async_init_kwargs[0]["max_retries"] == 2
    assert mod.async_init_kwargs[0]["timeout"] == 300.0

    asyncio.run(backend.acomplete("s", "u"))
    assert len(mod.async_init_kwargs) == 2


def test_aggregator_end_to_end_with_mocked_claude_backend(fake_anthropic) -> None:
    fake_anthropic([_tool_use_block(json.loads(_VALID_REPLY))])
    from anonymizer.llm.claude_backend import ClaudeBackend

    backend = ClaudeBackend(api_key="k", model="claude-x")
    summaries, _ = Aggregator(llm=backend).aggregate(
        ["no rubrics", "rubrics please", "mismatch", "great lectures"]
    )

    assert [ts.theme for ts in summaries] == ["Assessment & Grading", "Teaching Quality"]
    assert summaries[0].source_indices == (1, 2, 3)


def test_ollama_adapter_delegates_to_shared_backend(fake_ollama) -> None:
    mod = fake_ollama()
    from benchmark.adapters.ollama import OllamaAdapter

    adapter = OllamaAdapter(model="m1", base_url="http://ollama:11434", temperature=0.7)
    out = adapter.generate("sys", "user")

    assert out == _VALID_REPLY
    (call,) = mod.chat_calls
    assert call["model"] == "m1"
    assert call["options"] == {"temperature": 0.7}
    info = adapter.info()
    assert info.name == "m1"
    assert info.backend == "ollama"
    assert info.params == {"base_url": "http://ollama:11434", "temperature": 0.7}


def test_claude_adapter_delegates_to_shared_backend(fake_anthropic) -> None:
    mod = fake_anthropic([_text_block(_VALID_REPLY)])
    from benchmark.adapters.claude import ClaudeAdapter

    adapter = ClaudeAdapter(api_key="k", model="claude-x", temperature=0.5,
                            max_tokens=1024)
    out = adapter.generate("sys", "user")

    assert out == _VALID_REPLY
    (call,) = mod.create_calls
    assert call["model"] == "claude-x"
    assert call["temperature"] == 0.5
    assert call["max_tokens"] == 1024
    info = adapter.info()
    assert info.backend == "claude"
    assert info.params == {"temperature": 0.5, "max_tokens": 1024}


def test_claude_adapter_requires_api_key(fake_anthropic, monkeypatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    fake_anthropic([])
    from benchmark.adapters.claude import ClaudeAdapter

    with pytest.raises(ValueError, match="API key"):
        ClaudeAdapter()
