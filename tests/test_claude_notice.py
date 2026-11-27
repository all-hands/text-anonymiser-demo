from __future__ import annotations

import anonymize
from anonymizer.llm.claude_backend import THIRD_PARTY_API_NOTICE
from anonymizer.run_config import RunConfig


def _args(provider, level="paraphrase"):
    return RunConfig(
        level=level, llm_provider=provider,
        claude_model="claude-sonnet-5-5", ollama_model="m", ollama_url="http://x",
    )


def test_notice_text_mentions_anthropic_and_not_guaranteed_anonymous():
    assert "Anthropic" in THIRD_PARTY_API_NOTICE
    assert "not guaranteed" in THIRD_PARTY_API_NOTICE


def test_claude_provider_prints_notice_to_stderr(capsys):
    anonymize.notify_llm_destination(_args("claude"))
    err = capsys.readouterr().err
    assert THIRD_PARTY_API_NOTICE in err
    assert err.count("\n") == 1


def test_ollama_provider_prints_nothing(capsys):
    anonymize.notify_llm_destination(_args("ollama"))
    assert capsys.readouterr().err == ""


def test_claude_provider_is_silent_when_no_llm_runs(capsys):
    anonymize.notify_llm_destination(_args("claude", level="redact"))
    assert capsys.readouterr().err == ""


def test_default_claude_model_is_current():
    import inspect

    from anonymizer.llm.claude_backend import ClaudeBackend
    assert inspect.signature(ClaudeBackend.__init__).parameters["model"].default == "claude-sonnet-5-5"
    parser = anonymize.build_parser() if hasattr(anonymize, "build_parser") else None
    if parser is not None:
        assert parser.get_default("claude_model") == "claude-sonnet-5-5"
