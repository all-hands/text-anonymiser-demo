from __future__ import annotations

import pytest

from anonymizer.detectors import STRICT_NER_LABELS, BaseDetector
from anonymizer.dp import DPConfig
from anonymizer.pipeline import ProtectionLevel
from anonymizer.run_config import (
    ModelSpec,
    RunConfig,
    build_llm,
    build_pipeline,
    load_custom_patterns,
    parse_model_spec,
)


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("en_core_web_trf", ModelSpec("spacy", "en_core_web_trf")),
        ("en_core_web_lg", ModelSpec("spacy", "en_core_web_lg")),
        ("gliner:urchade/gliner_multi_pii-v1", ModelSpec("gliner", "urchade/gliner_multi_pii-v1")),
        ("gliner_pii", ModelSpec("gliner", None)),
        ("presidio", ModelSpec("presidio", None)),
        ("presidio:", ModelSpec("presidio", None)),
        ("presidio:en_core_web_lg", ModelSpec("presidio", "en_core_web_lg")),
    ],
)
def test_parse_model_spec(spec: str, expected: ModelSpec) -> None:
    assert parse_model_spec(spec) == expected


def test_spacy_name_is_not_mistaken_for_presidio_or_gliner() -> None:
    assert parse_model_spec("presidiox").kind == "spacy"
    assert parse_model_spec("glinerx").kind == "spacy"


@pytest.mark.parametrize("level", ["paraphrase", "aggregate"])
def test_llm_levels_require_a_provider(level: str) -> None:
    with pytest.raises(ValueError, match="requires an LLM provider"):
        RunConfig(level=level)


@pytest.mark.parametrize("level", ["paraphrase", "aggregate"])
def test_llm_levels_accept_a_provider(level: str) -> None:
    cfg = RunConfig(level=level, llm_provider="ollama")
    assert cfg.llm_in_use is True


def test_flag_without_provider_runs_without_llm() -> None:
    cfg = RunConfig(level="flag")
    assert cfg.llm_in_use is False


def test_flag_with_provider_uses_llm() -> None:
    assert RunConfig(level="flag", llm_provider="claude").llm_in_use is True


def test_redact_ignores_provider() -> None:
    cfg = RunConfig(level="redact", llm_provider="claude")
    assert cfg.llm_in_use is False
    assert cfg.uses_third_party_llm is False


def test_unknown_provider_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown LLM provider"):
        RunConfig(llm_provider="openai")


def test_third_party_flag_only_for_claude_actually_in_use() -> None:
    assert RunConfig(level="paraphrase", llm_provider="claude").uses_third_party_llm is True
    assert RunConfig(level="paraphrase", llm_provider="ollama").uses_third_party_llm is False


def test_defaults_are_strict_redact_regex_and_spacy() -> None:
    cfg = RunConfig()
    assert cfg.strict is True
    assert cfg.academic is False
    assert cfg.level is ProtectionLevel.REDACT
    assert cfg.model == "en_core_web_trf"
    assert cfg.consistent is False
    assert cfg.gender_anonymize is False


def test_basic_is_strict_false() -> None:
    assert RunConfig(strict=False).strict is False


def test_academic_implies_strict() -> None:
    cfg = RunConfig(strict=False, academic=True)
    assert cfg.strict is True
    assert cfg == RunConfig(strict=True, academic=True)


def test_explicit_labels_imply_strict() -> None:
    cfg = RunConfig(strict=False, ner_labels={"PERSON"})
    assert cfg.strict is True
    assert cfg.ner_labels == frozenset({"PERSON"})


def test_level_accepts_the_string_value() -> None:
    assert RunConfig(level="aggregate", llm_provider="ollama").level is ProtectionLevel.AGGREGATE


def test_dp_applies_only_when_enabled_at_aggregate() -> None:
    cfg = RunConfig(level="aggregate", llm_provider="ollama", dp_enabled=True, dp_epsilon=0.5)
    dp = cfg.dp_config
    assert isinstance(dp, DPConfig)
    assert dp.epsilon == 0.5


def test_dp_is_ignored_below_aggregate() -> None:
    cfg = RunConfig(level="paraphrase", llm_provider="ollama", dp_enabled=True)
    assert cfg.dp_config is None


def test_dp_off_means_no_dp() -> None:
    assert RunConfig(level="aggregate", llm_provider="ollama").dp_config is None


def test_placeholder_mapping_order_does_not_matter() -> None:
    a = RunConfig(placeholders={"NAME": "<n>", "EMAIL": "<e>"})
    b = RunConfig(placeholders=(("EMAIL", "<e>"), ("NAME", "<n>")))
    assert a == b
    assert hash(a) == hash(b)


def test_config_is_a_usable_dict_key() -> None:
    cache = {RunConfig(workers=1): "one", RunConfig(workers=2): "two"}
    assert cache[RunConfig(workers=2)] == "two"


def test_any_field_change_changes_equality() -> None:
    base = RunConfig(level="aggregate", llm_provider="ollama")
    assert base != RunConfig(level="aggregate", llm_provider="ollama", class_size=31)
    assert base != RunConfig(level="aggregate", llm_provider="ollama", dp_enabled=True)
    assert base != RunConfig(level="aggregate", llm_provider="ollama", custom_patterns="keywords: []")


def test_claude_api_key_is_compared_but_never_shown() -> None:
    a = RunConfig(level="paraphrase", llm_provider="claude", claude_api_key="sk-one")
    b = RunConfig(level="paraphrase", llm_provider="claude", claude_api_key="sk-two")
    assert a != b
    assert "sk-one" not in repr(a)


class _NoDetections(BaseDetector):
    def detect(self, text: str) -> list:
        return []


def test_regex_only_config_builds_a_working_pipeline() -> None:
    cfg = RunConfig(model=None, placeholders={"EMAIL": "<mail>"})
    pipe = build_pipeline(cfg)
    out = list(pipe.anonymize_stream(["write to jan.jansen@example.org today"]))
    assert out == ["write to <mail> today"]


def test_spacy_spec_goes_through_the_detector_factory_with_resolved_labels() -> None:
    calls: list = []

    def factory(spec: str, labels) -> BaseDetector:
        calls.append((spec, frozenset(labels)))
        return _NoDetections()

    build_pipeline(RunConfig(model="en_core_web_lg"), detector_factory=factory)
    assert calls == [("en_core_web_lg", frozenset(STRICT_NER_LABELS))]


def test_no_model_never_calls_the_factory() -> None:
    def factory(spec: str, labels) -> BaseDetector:  # pragma: no cover - must not run
        raise AssertionError("factory called without a model")

    build_pipeline(RunConfig(model=None), detector_factory=factory)


def test_custom_patterns_text_reaches_the_pipeline() -> None:
    text = "keywords:\n  - {text: 'Project Zephyr', label: ORG}\n"
    cfg = RunConfig(model=None, custom_patterns=text, placeholders={"ORG": "<org>"})
    out = list(build_pipeline(cfg).anonymize_stream(["Project Zephyr is late"]))
    assert "Project Zephyr" not in out[0]
    assert "<org>" in out[0]


def test_load_custom_patterns_matches_yaml_schema() -> None:
    det = load_custom_patterns("keywords:\n  - {text: 'Zeta', label: ORG}\n")
    assert det is not None
    assert load_custom_patterns("") is not None


def test_build_llm_none_without_llm_levels() -> None:
    assert build_llm(RunConfig(level="redact", llm_provider="claude")) is None


def test_build_llm_claude_gets_model_and_no_key_by_default(monkeypatch) -> None:
    import anonymizer.llm.claude_backend as cb

    seen: dict = {}

    class _Fake:
        def __init__(self, model, api_key=None):
            seen["model"], seen["api_key"] = model, api_key

    monkeypatch.setattr(cb, "ClaudeBackend", _Fake)
    build_llm(RunConfig(level="paraphrase", llm_provider="claude", claude_model="m-1"))
    assert seen == {"model": "m-1", "api_key": None}


def test_build_llm_demo_flag_selects_simulator() -> None:
    from anonymizer.llm.demo_backend import DemoBackend

    backend = build_llm(RunConfig(level="flag", llm_provider="ollama", demo_llm=True))
    assert isinstance(backend, DemoBackend)


def test_only_run_config_parses_the_model_spec_grammar() -> None:
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    scanned = [
        *root.glob("*.py"),
        *root.glob("pages/*.py"),
        *root.glob("anonymizer/*.py"),
    ]
    prefix = re.compile(
        r'startswith\(\s*"(gliner:|presidio)"'
        r'|\b(model_spec|spec|model)\s*==\s*"(gliner_pii|presidio)"'
    )
    offenders = [
        p.relative_to(root).as_posix()
        for p in scanned
        if p.name != "run_config.py" and prefix.search(p.read_text(encoding="utf-8"))
    ]
    assert offenders == []
