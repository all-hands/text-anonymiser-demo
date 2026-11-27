from __future__ import annotations

import pytest

import anonymize
from anonymizer.dp import DPConfig
from anonymizer.pipeline import ProtectionLevel
from anonymizer.replacer import DEFAULT_PLACEHOLDERS
from anonymizer.run_config import RunConfig


def _cfg(*flags: str) -> RunConfig:
    argv = ["-i", "in.txt", "-o", "out.txt", *flags]
    return anonymize.config_from_args(anonymize.build_parser().parse_args(argv))


def test_defaults_match_the_cli_contract() -> None:
    cfg = _cfg()
    assert cfg.model == "en_core_web_trf"
    assert cfg.strict is True and cfg.academic is False
    assert cfg.ner_labels is None
    assert cfg.level is ProtectionLevel.REDACT
    assert cfg.llm_provider == "ollama"
    assert cfg.consistent is False
    assert cfg.gender_anonymize is False
    assert cfg.dp_config is None
    assert cfg.custom_patterns is None
    assert dict(cfg.placeholders) == dict(sorted(DEFAULT_PLACEHOLDERS.items()))


def test_no_ner_means_no_model() -> None:
    assert _cfg("--no-ner").model is None


def test_basic_turns_strict_off() -> None:
    assert _cfg("--basic").strict is False


def test_academic_is_strict_and_academic() -> None:
    cfg = _cfg("--academic")
    assert cfg.strict is True and cfg.academic is True


def test_entities_become_upper_cased_labels_in_strict_mode() -> None:
    cfg = _cfg("--entities", "person, org")
    assert cfg.ner_labels == frozenset({"PERSON", "ORG"})
    assert cfg.strict is True


@pytest.mark.parametrize("level", ["flag", "paraphrase", "aggregate"])
def test_level_flag_maps_to_protection_level(level: str) -> None:
    assert _cfg("--level", level).level is ProtectionLevel(level)


def test_save_map_turns_consistent_on() -> None:
    assert _cfg("--save-map", "map.json").consistent is True
    assert _cfg("--consistent").consistent is True


def test_dp_flags_build_dp_config_only_at_aggregate() -> None:
    dp = _cfg(
        "--level", "aggregate", "--dp", "--epsilon", "0.5", "--delta", "0.0",
        "--min-group-size", "4", "--dp-seed", "7",
    ).dp_config
    assert isinstance(dp, DPConfig)
    assert (dp.epsilon, dp.min_group_size, dp.seed) == (0.5, 4, 7)

    assert _cfg("--level", "flag", "--dp").dp_config is None


def test_placeholder_flags_override_defaults() -> None:
    cfg = _cfg("--name-placeholder", "<person>")
    assert cfg.placeholder_map["NAME"] == "<person>"
    assert cfg.placeholder_map["EMAIL"] == DEFAULT_PLACEHOLDERS["EMAIL"]


def test_model_spec_passes_through_unparsed() -> None:
    assert _cfg("--model", "gliner:urchade/gliner_multi_pii-v1").model == (
        "gliner:urchade/gliner_multi_pii-v1"
    )
    assert _cfg("--model", "presidio:en_core_web_lg").model == "presidio:en_core_web_lg"


def test_patterns_file_is_read_into_the_config(tmp_path) -> None:
    path = tmp_path / "patterns.yaml"
    path.write_text("keywords:\n  - {text: 'Zeta', label: ORG}\n", encoding="utf-8")
    cfg = _cfg("--patterns-file", str(path))
    assert cfg.custom_patterns == path.read_text(encoding="utf-8")


def test_claude_provider_with_paraphrase_is_a_legal_config() -> None:
    cfg = _cfg("--level", "paraphrase", "--llm-provider", "claude")
    assert cfg.uses_third_party_llm is True


def test_args_to_pipeline_end_to_end_regex_only(tmp_path) -> None:
    from anonymizer.run_config import build_pipeline

    pipe = build_pipeline(_cfg("--no-ner", "--email-placeholder", "<mail>"))
    out = list(pipe.anonymize_stream(["write to jan.jansen@example.org today"]))
    assert out == ["write to <mail> today"]
