from __future__ import annotations

import pytest

from anonymizer.compliance import ComplianceOptions
from anonymizer.pipeline import ProtectionLevel
from anonymizer.run_config import RunConfig
from app_catalogues import (
    DETECTION_MODES,
    GLINER_MODELS,
    LEVEL_CHOICES,
    LEVEL_DESCRIPTIONS,
    RECOMMENDED_OLLAMA_MODELS,
    REGEX_ONLY_LABEL,
    SPACY_MODELS,
    default_source_color,
    is_chat_model,
)
from app_review import (
    ACTIONS,
    APPROVE,
    EDIT,
    SUPPRESS,
    ReviewStore,
    decision_key,
    parse_decision_key,
)
from app_settings import (
    SidebarSettings,
    UIOptions,
    llm_destination,
    parse_whitelist,
    privacy_caption,
)


def test_decision_keys_keep_the_session_layout() -> None:
    assert decision_key("sample_txt", 3) == "sample_txt_3"
    assert parse_decision_key("sample_txt_3") == ("sample_txt", 3)
    assert parse_decision_key("a_1_12") == ("a_1", 12)


def test_parse_rejects_keys_without_an_index() -> None:
    assert parse_decision_key("nounderscore") is None
    assert parse_decision_key("file_") is None
    assert parse_decision_key("file_x") is None


def test_record_then_get_round_trips_into_the_mapping() -> None:
    state: dict[str, dict] = {}
    store = ReviewStore(state)
    store.record("f", 2, EDIT, original="raw line", edited="edited line")
    assert state == {"f_2": {"action": EDIT, "text": "edited line"}}
    decision = store.get("f", 2)
    assert decision is not None and decision.action == EDIT
    assert decision.text == "edited line"
    assert store.get("f", 9) is None


def test_record_keeps_the_original_unless_editing() -> None:
    state: dict[str, dict] = {}
    store = ReviewStore(state)
    store.record("f", 0, APPROVE, original="keep me", edited="ignored")
    store.record("f", 1, SUPPRESS, original="drop me", edited="ignored")
    assert state["f_0"]["text"] == "keep me"
    assert state["f_1"]["text"] == "drop me"


def test_suppressed_count_is_exact_on_prefix_collisions() -> None:
    store = ReviewStore({})
    store.record("a_1", 0, SUPPRESS, original="x", edited="x")
    store.record("a_1", 4, SUPPRESS, original="x", edited="x")
    store.record("a", 0, APPROVE, original="x", edited="x")
    store.record("a", 1, SUPPRESS, original="x", edited="x")
    store.record("ab", 2, SUPPRESS, original="x", edited="x")
    assert store.suppressed_count("a") == 1
    assert store.suppressed_count("a_1") == 2
    assert store.suppressed_count("ab") == 1
    assert store.suppressed_count("missing") == 0


def test_reviewed_lines_applies_each_action() -> None:
    lines = ["one", "two", "three", "four"]
    state: dict[str, dict] = {}
    store = ReviewStore(state)
    store.record("f", 0, APPROVE, original="one", edited="")
    store.record("f", 1, SUPPRESS, original="two", edited="")
    store.record("f", 2, EDIT, original="three", edited="THREE")
    assert store.reviewed_lines("f", lines) == ["one", "THREE", "four"]


def test_reviewed_lines_ignores_other_files_decisions() -> None:
    store = ReviewStore({})
    store.record("a_1", 0, SUPPRESS, original="x", edited="")
    assert store.reviewed_lines("a", ["keep"]) == ["keep"]


def test_actions_are_the_radio_options_in_order() -> None:
    assert ACTIONS == ("Approve", "Edit", "Suppress")


def test_compliance_options_mirror_the_sidebar_choices() -> None:
    ui = UIOptions(
        gen_provenance=True,
        gen_ropa=False,
        institution="Example U",
        controller_address="1 Square",
        dpo_contact="dpo@example.org",
        responsible_party="someone",
    )
    assert ui.compliance_options() == ComplianceOptions(
        provenance=True,
        ropa=False,
        institution="Example U",
        controller_address="1 Square",
        dpo_contact="dpo@example.org",
    )


def test_sidebar_settings_hold_a_run_config_and_ui_options() -> None:
    run = RunConfig(model=None, level=ProtectionLevel.REDACT)
    settings = SidebarSettings(run=run, ui=UIOptions(top_n=7))
    assert settings.run is run
    assert settings.ui.top_n == 7
    assert settings.ui.whitelist == frozenset()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Springfield\nMBA", {"springfield", "mba"}),
        ("  Alpha , beta,,GAMMA  ", {"alpha", "beta", "gamma"}),
        ("", set()),
        (" \n , ", set()),
    ],
)
def test_whitelist_is_lower_cased_and_split_on_commas_and_lines(
    text: str, expected: set[str]
) -> None:
    assert parse_whitelist(text) == frozenset(expected)


def test_redact_never_mentions_a_destination() -> None:
    text = privacy_caption(
        ProtectionLevel.REDACT, "claude", demo_mode=False, ollama_url="http://x"
    )
    assert "Processing runs on the **server hosting this app**" in text
    assert "does not go to any external service" in text


def test_paraphrase_names_the_third_party_api_for_claude() -> None:
    text = privacy_caption(
        ProtectionLevel.PARAPHRASE, "claude", demo_mode=False, ollama_url="http://x"
    )
    assert "**redacted** text" in text
    assert "Anthropic's API (a third party)" in text


def test_demo_mode_describes_the_simulator_not_the_network() -> None:
    assert llm_destination("ollama", demo_mode=True, ollama_url="http://x") == (
        "a built-in simulator inside this app (no network call)"
    )


def test_ollama_destination_shows_the_server_configured_url() -> None:
    assert llm_destination("ollama", demo_mode=False, ollama_url="http://ollama:11434") == (
        "the Ollama server this app is configured with (`http://ollama:11434`)"
    )


def test_no_llm_provider_means_no_destination() -> None:
    assert llm_destination(None, demo_mode=False, ollama_url="http://x") is None


def test_level_choices_cover_every_protection_level_in_order() -> None:
    assert list(LEVEL_CHOICES) == ["Redact", "Flag", "Paraphrase", "Aggregate"]
    assert set(LEVEL_CHOICES.values()) == set(ProtectionLevel)


def test_every_level_has_sidebar_copy() -> None:
    assert set(LEVEL_DESCRIPTIONS) == set(ProtectionLevel)
    assert all(text.strip() for text in LEVEL_DESCRIPTIONS.values())


def test_spacy_choices_end_with_regex_only_as_none() -> None:
    assert SPACY_MODELS[REGEX_ONLY_LABEL] is None
    installed = [m for m in SPACY_MODELS.values() if m is not None]
    assert installed == ["en_core_web_trf", "en_core_web_lg", "en_core_web_md"]


def test_gliner_catalogue_points_at_hugging_face_ids() -> None:
    assert GLINER_MODELS and all("/" in hf_id for hf_id in GLINER_MODELS.values())


def test_detection_modes_are_the_radio_options() -> None:
    assert DETECTION_MODES == ["Strict", "Academic", "Basic (names + obvious identifiers)"]


def test_recommended_models_carry_the_table_columns() -> None:
    for tag, info in RECOMMENDED_OLLAMA_MODELS.items():
        assert {"params", "vram", "family", "note"} <= set(info), tag


@pytest.mark.parametrize(
    ("model", "chat"),
    [
        ("llama3.1", True),
        ("gemma4:e4b", True),
        ("nomic-embed-text", False),
        ("mxbai-embed-large", False),
        ("BGE-large", False),
    ],
)
def test_embedding_only_models_are_not_chat_models(model: str, chat: bool) -> None:
    assert is_chat_model(model) is chat


def test_source_colour_matches_a_known_label_and_falls_back() -> None:
    assert default_source_color("Discussion Forum") == "#5B9BD5"
    assert default_source_color("unlisted group") == "#62808D"


def test_source_colour_ignores_the_year_in_a_label() -> None:
    assert default_source_color("Peer Review Round 2031") == "#D17B58"
    assert default_source_color("Peer Review Round 2032") == "#D17B58"
    assert default_source_color("peer review round 2040-2041") == "#D17B58"
