from __future__ import annotations

from anonymizer import pseudonym_map
from anonymizer import replacer as replacer_module
from anonymizer.detectors import BaseDetector, PIISpan
from anonymizer.pipeline import AnonymizationPipeline
from anonymizer.replacer import (
    PIIReplacer,
    PseudonymAssigner,
    RedactionKey,
    format_token,
    load_pseudonym_map,
    save_pseudonym_map,
)


class RuleDetector(BaseDetector):
    def __init__(self, *rules: tuple[str, str]) -> None:
        self.rules = rules

    def detect(self, text: str) -> list[PIISpan]:
        spans: list[PIISpan] = []
        for needle, label in self.rules:
            start = text.find(needle)
            if start >= 0:
                spans.append(PIISpan(start, start + len(needle), label))
        return spans


def _triples(spans: list[PIISpan]) -> list[tuple[int, int, str]]:
    return [(s.start, s.end, s.label) for s in spans]


def test_replace_merges_overlaps_and_returns_the_merged_spans() -> None:
    text = "Jan de Vries and Vries"
    spans = [
        PIISpan(0, 3, "NAME"),
        PIISpan(2, 12, "NAME"),
        PIISpan(17, 22, "NAME"),
    ]
    redacted, merged = PIIReplacer().replace(text, spans)
    assert redacted == "[NAME] and [NAME]"
    assert _triples(merged) == [(0, 12, "NAME"), (17, 22, "NAME")]


def test_keep_drops_spans_before_substitution_and_from_the_result() -> None:
    text = "Amsterdam and Jan"
    spans = [PIISpan(0, 9, "LOCATION"), PIISpan(14, 17, "NAME")]
    redacted, merged = PIIReplacer().replace(
        text, spans, keep=lambda span: span.label != "LOCATION"
    )
    assert redacted == "Amsterdam and [NAME]"
    assert _triples(merged) == [(14, 17, "NAME")]


def test_no_surviving_spans_returns_the_text_unchanged() -> None:
    text = "nothing to see"
    assert PIIReplacer().replace(text, []) == (text, [])
    assert PIIReplacer().replace(
        text, [PIISpan(0, 7, "NAME")], keep=lambda span: False
    ) == (text, [])


def test_token_for_supplies_replacement_and_none_falls_back_to_placeholder() -> None:
    text = "Jan and she"
    spans = [PIISpan(0, 3, "NAME"), PIISpan(8, 11, "PRONOUN")]

    def token_for(span: PIISpan, original: str) -> str | None:
        return "<<X>>" if span.label == "NAME" else None

    redacted, merged = PIIReplacer().replace(text, spans, token_for=token_for)
    assert redacted == "<<X>> and [PRONOUN]"
    assert _triples(merged) == [(0, 3, "NAME"), (8, 11, "PRONOUN")]


def test_token_for_receives_the_original_text_of_each_merged_span() -> None:
    seen: list[tuple[str, str]] = []

    def token_for(span: PIISpan, original: str) -> str | None:
        seen.append((span.label, original))
        return None

    PIIReplacer().replace("Jan met Piet", [PIISpan(0, 3, "NAME"), PIISpan(8, 12, "NAME")],
                          token_for=token_for)
    assert seen == [("NAME", "Jan"), ("NAME", "Piet")]


def test_format_token_is_the_single_grammar_for_both_modes() -> None:
    assert format_token("NAME", 1, padded=False) == "NAME_1"
    assert format_token("NAME", 1, padded=True) == "NAME_01"
    assert format_token("NAME", 12, padded=True) == "NAME_12"
    assert format_token("NAME", 100, padded=True) == "NAME_100"
    assert format_token("EMAIL", 3, padded=False) == "EMAIL_3"


def test_redaction_key_numbers_per_label_and_ignores_case() -> None:
    key = RedactionKey()
    assert key.identifier("NAME", "Jan") == "NAME_01"
    assert key.identifier("NAME", "JAN") == "NAME_01"
    assert key.identifier("EMAIL", "jan@example.org") == "EMAIL_01"
    assert key.identifier("NAME", "Piet") == "NAME_02"
    assert key.forward == {
        "NAME_01": "Jan",
        "EMAIL_01": "jan@example.org",
        "NAME_02": "Piet",
    }


def test_redaction_key_token_for_never_falls_back_to_a_placeholder() -> None:
    key = RedactionKey()
    assert key.token_for(PIISpan(0, 2, "PRONOUN"), "she") == "[PRONOUN_01]"


def _pipeline(*, consistent: bool) -> AnonymizationPipeline:
    pipe = AnonymizationPipeline(spacy_model=None, consistent=consistent)
    pipe._detectors = [RuleDetector(("Jan", "NAME"), ("Piet", "NAME"))]
    return pipe


def test_key_mode_emits_padded_identifiers_and_the_key() -> None:
    redacted, stats = _pipeline(consistent=False).anonymize_text(
        "Jan met Piet.\nJan weer.\nPiet.", build_key=True
    )
    assert redacted.splitlines() == [
        "[NAME_01] met [NAME_02].",
        "[NAME_01] weer.",
        "[NAME_02].",
    ]
    assert stats.redaction_key == {"NAME_01": "Jan", "NAME_02": "Piet"}


def test_consistent_mode_keeps_plain_tokens_even_when_a_key_is_requested() -> None:
    redacted, stats = _pipeline(consistent=True).anonymize_text(
        "Jan met Piet.\nJan weer.", build_key=True
    )
    assert redacted.splitlines() == ["[NAME_1] met [NAME_2].", "[NAME_1] weer."]
    assert stats.redaction_key == {"NAME_1": "Jan", "NAME_2": "Piet"}
    assert stats.pseudonym_map == {"NAME_1": "Jan", "NAME_2": "Piet"}


def test_key_mode_is_off_by_default() -> None:
    _, stats = _pipeline(consistent=False).anonymize_text("Jan met Piet.")
    assert stats.redaction_key == {}


def test_map_persistence_is_reexported_unchanged_from_replacer() -> None:
    assert replacer_module.save_pseudonym_map is pseudonym_map.save_pseudonym_map
    assert replacer_module.load_pseudonym_map is pseudonym_map.load_pseudonym_map
    assert replacer_module.MAP_FORMAT == pseudonym_map.MAP_FORMAT


def test_map_module_round_trips_without_the_replacer(tmp_path) -> None:
    assigner = PseudonymAssigner()
    assigner.assign("NAME", "Jan de Vries")
    document = assigner.to_document()

    plain = tmp_path / "map.json"
    save_pseudonym_map(plain, document)
    assert load_pseudonym_map(plain) == document

    sealed = tmp_path / "map.enc"
    save_pseudonym_map(sealed, document, password="hunter2")
    assert load_pseudonym_map(sealed, password="hunter2") == document
    blob = pseudonym_map.encrypt_map_bytes(b'{"x": 1}', "pw")
    assert pseudonym_map.decrypt_map_bytes(blob, "pw") == b'{"x": 1}'
