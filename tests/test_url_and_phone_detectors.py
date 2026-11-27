from __future__ import annotations

import pytest

from anonymizer.detectors import PhoneNumberDetector, PIISpan, RegexDetector


def _url_matches(text: str) -> list[str]:
    spans = [s for s in RegexDetector(strict=True).detect(text) if s.label == "URL"]
    return [text[s.start:s.end] for s in spans]


def _phone_spans(
    detector: RegexDetector | PhoneNumberDetector, text: str
) -> list[PIISpan]:
    return [s for s in detector.detect(text) if s.label == "PHONE"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("see https://example.org/jan.", ["https://example.org/jan"]),
        ("Visit https://example.com/path, then leave.", ["https://example.com/path"]),
        ("Go to www.example.com; it works.", ["www.example.com"]),
        ("Link: https://example.com/x!", ["https://example.com/x"]),
        ("Really? https://example.com/q?", ["https://example.com/q"]),
        ("source: www.example.com: ok", ["www.example.com"]),
        ("www.example.com. New sentence.", ["www.example.com"]),
        ("https://example.com/a... end", ["https://example.com/a"]),
    ],
)
def test_url_excludes_trailing_punctuation(text: str, expected: list[str]) -> None:
    assert _url_matches(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("see 'https://example.com/a' please", ["https://example.com/a"]),
        ('see "https://example.com/a" now', ["https://example.com/a"]),
        ("(see https://example.com/x) and more", ["https://example.com/x"]),
        ("array [https://example.com/y] done", ["https://example.com/y"]),
        ("curly {https://example.com/z} done", ["https://example.com/z"]),
        ("angle <https://example.com/e> done", ["https://example.com/e"]),
        ("https://example.com/a) trailing", ["https://example.com/a"]),
    ],
)
def test_url_excludes_unbalanced_closing_quotes_and_brackets(
    text: str, expected: list[str]
) -> None:
    assert _url_matches(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "https://en.wikipedia.org/wiki/Foo_(bar) ok",
            ["https://en.wikipedia.org/wiki/Foo_(bar)"],
        ),
        ("parens https://example.com/a(b)c end", ["https://example.com/a(b)c"]),
        ("https://example.com/a..b middle", ["https://example.com/a..b"]),
        ("https://example.com/path?a=1&b=2, ok", ["https://example.com/path?a=1&b=2"]),
        ("Log in at www.example.com:8443/x now", ["www.example.com:8443/x"]),
        ("https://example.com", ["https://example.com"]),
        ("www.example.net and https://example.org.", ["www.example.net", "https://example.org"]),
    ],
)
def test_url_keeps_interior_punctuation_and_balanced_groups(
    text: str, expected: list[str]
) -> None:
    assert _url_matches(text) == expected


def test_url_stops_at_absurd_punctuation_run() -> None:
    text = "www.example" + "!" * 500 + "b"
    assert _url_matches(text) == ["www.example"]


def test_url_fix_reaches_the_regex_only_pipeline() -> None:
    from anonymizer.pipeline import AnonymizationPipeline

    pipe = AnonymizationPipeline(spacy_model=None, strict=True)
    out = pipe.anonymize("see https://example.org/jan.")
    assert out == "see [URL]."


def test_phone_default_region_national_format() -> None:
    pytest.importorskip("phonenumbers")
    text = "Ring the office on 0161 496 0123 as agreed."
    spans = _phone_spans(PhoneNumberDetector(), text)
    assert [(s.start, s.end) for s in spans] == [(19, 32)]
    assert text[19:32] == "0161 496 0123"


def test_phone_other_region_needs_its_code() -> None:
    pytest.importorskip("phonenumbers")
    text = "Call 691 234 5678 as agreed."
    assert _phone_spans(PhoneNumberDetector(), text) == []
    spans = _phone_spans(PhoneNumberDetector(regions=("GB", "GR")), text)
    assert [text[s.start:s.end] for s in spans] == ["691 234 5678"]


def test_phone_mobile_compact_format() -> None:
    pytest.importorskip("phonenumbers")
    spans = _phone_spans(PhoneNumberDetector(regions=("GR",)), "his number is 6912345678 ok")
    assert [s.start for s in spans] == [14]
    assert all(s.label == "PHONE" for s in spans)


@pytest.mark.parametrize(
    "number",
    [
        "+44 161 496 0123",
        "0044 20 7946 0123",
        "+33 1 99 00 12 34",
        "+1 415 555 0123",
        "+44 20 7946 0958",
        "+49 30 23125 123",
    ],
)
def test_phone_international_formats(number: str) -> None:
    pytest.importorskip("phonenumbers")
    text = f"Call {number} tomorrow"
    spans = _phone_spans(PhoneNumberDetector(), text)
    assert [text[s.start:s.end] for s in spans] == [number]


def test_phone_ignores_short_digit_runs() -> None:
    pytest.importorskip("phonenumbers")
    assert _phone_spans(PhoneNumberDetector(), "row 123456 has no phone") == []


def test_phone_deduplicates_across_regions() -> None:
    pytest.importorskip("phonenumbers")
    text = "Tel: +44 20 7946 0958 thanks"
    detector = PhoneNumberDetector(regions=("GB", "US", "DE"))
    spans = _phone_spans(detector, text)
    assert [(s.start, s.end) for s in spans] == [(5, 21)]


def test_union_keeps_regex_recall_on_messy_numbers() -> None:
    pytest.importorskip("phonenumbers")
    text = "call +44 20 7946 09 please"
    regex = RegexDetector(strict=True)
    lib = PhoneNumberDetector()

    assert _phone_spans(lib, text) == []
    regex_spans = _phone_spans(regex, text)
    assert [text[s.start:s.end] for s in regex_spans] == ["+44 20 7946 09"]
    union = regex_spans + _phone_spans(lib, text)
    assert any(s.start == 5 and s.end == 19 for s in union)


def test_union_adds_formats_only_the_library_recognises() -> None:
    pytest.importorskip("phonenumbers")
    text = "UK office 020 7946 0958 said"
    regex = RegexDetector(strict=True)
    lib = PhoneNumberDetector()

    assert _phone_spans(regex, text) == []
    spans = _phone_spans(lib, text)
    assert [text[s.start:s.end] for s in spans] == ["020 7946 0958"]
    union = _phone_spans(regex, text) + spans
    assert any(s.start == 10 and s.end == 23 for s in union)


def test_phone_library_reaches_the_pipeline() -> None:
    pytest.importorskip("phonenumbers")
    from anonymizer.pipeline import AnonymizationPipeline

    pipe = AnonymizationPipeline(spacy_model=None, strict=True)
    assert pipe._phone_detector is not None
    out = pipe.anonymize("call +44 20 7946 0958 now")
    assert out == "call [PHONE] now"


def test_phone_library_stays_out_of_basic_mode() -> None:
    pytest.importorskip("phonenumbers")
    from anonymizer.pipeline import AnonymizationPipeline

    pipe = AnonymizationPipeline(spacy_model=None)
    assert pipe._phone_detector is None
    out = pipe.anonymize("call +44 20 7946 0958 now")
    assert out == "call +44 20 7946 0958 now"


def test_phone_pipeline_union_keeps_regex_recall() -> None:
    pytest.importorskip("phonenumbers")
    from anonymizer.pipeline import AnonymizationPipeline

    pipe = AnonymizationPipeline(spacy_model=None, strict=True)
    out = pipe.anonymize("call +44 20 7946 09 please")
    assert out == "call [PHONE] please"


def test_phone_pipeline_merges_overlapping_regex_and_library_spans() -> None:
    pytest.importorskip("phonenumbers")
    from anonymizer.pipeline import AnonymizationPipeline

    pipe = AnonymizationPipeline(spacy_model=None, strict=True)
    out = pipe.anonymize("tel +44 20 7946 0958 bye")
    assert out == "tel [PHONE] bye"


def test_pipeline_degrades_to_regex_only_without_phonenumbers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    from anonymizer.pipeline import AnonymizationPipeline

    monkeypatch.setitem(sys.modules, "phonenumbers", None)
    pipe = AnonymizationPipeline(spacy_model=None, strict=True)
    assert pipe._phone_detector is None
    out = pipe.anonymize("call +44 20 7946 09 please")
    assert out == "call [PHONE] please"


def test_pipeline_uses_phone_library_when_available() -> None:
    pytest.importorskip("phonenumbers")
    from anonymizer.detectors import PhoneNumberDetector
    from anonymizer.pipeline import AnonymizationPipeline

    pipe = AnonymizationPipeline(spacy_model=None, strict=True)
    assert isinstance(pipe._phone_detector, PhoneNumberDetector)
    assert pipe._phone_detector in pipe._detectors
