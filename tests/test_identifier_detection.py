from __future__ import annotations

import time

import pytest

from anonymizer.detectors import PIISpan, RegexDetector, find_ibans
from anonymizer.replacer import PIIReplacer, PseudonymAssigner

MODES = [
    pytest.param({}, id="basic"),
    pytest.param({"strict": True}, id="strict"),
    pytest.param({"academic": True}, id="academic"),
]


def _redact(text: str, **mode) -> str:
    return PIIReplacer().replace(text, RegexDetector(**mode).detect(text))[0]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "iban",
    [
        "GB76 DEMO 7717 9516 1754 12",
        "IE59 DEMO 9000 1397 3897 78",
        "GB82 WEST 1234 5698 7654 32",
        "GB82WEST12345698765432",
        "IE29AIBK93115212345678",
    ],
)
def test_iban_is_redacted_whole_in_every_mode(iban: str, mode: dict) -> None:
    text = f"Please refund {iban}, account holder [NAME]."
    out = _redact(text, **mode)
    assert out == "Please refund [ID], account holder [NAME]."


def test_iban_span_stops_at_the_country_length() -> None:
    text = "IBAN GB82 WEST 1234 5698 7654 32 AB please"
    (span,) = find_ibans(text)
    assert text[span.start:span.end] == "GB82 WEST 1234 5698 7654 32"


def test_iban_with_a_wrong_check_digit_is_not_an_iban() -> None:
    assert find_ibans("GB83 WEST 1234 5698 7654 32") == []


def test_iban_after_a_failed_candidate_is_still_found() -> None:
    text = "ref XY12 GB82 WEST 1234 5698 7654 32"
    (span,) = find_ibans(text)
    assert text[span.start:span.end] == "GB82 WEST 1234 5698 7654 32"


@pytest.mark.parametrize("mode", MODES)
def test_prefixed_student_and_staff_numbers(mode: dict) -> None:
    assert _redact("Grades S-48722 and E-86490.", **mode) == "Grades [ID] and [ID]."


def test_prefixed_id_needs_a_whole_token() -> None:
    assert RegexDetector().detect("x-S-48722y") == []


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("nino", ["QQ 41 48 79 A", "QQ414879A"])
def test_uk_national_insurance_number(nino: str, mode: dict) -> None:
    assert _redact(f"NI number {nino}, thanks", **mode) == "NI number [ID], thanks"


@pytest.mark.parametrize("date", ["2026-07-10", "10/07/2026", "10.07.2026", "3/7/26"])
def test_numeric_dates_in_strict(date: str) -> None:
    assert _redact(f"Moved from {date} to later.", strict=True) == "Moved from [DATE] to later."


def test_dates_stay_in_basic_mode() -> None:
    assert _redact("Moved from 2026-07-10 to later.") == "Moved from 2026-07-10 to later."


def test_mixed_separators_are_not_a_date() -> None:
    assert _redact("Version 10.07/2026 shipped", strict=True) == "Version 10.07/2026 shipped"


@pytest.mark.parametrize("mode", MODES)
def test_internationalised_email_local_part(mode: dict) -> None:
    assert _redact("Write to Zoë@example.org today", **mode) == "Write to [EMAIL] today"


def test_email_regex_is_linear_on_long_runs() -> None:
    detector = RegexDetector(strict=True)
    start = time.perf_counter()
    detector.detect("a" * 200_000)
    assert time.perf_counter() - start < 2.0


def test_dotted_degrees_in_academic_mode() -> None:
    assert _redact("B.Sc. and M.A. degrees", academic=True) == "[PROGRAM] and [PROGRAM] degrees"


def test_iban_wins_over_course_code_in_academic_mode() -> None:
    assert _redact("Pay GB76 DEMO 7717 9516 1754 12 now", academic=True) == "Pay [ID] now"


def test_touching_spans_with_different_labels_stay_apart() -> None:
    text = "Ada123456"
    out, merged = PIIReplacer().replace(text, [PIISpan(0, 3, "NAME"), PIISpan(3, 9, "ID")])
    assert out == "[NAME][ID]"
    assert [s.label for s in merged] == ["NAME", "ID"]


def test_touching_spans_with_one_label_merge() -> None:
    out, merged = PIIReplacer().replace("JanVries", [PIISpan(0, 3, "NAME"), PIISpan(3, 8, "NAME")])
    assert out == "[NAME]"
    assert merged == [PIISpan(0, 8, "NAME")]


def _tokens(*names: str) -> list[str]:
    assigner = PseudonymAssigner()
    return [assigner.assign("NAME", n)[0] for n in names]


def test_surname_turns_ambiguous_after_a_second_full_name() -> None:
    assert _tokens("de Vries", "Jan de Vries", "Piet de Vries", "de Vries") == [
        "NAME_1", "NAME_1", "NAME_2", "NAME_3",
    ]


def test_surname_turns_ambiguous_in_the_other_order_too() -> None:
    assert _tokens("de Vries", "Piet de Vries", "Jan de Vries", "de Vries", "Vries") == [
        "NAME_1", "NAME_1", "NAME_2", "NAME_3", "NAME_3",
    ]


@pytest.mark.parametrize("first", ["Vries", "de Vries"])
def test_bare_surname_first_links_like_a_tussenvoegsel_surname(first: str) -> None:
    assert _tokens(first, "Jan de Vries") == ["NAME_1", "NAME_1"]
