from __future__ import annotations

from anonymizer.llm.base import BaseLLMBackend
from anonymizer.pipeline import AnonymizationPipeline, CorpusRun, ProtectionLevel

TEXT = (
    "Mail jane@example.org about the grade.\n"
    "\n"
    "No personal data in this one.\n"
    "\n"
    "\n"
    "Write to bob@example.org or jan@example.nl."
)


class _ConstantLLM(BaseLLMBackend):
    def complete(self, system_prompt: str, user_prompt: str) -> str:
        return "0.9"


class _RewriteLLM(BaseLLMBackend):
    def complete(self, system_prompt: str, user_prompt: str) -> str:
        return "REWRITTEN"


def _redact_pipeline() -> AnonymizationPipeline:
    return AnonymizationPipeline(spacy_model=None)


def test_run_text_returns_a_typed_run() -> None:
    run = _redact_pipeline().run_text(TEXT)

    assert isinstance(run, CorpusRun)
    assert run.level is ProtectionLevel.REDACT
    assert run.text == (
        "Mail [EMAIL] about the grade.\n"
        "\n"
        "No personal data in this one.\n"
        "\n"
        "\n"
        "Write to [EMAIL] or [EMAIL]."
    )


def test_run_text_output_matches_anonymize_text() -> None:
    pipe = _redact_pipeline()
    run = pipe.run_text(TEXT)
    text, stats = pipe.anonymize_text(TEXT)

    assert run.text == text
    assert run.stats.total_lines == stats.total_lines == 6
    assert run.stats.redactions_by_label == stats.redactions_by_label


def test_records_are_one_per_non_blank_line_with_real_pii() -> None:
    run = _redact_pipeline().run_text(TEXT)

    assert [r.line_number for r in run.records] == [1, 3, 6]
    assert [r.anonymized for r in run.records] == [
        "Mail [EMAIL] about the grade.",
        "No personal data in this one.",
        "Write to [EMAIL] or [EMAIL].",
    ]
    assert [r.pii_labels for r in run.records] == [["EMAIL"], [], ["EMAIL"]]
    assert [r.pii_count for r in run.records] == [1, 0, 2]
    assert all(r.level == "redact" for r in run.records)
    assert all(r.risk_score is None for r in run.records)


def test_flag_risk_assessments_stay_one_per_input_line_with_blanks() -> None:
    pipe = AnonymizationPipeline(
        spacy_model=None, level=ProtectionLevel.FLAG, llm=_ConstantLLM(),
    )
    run = pipe.run_text(TEXT)

    assert len(run.stats.risk_assessments) == len(TEXT.splitlines()) == 6
    assert [a.score for a in run.stats.risk_assessments] == [0.9, 0.0, 0.9, 0.0, 0.0, 0.9]
    assert [r.risk_score for r in run.records] == [0.9, 0.9, 0.9]
    assert run.records[2].pii_labels == ["EMAIL"]
    assert run.records[2].pii_count == 2


def test_paraphrase_records_carry_the_rewrite_and_keep_line_alignment() -> None:
    pipe = AnonymizationPipeline(
        spacy_model=None, level=ProtectionLevel.PARAPHRASE, llm=_RewriteLLM(),
    )
    run = pipe.run_text(TEXT)

    assert run.text.split("\n") == ["REWRITTEN", "", "REWRITTEN", "", "", "REWRITTEN"]
    assert len(run.stats.paraphrase_results) == 6
    assert [r.anonymized for r in run.records] == ["REWRITTEN"] * 3
    assert [r.paraphrased for r in run.records] == ["REWRITTEN"] * 3
    assert [r.pii_count for r in run.records] == [1, 0, 2]


def test_include_original_carries_each_input_line() -> None:
    run = _redact_pipeline().run_text(TEXT, include_original=True)

    assert [r.original for r in run.records] == [
        "Mail jane@example.org about the grade.",
        "No personal data in this one.",
        "Write to bob@example.org or jan@example.nl.",
    ]


def test_records_are_empty_for_blank_only_input() -> None:
    run = _redact_pipeline().run_text("\n\n   \n")

    assert run.records == []
    assert run.stats.blank_lines == 3


def test_structured_records_match_the_run_object_at_every_level() -> None:
    cases = [
        (ProtectionLevel.REDACT, None),
        (ProtectionLevel.FLAG, _ConstantLLM()),
        (ProtectionLevel.PARAPHRASE, _RewriteLLM()),
    ]
    for level, llm in cases:
        pipe = AnonymizationPipeline(spacy_model=None, level=level, llm=llm)
        run = pipe.run_text(TEXT, include_original=True)
        records, stats = pipe.anonymize_structured(TEXT, include_original=True)

        assert records == run.records, level
        assert stats.risk_assessments == run.stats.risk_assessments, level
        assert stats.paraphrase_results == run.stats.paraphrase_results, level


def test_structured_paraphrase_results_are_one_per_input_line() -> None:
    pipe = AnonymizationPipeline(
        spacy_model=None, level=ProtectionLevel.PARAPHRASE, llm=_RewriteLLM(),
    )
    _, stats = pipe.anonymize_structured(TEXT)

    assert len(stats.paraphrase_results) == len(TEXT.splitlines()) == 6
    assert stats.paraphrase_results[1].paraphrased == ""


def test_structured_records_report_pii_labels() -> None:
    records, _ = _redact_pipeline().anonymize_structured(TEXT)

    assert [r.pii_labels for r in records] == [["EMAIL"], [], ["EMAIL"]]
    assert [r.pii_count for r in records] == [1, 0, 2]
