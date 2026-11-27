from __future__ import annotations

from anonymizer.llm.base import BaseLLMBackend
from anonymizer.pipeline import AnonymizationPipeline, ProtectionLevel
from anonymizer.quasi_identifiers import RiskAssessment
from anonymizer.report import _flagged_table


class _ConstantLLM(BaseLLMBackend):
    def complete(self, system_prompt: str, user_prompt: str) -> str:
        return "0.9"


TEXT = (
    "The lectures were fine.\n"
    "\n"
    "The feedback arrived late.\n"
    "\n"
    "\n"
    "The marking felt unfair."
)


def _flag_pipeline() -> AnonymizationPipeline:
    return AnonymizationPipeline(
        spacy_model=None,
        level=ProtectionLevel.FLAG,
        llm=_ConstantLLM(),
    )


def test_structured_risk_assessments_are_one_per_input_line() -> None:
    records, stats = _flag_pipeline().anonymize_structured(TEXT)

    assert len(stats.risk_assessments) == len(TEXT.splitlines()) == 6
    assert len(records) == 3
    for idx in (1, 3, 4):
        assert stats.risk_assessments[idx] == RiskAssessment(score=0.0, flags=[])
    for idx in (0, 2, 5):
        assert stats.risk_assessments[idx].score == 0.9


def test_structured_records_still_carry_their_own_scores() -> None:
    records, _ = _flag_pipeline().anonymize_structured(TEXT)

    assert [r.line_number for r in records] == [1, 3, 6]
    assert [r.risk_score for r in records] == [0.9, 0.9, 0.9]


def test_flag_table_numbers_input_lines_when_blanks_precede() -> None:
    _, stats = _flag_pipeline().anonymize_structured(TEXT)

    table = _flagged_table(stats, threshold=0.5)
    line_column = [str(cell) for cell in table.columns[0]._cells]

    assert line_column == ["1", "3", "6"]


def test_paraphrase_report_counts_comments_not_lines(monkeypatch, tmp_path) -> None:
    from pathlib import Path

    from rich.console import Console

    from anonymizer import report
    from anonymizer.paraphraser import ParaphraseResult
    from anonymizer.pipeline import AnonymizationStats

    stats = AnonymizationStats(total_lines=6)
    stats.paraphrase_results = [
        ParaphraseResult(original=line, paraphrased=line) for line in TEXT.splitlines()
    ]
    console = Console(record=True, width=200)
    monkeypatch.setattr(report, "console", console)

    report.print_report(stats, Path(tmp_path / "out.txt"), ProtectionLevel.PARAPHRASE, 0.5)

    assert "3 comment(s) paraphrased." in console.export_text()
