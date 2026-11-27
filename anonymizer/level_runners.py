from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass

from .aggregator import Aggregator, ThemeSummary
from .detectors import PIISpan
from .dp import DPConfig
from .llm.base import BaseLLMBackend
from .paraphraser import Paraphraser
from .quasi_identifiers import QuasiIdentifierScorer, RiskAssessment
from .run_types import AnonymizationStats, ProtectionLevel
from .structured import CommentRecord


def themes_json(summaries: list[ThemeSummary]) -> str:
    return json.dumps(
        [
            {
                "theme": s.theme,
                "summary": s.summary,
                "comment_count": s.comment_count,
                "sentiment": s.sentiment,
                "subthemes": [sub.name for sub in s.subthemes],
                "recommendations": list(s.recommendations),
            }
            for s in summaries
        ],
        indent=2,
        ensure_ascii=False,
    )


def run_flag(
    redacted_lines: list[str],
    stats: AnonymizationStats,
    *,
    llm: BaseLLMBackend | None,
    class_size: int,
    workers: int,
    risk_threshold: float,
    progress_callback: Callable[[int, int], None] | None = None,
) -> None:
    scorer = QuasiIdentifierScorer(
        llm=llm, class_size=class_size,
    )
    non_blank = [i for i, line in enumerate(redacted_lines) if line.strip()]
    scored = scorer.score_batch(
        [redacted_lines[i] for i in non_blank],
        max_workers=workers,
        progress_callback=progress_callback,
    )
    assessments = [RiskAssessment(score=0.0) for _ in redacted_lines]
    for i, a in zip(non_blank, scored):
        assessments[i] = a
    stats.risk_assessments = assessments
    stats.flagged_comments = sum(
        1 for a in assessments if a.score >= risk_threshold
    )


def run_paraphrase(
    redacted_lines: list[str],
    stats: AnonymizationStats,
    *,
    llm: BaseLLMBackend | None,
    workers: int,
    progress_callback: Callable[[int, int], None] | None = None,
) -> list[str]:
    assert llm is not None
    paraphraser = Paraphraser(llm=llm)
    results = paraphraser.paraphrase_batch(
        redacted_lines, max_workers=workers, progress_callback=progress_callback
    )
    stats.paraphrase_results = results
    return [r.paraphrased for r in results]


def run_aggregate(
    redacted_lines: list[str],
    stats: AnonymizationStats,
    *,
    llm: BaseLLMBackend | None,
    dp: DPConfig | None,
) -> list[ThemeSummary]:
    assert llm is not None
    aggregator = Aggregator(llm=llm, dp=dp)
    result = aggregator.apply_dp(aggregator.aggregate_result(redacted_lines))
    summaries = list(result.themes)
    stats.theme_summaries = summaries
    stats.redacted_lines = list(result.comments)
    stats.redacted_line_indices = list(result.positions)

    if dp is not None:
        stats.dp_enabled = True
        stats.dp_epsilon = dp.epsilon
        stats.dp_suppressed_themes = sum(1 for s in summaries if s.suppressed)

    return summaries


def theme_records(
    level: ProtectionLevel,
    summaries: list[ThemeSummary],
    include_original: bool = False,
) -> list[CommentRecord]:
    return [
        CommentRecord(
            line_number=i,
            level=level.value,
            anonymized=s.summary,
            pii_labels=[],
            pii_count=0,
            original=f"[theme: {s.theme}]" if include_original else None,
        )
        for i, s in enumerate(summaries, 1)
    ]


def build_records(
    level: ProtectionLevel,
    lines: list[str],
    redacted: list[str],
    spans: list[list[PIISpan]],
    stats: AnonymizationStats,
    paraphrased: list[str] | None,
    include_original: bool = False,
) -> list[CommentRecord]:
    records: list[CommentRecord] = []
    for i, original in enumerate(lines):
        if not original.strip():
            continue
        line_spans = spans[i]
        assessment = stats.risk_assessments[i] if stats.risk_assessments else None
        para = paraphrased[i] if paraphrased is not None else None
        records.append(CommentRecord(
            line_number=i + 1,
            level=level.value,
            anonymized=para if para is not None else redacted[i],
            pii_labels=sorted({s.label for s in line_spans}),
            pii_count=len(line_spans),
            risk_score=assessment.score if assessment is not None else None,
            risk_flags=list(assessment.flags) if assessment is not None else [],
            paraphrased=para,
            original=original if include_original else None,
        ))
    return records


@dataclass(frozen=True)
class LevelSettings:
    level: ProtectionLevel
    llm: BaseLLMBackend | None = None
    class_size: int = 30
    workers: int = 1
    risk_threshold: float = 0.6
    dp: DPConfig | None = None


def apply_level(
    settings: LevelSettings,
    lines: list[str],
    redacted: list[str],
    spans: list[list[PIISpan]],
    stats: AnonymizationStats,
    *,
    llm_progress_callback: Callable[[int, int], None] | None = None,
    include_original: bool = False,
) -> tuple[str, list[CommentRecord]]:
    level = settings.level
    if level == ProtectionLevel.AGGREGATE:
        summaries = run_aggregate(redacted, stats, llm=settings.llm, dp=settings.dp)
        records = theme_records(level, summaries, include_original=include_original)
        return themes_json(summaries), records

    paraphrased: list[str] | None = None
    if level == ProtectionLevel.FLAG:
        run_flag(
            redacted, stats,
            llm=settings.llm,
            class_size=settings.class_size,
            workers=settings.workers,
            risk_threshold=settings.risk_threshold,
            progress_callback=llm_progress_callback,
        )
    elif level == ProtectionLevel.PARAPHRASE:
        paraphrased = run_paraphrase(
            redacted, stats,
            llm=settings.llm,
            workers=settings.workers,
            progress_callback=llm_progress_callback,
        )

    output = paraphrased if paraphrased is not None else redacted
    records = build_records(
        level, lines, redacted, spans, stats, paraphrased,
        include_original=include_original,
    )
    return "\n".join(output), records
