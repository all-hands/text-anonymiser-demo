from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from enum import Enum

from .aggregator import ThemeSummary
from .paraphraser import ParaphraseResult
from .quasi_identifiers import RiskAssessment
from .structured import CommentRecord


class ProtectionLevel(Enum):
    REDACT = "redact"
    FLAG = "flag"
    PARAPHRASE = "paraphrase"
    AGGREGATE = "aggregate"


@dataclass
class AnonymizationStats:
    total_lines: int = 0
    modified_lines: int = 0
    blank_lines: int = 0
    redactions_by_label: Counter = field(default_factory=Counter)
    top_terms: list[tuple[str, int]] = field(default_factory=list)
    elapsed_seconds: float = 0.0

    risk_assessments: list[RiskAssessment] = field(default_factory=list)
    flagged_comments: int = 0

    paraphrase_results: list[ParaphraseResult] = field(default_factory=list)

    theme_summaries: list[ThemeSummary] = field(default_factory=list)
    redacted_lines: list[str] = field(default_factory=list)
    redacted_line_indices: list[int] = field(default_factory=list)

    dp_enabled: bool = False
    dp_epsilon: float = 0.0
    dp_suppressed_themes: int = 0

    redaction_key: dict[str, str] = field(default_factory=dict)

    pseudonym_map: dict[str, str] = field(default_factory=dict)

    started_at: str = ""
    ended_at: str = ""

    @property
    def clean_lines(self) -> int:
        return self.total_lines - self.modified_lines - self.blank_lines

    @property
    def total_redactions(self) -> int:
        return sum(self.redactions_by_label.values())

    @property
    def lines_per_second(self) -> float:
        if self.elapsed_seconds == 0:
            return 0.0
        return self.total_lines / self.elapsed_seconds


@dataclass
class CorpusRun:
    text: str
    records: list[CommentRecord]
    stats: AnonymizationStats
    level: ProtectionLevel
