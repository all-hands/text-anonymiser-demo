from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .quasi_identifiers import (
    RISK_HIGH,
    RISK_MEDIUM,
    RISK_TIER_ORDER,
    earth_movers_distance,
    group_into_equivalence_classes,
    normalized_distribution,
    risk_tier,
)
from .replacer import DEFAULT_PLACEHOLDERS

QUASI_ID_LABELS: frozenset[str] = frozenset(DEFAULT_PLACEHOLDERS)

_PLACEHOLDER_RE = re.compile(r"\[([A-Z][A-Z_]*?)(?:_\d+)?\]")


PROTECTION_LEVEL_RADAR: dict[str, dict[str, int]] = {
    "Redact": {
        "Privacy":         3,
        "Utility":         9,
        "Anonymity":       2,
        "k-Anon support":  4,
        "LLM independence": 10,
        "Reversibility risk": 7,
    },
    "Flag": {
        "Privacy":         5,
        "Utility":         8,
        "Anonymity":       3,
        "k-Anon support":  5,
        "LLM independence": 7,
        "Reversibility risk": 6,
    },
    "Paraphrase": {
        "Privacy":         8,
        "Utility":         7,
        "Anonymity":       7,
        "k-Anon support":  7,
        "LLM independence": 2,
        "Reversibility risk": 3,
    },
    "Aggregate": {
        "Privacy":         10,
        "Utility":         4,
        "Anonymity":       8,
        "k-Anon support":  8,
        "LLM independence": 1,
        "Reversibility risk": 1,
    },
}


def text_length_bucket(text: str) -> str:
    n = len(text)
    if n < 60:
        return "Short (<60)"
    if n < 150:
        return "Medium (60–150)"
    if n < 300:
        return "Long (150–300)"
    return "Very long (300+)"


class RedactedRecord(Protocol):
    line_number: int
    anonymized: str
    risk_score: float | None
    risk_flags: Sequence[str]


@dataclass(frozen=True)
class CorpusComment:
    line: int
    raw: str
    anon: str
    risk: float | None
    flags: tuple[str, ...]

    @property
    def length_bucket(self) -> str:
        return text_length_bucket(self.raw)

    def detector_labels(self) -> frozenset[str]:
        found = {m.group(1) for m in _PLACEHOLDER_RE.finditer(self.anon)}
        found |= {str(f).upper() for f in self.flags}
        return frozenset(found & QUASI_ID_LABELS)


def comments_from_aggregate(
    raw_text: str,
    redacted_line_indices: Iterable[int],
    redacted_lines: Iterable[str],
) -> list[CorpusComment]:
    raw_lines = raw_text.splitlines()
    return [
        CorpusComment(line=i + 1, raw=raw_lines[i], anon=anon, risk=None, flags=())
        for i, anon in zip(redacted_line_indices, redacted_lines)
        if i < len(raw_lines)
    ]


def comments_from_records(
    raw_text: str, records: Iterable[RedactedRecord]
) -> list[CorpusComment]:
    raw_lines = raw_text.splitlines()
    return [
        CorpusComment(
            line=rec.line_number,
            raw=raw_lines[rec.line_number - 1],
            anon=rec.anonymized,
            risk=rec.risk_score,
            flags=tuple(rec.risk_flags),
        )
        for rec in records
    ]


def has_risk_scores(comments: Sequence[CorpusComment]) -> bool:
    return any(c.risk is not None for c in comments)


@dataclass(frozen=True)
class HeuristicGroup:
    flags: tuple[str, ...]
    length_bucket: str
    comments: tuple[CorpusComment, ...]

    @property
    def key(self) -> tuple[tuple[str, ...], str]:
        return (self.flags, self.length_bucket)

    @property
    def size(self) -> int:
        return len(self.comments)

    @property
    def lines(self) -> tuple[int, ...]:
        return tuple(c.line for c in self.comments)

    def tier_counts(self) -> dict[str, int]:
        counts = dict.fromkeys(RISK_TIER_ORDER, 0)
        for c in self.comments:
            counts[risk_tier(c.risk)] += 1
        return counts

    @property
    def distinct_tiers(self) -> int:
        return sum(1 for n in self.tier_counts().values() if n)


def heuristic_groups(comments: Sequence[CorpusComment]) -> list[HeuristicGroup]:
    classes = group_into_equivalence_classes(
        (c.flags, c.length_bucket, c) for c in comments
    )
    return [
        HeuristicGroup(flags=flags, length_bucket=bucket, comments=tuple(members))
        for (flags, bucket), members in classes.items()
    ]


def smallest_groups(groups: Sequence[HeuristicGroup], n: int) -> list[HeuristicGroup]:
    return sorted(groups, key=lambda g: g.size)[:n]


def largest_groups(groups: Sequence[HeuristicGroup], n: int) -> list[HeuristicGroup]:
    return sorted(groups, key=lambda g: -g.size)[:n]


@dataclass(frozen=True)
class KAnonymityStats:
    group_sizes: tuple[int, ...]
    k_min: int
    k_median: float
    singleton_count: int

    @property
    def group_count(self) -> int:
        return len(self.group_sizes)

    def satisfies(self, k: int) -> bool:
        return self.k_min >= k


def k_anonymity_stats(groups: Sequence[HeuristicGroup]) -> KAnonymityStats:
    sizes = sorted(g.size for g in groups)
    return KAnonymityStats(
        group_sizes=tuple(sizes),
        k_min=min(sizes) if sizes else 0,
        k_median=float(np.median(sizes)) if sizes else 0.0,
        singleton_count=sum(1 for s in sizes if s == 1),
    )


@dataclass(frozen=True)
class LDiversityStats:
    distinct_per_group: tuple[int, ...]

    @property
    def l_min(self) -> int:
        return min(self.distinct_per_group) if self.distinct_per_group else 0

    def satisfies(self, l_target: int) -> bool:
        return self.l_min >= l_target

    def meeting(self, l_target: int) -> int:
        return sum(1 for v in self.distinct_per_group if v >= l_target)

    def violating(self, l_target: int) -> int:
        return sum(1 for v in self.distinct_per_group if v < l_target)

    @property
    def counts(self) -> dict[int, int]:
        return dict(sorted(Counter(self.distinct_per_group).items()))


def l_diversity_stats(groups: Sequence[HeuristicGroup]) -> LDiversityStats:
    return LDiversityStats(tuple(g.distinct_tiers for g in groups))


@dataclass(frozen=True)
class TClosenessStats:
    global_distribution: dict[str, float]
    group_emd: tuple[float, ...]

    @property
    def max_emd(self) -> float:
        return max(self.group_emd) if self.group_emd else 0.0

    @property
    def mean_emd(self) -> float:
        return float(np.mean(self.group_emd)) if self.group_emd else 0.0

    def satisfies(self, t_target: float) -> bool:
        return self.max_emd <= t_target

    def violating(self, t_target: float) -> int:
        return sum(1 for v in self.group_emd if v > t_target)


def t_closeness_stats(
    comments: Sequence[CorpusComment], groups: Sequence[HeuristicGroup]
) -> TClosenessStats:
    global_dist = normalized_distribution(
        (risk_tier(c.risk) for c in comments), RISK_TIER_ORDER
    )
    emd = tuple(
        earth_movers_distance(
            normalized_distribution(
                (risk_tier(c.risk) for c in g.comments), RISK_TIER_ORDER
            ),
            global_dist,
            RISK_TIER_ORDER,
        )
        for g in groups
    )
    return TClosenessStats(global_distribution=global_dist, group_emd=emd)


@dataclass(frozen=True)
class ReIdRiskSummary:
    scores: tuple[float, ...]
    mean: float
    high_count: int
    medium_count: int
    sorted_scores: tuple[float, ...]
    cdf: tuple[float, ...]
    scores_by_length: dict[str, tuple[float, ...]]
    top_comments: tuple[CorpusComment, ...]

    @property
    def scored_count(self) -> int:
        return len(self.scores)


def reid_risk_summary(
    comments: Sequence[CorpusComment], top: int = 10
) -> ReIdRiskSummary:
    scored = [c for c in comments if c.risk is not None]
    scores = [c.risk for c in scored]
    sorted_scores = sorted(scores)
    pairs = [(c.length_bucket, c.risk) for c in scored]
    return ReIdRiskSummary(
        scores=tuple(scores),
        mean=float(np.mean(scores)) if scores else 0.0,
        high_count=sum(1 for s in scores if s >= RISK_HIGH),
        medium_count=sum(1 for s in scores if RISK_MEDIUM <= s < RISK_HIGH),
        sorted_scores=tuple(sorted_scores),
        cdf=tuple(i / len(sorted_scores) for i in range(1, len(sorted_scores) + 1)),
        scores_by_length={
            bucket: tuple(s for b, s in pairs if b == bucket)
            for bucket in sorted({b for b, _ in pairs})
        },
        top_comments=tuple(
            sorted(scored, key=lambda c: c.risk or 0.0, reverse=True)[:top]
        ),
    )


@dataclass(frozen=True)
class CorpusProfile:
    mean_risk: float
    high_risk_fraction: float
    redaction_rate: float


def corpus_profile(
    scores: Sequence[float], modified_lines: int, total_lines: int
) -> CorpusProfile:
    return CorpusProfile(
        mean_risk=float(np.mean(scores)) if scores else 0.0,
        high_risk_fraction=sum(1 for s in scores if s >= RISK_HIGH) / max(len(scores), 1),
        redaction_rate=modified_lines / max(total_lines, 1),
    )


@dataclass(frozen=True)
class CooccurrenceMatrix:
    labels: tuple[str, ...]
    counts: tuple[tuple[int, ...], ...]
    diagonal_fallback: bool


def cooccurrence_matrix(
    comments: Sequence[CorpusComment], redactions_by_label: Mapping[str, int]
) -> CooccurrenceMatrix:
    label_sets = [c.detector_labels() for c in comments]
    found: set[str] = set().union(*label_sets) if label_sets else set()
    if not found and redactions_by_label:
        found = set(redactions_by_label)
    ordered = sorted(found)
    if not ordered:
        return CooccurrenceMatrix(labels=(), counts=(), diagonal_fallback=False)

    index = {label: i for i, label in enumerate(ordered)}
    matrix = np.zeros((len(ordered), len(ordered)), dtype=int)
    for labels in label_sets:
        present = [index[lbl] for lbl in sorted(labels) if lbl in index]
        for i in present:
            for j in present:
                matrix[i, j] += 1

    fallback = not any(matrix.sum(axis=1))
    if fallback:
        for idx, lbl in enumerate(ordered):
            matrix[idx, idx] = int(redactions_by_label.get(lbl, 0))

    return CooccurrenceMatrix(
        labels=tuple(ordered),
        counts=tuple(tuple(int(v) for v in row) for row in matrix),
        diagonal_fallback=fallback,
    )
