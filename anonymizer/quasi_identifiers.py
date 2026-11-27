from __future__ import annotations

import re
import typing
import warnings
from collections import Counter
from dataclasses import dataclass, field

from .llm.base import BaseLLMBackend
from .risk_score import UNPARSEABLE_RISK
from .risk_score import parse_risk_score as _parse_llm_score


@dataclass(frozen=True)
class RiskAssessment:
    score: float
    flags: list[str] = field(default_factory=list)


LLM_UNPARSEABLE_FLAG = "LLM risk score unparseable (treated as maximum risk)"


def _warn_unparseable(raw: object, stacklevel: int) -> None:
    warnings.warn(
        f"LLM returned non-numeric risk score: {raw!r:.80}. "
        "Failing closed: treating the LLM risk component as 1.0 and flagging "
        "the comment for review.",
        RuntimeWarning,
        stacklevel=stacklevel,
    )


LLM_RISK_SYSTEM_PROMPT = (
    "You are an expert in data privacy and re-identification risk. "
    "You are given a student feedback comment that has already had names and "
    "other PII redacted. Your task is to estimate how likely a person with "
    "knowledge of the class could identify the author based on the remaining "
    "content (writing style, personal details, unique experiences).\n\n"
    "Respond with ONLY a single floating-point number between 0.0 (impossible "
    "to identify) and 1.0 (almost certainly identifiable). No other text."
)

_HEURISTIC_RULES: list[tuple[re.Pattern[str], float, str]] = [
    (
        re.compile(
            r"\b(I\s+(have|had|am|was|come from|studied|worked|did|followed|completed))\b",
            re.IGNORECASE,
        ),
        0.15,
        "First-person unique experience",
    ),
    (
        re.compile(r"\bSTEM\s+background\b", re.IGNORECASE),
        0.25,
        "Specific academic background mentioned",
    ),
    (
        re.compile(
            r"\b(my|I)\b.{0,40}\b(background|experience|degree|major|minor|"
            r"previous\s+university|home\s+country|nationality)\b",
            re.IGNORECASE,
        ),
        0.20,
        "Personal background detail",
    ),
    (
        re.compile(
            r"\b\d+\s+(years?|months?|semesters?)\s+(ago|before|earlier)\b",
            re.IGNORECASE,
        ),
        0.20,
        "Temporal self-reference",
    ),
    (
        re.compile(
            r"\b(as\s+an?\s+international|being\s+the\s+(only|youngest|oldest))\b",
            re.IGNORECASE,
        ),
        0.25,
        "Demographic self-identification",
    ),
    (
        re.compile(
            r"\b(our\s+group\s+of\s+\d|my\s+group|in\s+my\s+team)\b",
            re.IGNORECASE,
        ),
        0.15,
        "Small-group reference",
    ),
    (
        re.compile(
            r"\b(that\s+(one\s+)?(lecture|class|session|day|time)\s+(when|where))\b",
            re.IGNORECASE,
        ),
        0.15,
        "Specific event reference",
    ),
    (
        re.compile(
            r"\b(I\s+(work|worked)\s+(in|at|for)|my\s+(job|company|employer))\b",
            re.IGNORECASE,
        ),
        0.20,
        "Personal employment detail",
    ),
    (
        re.compile(
            r"\b(I\s+(was\s+|am\s+)?the\s+only|no\s+one\s+else)\b",
            re.IGNORECASE,
        ),
        0.30,
        "Uniqueness claim",
    ),
]


class QuasiIdentifierScorer:
    def __init__(
        self,
        llm: BaseLLMBackend | None = None,
        class_size: int = 30,
    ) -> None:
        self._llm = llm
        self._class_size = class_size

    def score(self, comment: str) -> RiskAssessment:
        h_score, flags = self._heuristic_score(comment)
        llm_score: float | None = 0.0
        if self._llm:
            llm_score = self._llm_score(comment)
        return self._combine(h_score, flags, llm_score)

    @staticmethod
    def _combine(
        h_score: float, flags: list[str], llm_score: float | None
    ) -> RiskAssessment:
        if llm_score is None:
            llm_score = UNPARSEABLE_RISK
            flags = [*flags, LLM_UNPARSEABLE_FLAG]
        return RiskAssessment(
            score=min(round(max(h_score, llm_score), 2), 1.0),
            flags=flags,
        )

    def score_batch(
        self, 
        comments: list[str], 
        max_workers: int = 1,
        progress_callback: typing.Callable[[int, int], None] | None = None,
    ) -> list[RiskAssessment]:
        if self._llm is None:
            if progress_callback:
                progress_callback(1, 1)
            return [self.score(c) for c in comments]

        heuristics = [self._heuristic_score(c) for c in comments]
        prompts = [
            f"Class size: ~{self._class_size} students.\n\nComment:\n{c}"
            for c in comments
        ]
        raw_responses = self._llm.complete_batch(
            LLM_RISK_SYSTEM_PROMPT, 
            prompts, 
            max_workers=max_workers,
            progress_callback=progress_callback,
        )
        results: list[RiskAssessment] = []
        for (h_score, flags), raw in zip(heuristics, raw_responses):
            llm_score = _parse_llm_score(raw)
            if llm_score is None:
                _warn_unparseable(raw, stacklevel=2)
            results.append(self._combine(h_score, flags, llm_score))
        return results

    @staticmethod
    def _heuristic_score(comment: str) -> tuple[float, list[str]]:
        total = 0.0
        flags: list[str] = []
        for pattern, weight, description in _HEURISTIC_RULES:
            if pattern.search(comment):
                total += weight
                flags.append(description)
        return min(total, 1.0), flags

    def _llm_score(self, comment: str) -> float | None:
        assert self._llm is not None
        prompt = (
            f"Class size: ~{self._class_size} students.\n\n"
            f"Comment:\n{comment}"
        )
        raw = self._llm.complete(LLM_RISK_SYSTEM_PROMPT, prompt)
        score = _parse_llm_score(raw)
        if score is None:
            _warn_unparseable(raw, stacklevel=4)
        return score


RISK_TIER_ORDER: tuple[str, ...] = ("low", "medium", "high", "unknown")

RISK_MEDIUM: float = 0.4
RISK_HIGH: float = 0.7


def risk_tier(score: float | None) -> str:
    if score is None:
        return "unknown"
    if score >= RISK_HIGH:
        return "high"
    if score >= RISK_MEDIUM:
        return "medium"
    return "low"


def qi_class_key(
    flags: typing.Iterable[str], length_bucket: str
) -> tuple[tuple[str, ...], str]:
    flag_set = tuple(sorted(set(flags)))
    return (flag_set or ("none",), length_bucket)


def group_into_equivalence_classes[T](
    items: typing.Iterable[tuple[typing.Iterable[str], str, T]],
) -> dict[tuple[tuple[str, ...], str], list[T]]:
    classes: dict[tuple[tuple[str, ...], str], list[T]] = {}
    for flags, length_bucket, value in items:
        classes.setdefault(qi_class_key(flags, length_bucket), []).append(value)
    return classes


def normalized_distribution(
    values: typing.Iterable[str], categories: typing.Sequence[str]
) -> dict[str, float]:
    if not categories:
        raise ValueError("categories must be non-empty")
    if len(set(categories)) != len(categories):
        raise ValueError("categories must be unique")
    counts = Counter(values)
    if not counts:
        raise ValueError("values must be non-empty")
    unknown = set(counts) - set(categories)
    if unknown:
        raise ValueError(f"values not in categories: {sorted(unknown)}")
    total = sum(counts.values())
    return {c: counts.get(c, 0) / total for c in categories}


def earth_movers_distance(
    p: typing.Mapping[str, float],
    q: typing.Mapping[str, float],
    categories: typing.Sequence[str],
) -> float:
    m = len(categories)
    if m == 0:
        raise ValueError("categories must be non-empty")
    if len(set(categories)) != len(categories):
        raise ValueError("categories must be unique")
    for name, dist in (("p", p), ("q", q)):
        unknown = set(dist) - set(categories)
        if unknown:
            raise ValueError(
                f"{name} has categories outside the category order: {sorted(unknown)}"
            )
        if any(v < 0 for v in dist.values()):
            raise ValueError(f"{name} must not contain negative proportions")
    cdf_p = 0.0
    cdf_q = 0.0
    work = 0.0
    for category in categories[:-1]:
        cdf_p += p.get(category, 0.0)
        cdf_q += q.get(category, 0.0)
        work += abs(cdf_p - cdf_q)
    return work / m
