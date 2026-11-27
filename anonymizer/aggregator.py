from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field, ValidationError

from .dp import DPConfig
from .llm.base import BaseLLMBackend
from .source_tags import SOURCE_TAG_RE

if TYPE_CHECKING:  # pragma: no cover - typing only
    from diffprivlib.accountant import BudgetAccountant


@dataclass(frozen=True)
class SubTheme:
    name: str
    source_indices: tuple[int, ...] = ()
    source_positions: tuple[int, ...] = field(default=(), compare=False)


@dataclass(frozen=True)
class ThemeSummary:
    theme: str
    summary: str
    comment_count: int
    sentiment: str
    suppressed: bool = False
    noisy: bool = False
    source_indices: tuple[int, ...] = ()
    subthemes: tuple[SubTheme, ...] = ()
    recommendations: tuple[str, ...] = ()
    source_positions: tuple[int, ...] = field(default=(), compare=False)


@dataclass(frozen=True)
class AggregationResult:
    themes: tuple[ThemeSummary, ...]
    comments: tuple[str, ...]
    positions: tuple[int, ...]
    theme_positions: tuple[tuple[int, ...], ...]


def _caller_positions(
    source_indices: tuple[int, ...] | list[int], positions: list[int]
) -> tuple[int, ...]:
    count = len(positions)
    return tuple(sorted({positions[i - 1] for i in source_indices if 1 <= i <= count}))


def _resolve_theme(ts: ThemeSummary, positions: list[int]) -> ThemeSummary:
    return replace(
        ts,
        source_positions=_caller_positions(ts.source_indices, positions),
        subthemes=tuple(
            replace(s, source_positions=_caller_positions(s.source_indices, positions))
            for s in ts.subthemes
        ),
    )


class SubThemeModel(BaseModel):
    """A subtheme reported by the LLM."""

    name: str
    source_indices: list[int] = Field(default_factory=list)


class ThemeModel(BaseModel):
    """A theme reported by the LLM."""

    name: str
    summary: str
    subthemes: list[SubThemeModel] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    comment_count: int = 0
    source_indices: list[int] = Field(default_factory=list)


class ThemesModel(BaseModel):
    """Top-level structured reply: ``{"themes": [ThemeModel, ...]}``."""

    themes: list[ThemeModel] = Field(min_length=1)


class AggregationParseError(RuntimeError): ...


_SYSTEM_PROMPT = (
    "You are an expert analyst of student course feedback, producing reports "
    "for academic decision-makers (programme directors, quality officers).\n\n"
    "You will receive a numbered list of individual (redacted) student comments.\n\n"
    "Your task:\n"
    "1. Identify 5–9 high-level themes that cover the full range of feedback.\n"
    "2. For each theme, identify 2–4 specific subthemes that break it down "
    "further (e.g. theme 'Assessment & Grading' → subthemes 'Lack of rubrics', "
    "'Exam-content mismatch', 'Positive take-home exam experience'). "
    "For each subtheme, also record the 1-based indices of the comments that "
    "specifically support it.\n"
    "3. Write a concise summary paragraph for each theme (3–5 sentences) "
    "that a programme director could act on directly.\n"
    "4. For each theme, list 1–3 concrete, actionable recommendations.\n"
    "5. Record the 1-based indices of every comment that contributed to each "
    "theme in a 'source_indices' array.\n"
    "6. Do NOT quote or closely paraphrase any individual comment.\n"
    "7. Do NOT reveal information that could identify a single author.\n\n"
    "Respond with a single JSON object of the shape\n"
    '{"themes": [{}]}\n'
    "where each theme object has exactly these keys:\n"
    '  "name" (string, short theme name),\n'
    '  "summary" (string),\n'
    '  "subthemes" (array of objects, each with "name" (string) and '
    '"source_indices" (array of integers)),\n'
    '  "recommendations" (array of strings, 1–3 items),\n'
    '  "comment_count" (integer),\n'
    '  "source_indices" (array of integers).\n'
    "Output nothing outside the JSON object."
)


class Aggregator:
    def __init__(self, llm: BaseLLMBackend, dp: DPConfig | None = None) -> None:
        self._llm = llm
        self._dp = dp
        self.last_budget_accountant: BudgetAccountant | None = None

    _SKIP_RE = re.compile(
        r"^\s*(\[IMAGE\]|\[PHOTO\]|\[FIGURE\]|n/?a\.?|[-–—]+)\s*$",
        re.IGNORECASE,
    )

    @classmethod
    def is_aggregable(cls, comment: str) -> bool:
        return bool(comment.strip()) and not cls._SKIP_RE.match(comment)

    def aggregate(self, comments: list[str]) -> tuple[list[ThemeSummary], list[str]]:
        result = self.apply_dp(self.aggregate_result(comments))
        return list(result.themes), list(result.comments)

    def aggregate_result(self, comments: list[str]) -> AggregationResult:
        positions = [i for i, c in enumerate(comments) if self.is_aggregable(c)]
        filtered_display = [comments[i] for i in positions]
        if not filtered_display:
            return AggregationResult(themes=(), comments=(), positions=(), theme_positions=())

        filtered_llm = [SOURCE_TAG_RE.sub("", c) for c in filtered_display]

        numbered = "\n".join(
            f"{i}. {comment}" for i, comment in enumerate(filtered_llm, 1)
        )
        user_prompt = (
            f"Total comments: {len(filtered_llm)}\n\n"
            f"Comments:\n{numbered}"
        )

        report = self._request_themes(user_prompt)
        summaries = [
            ThemeSummary(
                theme=t.name,
                summary=t.summary,
                comment_count=t.comment_count,
                sentiment="neutral",
                source_indices=tuple(t.source_indices),
                subthemes=tuple(
                    SubTheme(name=s.name, source_indices=tuple(s.source_indices))
                    for s in t.subthemes
                ),
                recommendations=tuple(t.recommendations),
            )
            for t in report.themes
        ]

        if any(not ts.source_indices for ts in summaries):
            summaries = self._assign_sources_locally(summaries, filtered_llm)

        summaries = [_resolve_theme(ts, positions) for ts in summaries]
        return AggregationResult(
            themes=tuple(summaries),
            comments=tuple(filtered_display),
            positions=tuple(positions),
            theme_positions=tuple(ts.source_positions for ts in summaries),
        )

    def apply_dp(self, result: AggregationResult) -> AggregationResult:
        if self._dp is None:
            return result
        if not result.themes:
            self.last_budget_accountant = None
            return result
        themes = self._noise_themes(list(result.themes), n_comments=len(result.comments))
        theme_positions = tuple(
            () if ts.suppressed else sources
            for ts, sources in zip(themes, result.theme_positions)
        )
        return AggregationResult(
            themes=tuple(themes),
            comments=result.comments,
            positions=result.positions,
            theme_positions=theme_positions,
        )

    def _request_themes(self, user_prompt: str) -> ThemesModel:
        schema = ThemesModel.model_json_schema()
        error: ValidationError | None = None
        raw = ""
        for _attempt in (1, 2):
            raw = self._llm.complete_structured(_SYSTEM_PROMPT, user_prompt, schema)
            try:
                return ThemesModel.model_validate_json(raw)
            except ValidationError as err:
                error = err
        excerpt = " ".join(str(raw).split())[:200]
        reason = str(error).splitlines()[0] if error is not None else "unknown error"
        raise AggregationParseError(
            f"LLM aggregation reply failed schema validation after 2 attempts "
            f"({reason}). Response excerpt: {excerpt!r}"
        ) from error

    @staticmethod
    def _assign_sources_locally(
        summaries: list[ThemeSummary],
        comments: list[str],
    ) -> list[ThemeSummary]:
        import re

        _word_re = re.compile(r"[^\W\d_]+", re.UNICODE)

        def _tokens(text: str) -> set[str]:
            return {w.lower() for w in _word_re.findall(text) if len(w) > 3}

        theme_tokens = [
            _tokens(ts.theme + " " + ts.summary) for ts in summaries
        ]

        buckets: list[list[int]] = [[] for _ in summaries]
        for i, comment in enumerate(comments, 1):
            comment_tokens = _tokens(comment)
            if not comment_tokens:
                buckets[0].append(i)
                continue
            best_idx = max(
                range(len(summaries)),
                key=lambda j: len(comment_tokens & theme_tokens[j])
                / max(len(comment_tokens | theme_tokens[j]), 1),
            )
            buckets[best_idx].append(i)

        return [
            ts if ts.source_indices else replace(ts, source_indices=tuple(buckets[i]))
            for i, ts in enumerate(summaries)
        ]

    def _apply_dp(
        self,
        summaries: list[ThemeSummary],
        n_comments: int | None = None,
    ) -> list[ThemeSummary]:
        return self._noise_themes(summaries, n_comments)

    def _noise_themes(
        self,
        summaries: list[ThemeSummary],
        n_comments: int | None = None,
    ) -> list[ThemeSummary]:
        assert self._dp is not None
        if not summaries:
            self.last_budget_accountant = None
            return []

        accountant = self._dp.make_accountant(len(summaries))
        self.last_budget_accountant = accountant
        result: list[ThemeSummary] = []

        for ts in summaries:
            true_count = self._true_count(ts, n_comments)
            noisy_count = self._dp.add_noise_to_count(true_count, accountant=accountant)
            if self._dp.should_suppress(noisy_count):
                # SECURITY: Drop every back-reference to the underlying comments.
                # A suppressed theme must not let a consumer resolve source_indices
                # (or subtheme indices) back to the comments that the small-group
                # threshold is meant to hide.
                result.append(ThemeSummary(
                    theme=ts.theme,
                    summary="[Suppressed — too few contributors for privacy guarantee]",
                    comment_count=0,
                    sentiment="neutral",
                    suppressed=True,
                    noisy=False,
                    source_indices=(),
                    subthemes=(),
                    recommendations=(),
                ))
                continue

            result.append(ThemeSummary(
                theme=ts.theme,
                summary=ts.summary,
                comment_count=noisy_count,
                sentiment=ts.sentiment,
                suppressed=False,
                noisy=True,
                source_indices=ts.source_indices,
                subthemes=ts.subthemes,
                recommendations=ts.recommendations,
                source_positions=ts.source_positions,
            ))

        return result

    @staticmethod
    def _true_count(ts: ThemeSummary, n_comments: int | None) -> int:
        return len({
            i for i in ts.source_indices
            if i >= 1 and (n_comments is None or i <= n_comments)
        })
