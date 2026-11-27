from __future__ import annotations

import json

from anonymizer.aggregator import AggregationResult, Aggregator, SubTheme, ThemeSummary
from anonymizer.dp import DPConfig
from anonymizer.llm.base import BaseLLMBackend
from anonymizer.pipeline import AnonymizationPipeline, ProtectionLevel


class _ScriptedLLM(BaseLLMBackend):
    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.calls = 0

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        return self.replies.pop(0) if self.replies else ""

    def complete_structured(self, system_prompt, user_prompt, schema):
        self.calls += 1
        return self.replies.pop(0) if self.replies else ""


def _reply(*themes: dict) -> str:
    return json.dumps({"themes": list(themes)})


def _theme(name: str, source_indices: list[int], comment_count: int | None = None) -> dict:
    return {
        "name": name,
        "summary": f"{name} summary",
        "subthemes": [],
        "recommendations": [],
        "comment_count": len(source_indices) if comment_count is None else comment_count,
        "source_indices": source_indices,
    }


def _summary(name: str, sources: tuple[int, ...]) -> ThemeSummary:
    return ThemeSummary(
        theme=name,
        summary=f"{name} summary",
        comment_count=len(sources),
        sentiment="neutral",
        source_indices=sources,
        subthemes=(SubTheme(name="sub", source_indices=sources[:1]),),
    )


def test_llm_sources_resolve_to_caller_positions_around_skipped_lines() -> None:
    comments = ["", "Rubrics are unclear.", "[IMAGE]", "Exams too long.", "   "]
    llm = _ScriptedLLM(_reply(_theme("Assessment", [2, 1, 9])))

    result = Aggregator(llm=llm).aggregate_result(comments)

    assert isinstance(result, AggregationResult)
    assert result.comments == ("Rubrics are unclear.", "Exams too long.")
    assert result.positions == (1, 3)
    (theme,) = result.themes
    assert theme.source_indices == (2, 1, 9)
    assert result.theme_positions == ((1, 3),)


def test_fallback_sources_are_resolved_after_local_assignment() -> None:
    comments = ["", "Rubrics", "Exams", "[IMAGE]", "Lectures"]
    llm = _ScriptedLLM(_reply(_theme("Assessment", [])))

    result = Aggregator(llm=llm).aggregate_result(comments)

    assert result.positions == (1, 2, 4)
    assert result.themes[0].source_indices == (1, 2, 3)
    assert result.theme_positions == ((1, 2, 4),)


def test_no_aggregable_comments_means_no_llm_call() -> None:
    llm = _ScriptedLLM()
    result = Aggregator(llm=llm).aggregate_result(["", "[PHOTO]", "  "])
    assert result == AggregationResult(themes=(), comments=(), positions=(), theme_positions=())
    assert llm.calls == 0


def test_aggregate_tuple_api_is_unchanged() -> None:
    comments = ["", "Rubrics are unclear.", "Exams too long."]
    llm = _ScriptedLLM(_reply(_theme("Assessment", [1, 2])))

    summaries, filtered = Aggregator(llm=llm).aggregate(comments)

    assert filtered == ["Rubrics are unclear.", "Exams too long."]
    assert [s.source_indices for s in summaries] == [(1, 2)]


def _result_with(*themes: ThemeSummary, positions: tuple[tuple[int, ...], ...]) -> AggregationResult:
    comments = tuple(f"comment {i}" for i in range(1, 9))
    return AggregationResult(
        themes=tuple(themes),
        comments=comments,
        positions=tuple(range(0, 16, 2)),
        theme_positions=positions,
    )


def test_dp_stage_keeps_published_themes_and_their_positions() -> None:
    big = _summary("Big", (1, 2, 3, 4, 5))
    result = _result_with(big, positions=((0, 2, 4, 6, 8),))
    dp = Aggregator(llm=_ScriptedLLM(), dp=DPConfig(epsilon=50.0, min_group_size=3, seed=0))

    out = dp.apply_dp(result)

    (theme,) = out.themes
    assert theme.suppressed is False and theme.noisy is True
    assert theme.source_indices == (1, 2, 3, 4, 5)
    assert out.theme_positions == ((0, 2, 4, 6, 8),)
    assert out.comments == result.comments and out.positions == result.positions


def test_dp_stage_suppresses_small_themes_and_drops_their_positions() -> None:
    big = _summary("Big", (1, 2, 3, 4, 5))
    small = _summary("Small", (6,))
    result = _result_with(big, small, positions=((0, 2, 4, 6, 8), (10,)))
    dp = Aggregator(llm=_ScriptedLLM(), dp=DPConfig(epsilon=50.0, min_group_size=3, seed=0))

    out = dp.apply_dp(result)

    big_out, small_out = out.themes
    assert small_out.suppressed is True
    assert small_out.source_indices == () and small_out.subthemes == ()
    assert out.theme_positions == ((0, 2, 4, 6, 8), ())
    assert big_out.suppressed is False


def test_dp_stage_is_a_no_op_without_a_dp_config() -> None:
    result = _result_with(_summary("Big", (1, 2)), positions=((0, 2),))
    assert Aggregator(llm=_ScriptedLLM()).apply_dp(result) is result


def test_dp_stage_counts_only_in_range_sources() -> None:
    noisy_source = _summary("Hallucinated", (1, 99, 100))
    result = _result_with(noisy_source, positions=((0,),))
    dp = Aggregator(llm=_ScriptedLLM(), dp=DPConfig(epsilon=50.0, min_group_size=3, seed=0))

    (theme,) = dp.apply_dp(result).themes

    assert theme.suppressed is True


def test_dp_stage_records_the_budget_it_spent() -> None:
    result = _result_with(_summary("A", (1, 2, 3, 4)), _summary("B", (5, 6, 7, 8)),
                          positions=((0, 2, 4, 6), (8, 10, 12, 14)))
    dp = Aggregator(llm=_ScriptedLLM(), dp=DPConfig(epsilon=50.0, min_group_size=1, seed=0))

    dp.apply_dp(result)

    accountant = dp.last_budget_accountant
    assert accountant is not None
    assert accountant.spent_budget == [(50.0, 0.0), (50.0, 0.0)]


def test_pipeline_aggregate_stats_come_from_the_result() -> None:
    lines = ["", "Rubrics are unclear.", "[IMAGE]", "Exams too long.", "   "]
    llm = _ScriptedLLM(_reply(_theme("Assessment", [2, 1])))
    pipe = AnonymizationPipeline(spacy_model=None, level=ProtectionLevel.AGGREGATE, llm=llm)
    pipe._detectors = []

    _, stats = pipe.anonymize_text("\n".join(lines))

    assert stats.redacted_lines == ["Rubrics are unclear.", "Exams too long."]
    assert stats.redacted_line_indices == [1, 3]
    (theme,) = stats.theme_summaries
    assert theme.source_indices == (2, 1)
    assert [stats.redacted_lines[i - 1] for i in theme.source_indices] == [
        "Exams too long.", "Rubrics are unclear.",
    ]


def test_themes_and_subthemes_carry_resolved_positions() -> None:
    comments = ["", "Rubrics are unclear.", "[IMAGE]", "Exams too long.", "Late marks."]
    theme = _theme("Assessment", [3, 1, 2, 7])
    theme["subthemes"] = [
        {"name": "Rubrics", "source_indices": [1, 1]},
        {"name": "Timing", "source_indices": [3, 2, 42]},
    ]
    llm = _ScriptedLLM(_reply(theme))

    result = Aggregator(llm=llm).aggregate_result(comments)

    (ts,) = result.themes
    assert ts.source_positions == (1, 3, 4)
    assert result.theme_positions == (ts.source_positions,)
    rubrics, timing = ts.subthemes
    assert rubrics.source_indices == (1, 1)
    assert rubrics.source_positions == (1,)
    assert timing.source_positions == (3, 4)


def test_resolved_positions_do_not_change_theme_equality() -> None:
    plain = _summary("A", (1, 2))
    resolved = ThemeSummary(**{**plain.__dict__, "source_positions": (5, 9)})
    assert resolved == plain
    assert SubTheme("s", (1,), source_positions=(4,)) == SubTheme("s", (1,))


def test_dp_stage_keeps_resolved_positions_on_published_and_drops_them_on_suppressed() -> None:
    comments = [f"comment {i}" for i in range(1, 7)]
    llm = _ScriptedLLM(_reply(_theme("Big", [1, 2, 3, 4, 5]), _theme("Small", [6])))
    agg = Aggregator(llm=llm, dp=DPConfig(epsilon=50.0, min_group_size=3, seed=0))

    out = agg.apply_dp(agg.aggregate_result(comments))

    big, small = out.themes
    assert big.suppressed is False and big.source_positions == (0, 1, 2, 3, 4)
    assert small.suppressed is True and small.source_positions == ()
    assert out.theme_positions == ((0, 1, 2, 3, 4), ())


def test_dp_stage_resets_the_accountant_on_an_empty_result() -> None:
    agg = Aggregator(llm=_ScriptedLLM(), dp=DPConfig(epsilon=50.0, min_group_size=1, seed=0))
    agg.apply_dp(_result_with(_summary("A", (1, 2)), positions=((0, 2),)))
    assert agg.last_budget_accountant is not None

    empty = AggregationResult(themes=(), comments=(), positions=(), theme_positions=())
    assert agg.apply_dp(empty) is empty
    assert agg.last_budget_accountant is None


def test_pipeline_theme_positions_are_input_line_numbers() -> None:
    lines = ["", "Rubrics are unclear.", "[IMAGE]", "Exams too long.", "   "]
    theme = _theme("Assessment", [2, 1])
    theme["subthemes"] = [{"name": "Exams", "source_indices": [2]}]
    llm = _ScriptedLLM(_reply(theme))
    pipe = AnonymizationPipeline(spacy_model=None, level=ProtectionLevel.AGGREGATE, llm=llm)
    pipe._detectors = []

    _, stats = pipe.anonymize_text("\n".join(lines))

    (ts,) = stats.theme_summaries
    assert ts.source_positions == (1, 3)
    assert [lines[i] for i in ts.source_positions] == ["Rubrics are unclear.", "Exams too long."]
    assert [lines[i] for i in ts.subthemes[0].source_positions] == ["Exams too long."]
