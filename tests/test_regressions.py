from __future__ import annotations

import asyncio

import pytest

from anonymizer.aggregator import (
    AggregationResult,
    Aggregator,
    SubTheme,
    ThemeSummary,
)
from anonymizer.detectors import RegexDetector
from anonymizer.dp import DPConfig
from anonymizer.llm.base import BaseLLMBackend
from anonymizer.paraphraser import Paraphraser
from anonymizer.pipeline import AnonymizationPipeline


class FakeLLM(BaseLLMBackend):
    def __init__(self, reply: str = "rewritten") -> None:
        self.reply = reply

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        return self.reply


@pytest.mark.parametrize(
    "text",
    [
        "student 12345678",
        "id 202312345678",
        "passport 1234567890123",
    ],
)
def test_long_numeric_ids_are_redacted(text: str) -> None:
    spans = RegexDetector().detect(text)
    assert any(s.label == "ID" for s in spans), f"ID not detected in {text!r}"

    pipe = AnonymizationPipeline(spacy_model=None)
    out = pipe.anonymize(text)
    assert "[ID]" in out
    assert not any(ch.isdigit() for ch in out), f"digits leaked: {out!r}"


def test_dp_suppressed_theme_drops_source_indices() -> None:
    ts = ThemeSummary(
        theme="Niche complaint",
        summary="A very specific issue.",
        comment_count=1,
        sentiment="negative",
        source_indices=(1, 2),
        subthemes=(SubTheme(name="sub", source_indices=(1,)),),
        recommendations=("do something",),
    )
    dp = DPConfig(epsilon=1.0, min_group_size=50, seed=0)
    agg = Aggregator(llm=FakeLLM(), dp=dp)

    dp_result = agg.apply_dp(AggregationResult(
        themes=(ts,),
        comments=("first comment", "second comment"),
        positions=(0, 1),
        theme_positions=((),),
    ))
    (result,) = dp_result.themes

    assert result.suppressed is True
    assert result.comment_count == 0
    assert result.source_indices == ()
    assert result.subthemes == ()
    assert result.recommendations == ()


def test_empty_paraphrase_falls_back_to_input() -> None:
    para = Paraphraser(llm=FakeLLM(reply="   "))
    redacted = "[NAME] explained the material clearly."

    single = para.paraphrase(redacted)
    assert single.paraphrased == redacted

    batch = para.paraphrase_batch([redacted, "Another comment."])
    assert [r.paraphrased for r in batch] == [redacted, "Another comment."]


def test_complete_batch_parallel_inside_event_loop() -> None:
    backend = FakeLLM(reply="ok")

    async def driver() -> list[str]:
        return backend.complete_batch("sys", ["a", "b", "c"], max_workers=2)

    results = asyncio.run(driver())
    assert results == ["ok", "ok", "ok"]


def test_auto_language_still_redacts_names() -> None:
    pytest.importorskip("spacy")
    try:
        import spacy
        spacy.load("en_core_web_lg")
        model = "en_core_web_lg"
    except Exception:  # pragma: no cover - model not installed in this env  # noqa: BLE001
        try:
            import spacy
            spacy.load("en_core_web_sm")
            model = "en_core_web_sm"
        except Exception:  # noqa: BLE001
            pytest.skip("no spaCy English model installed")

    pipe = AnonymizationPipeline(spacy_model=model, auto_language=True)
    out = pipe.anonymize_lines(["Sarah thought the course was well structured."])
    assert "Sarah" not in out[0], f"name leaked with auto_language: {out!r}"
