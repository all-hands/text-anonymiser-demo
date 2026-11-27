from __future__ import annotations

import pytest

pytest.importorskip("streamlit", reason="Streamlit page tests need the full dependency set (requirements-dev.lock.txt)")

from pathlib import Path

from streamlit.testing.v1 import AppTest

from anonymizer.llm.base import BaseLLMBackend
from anonymizer.pipeline import AnonymizationPipeline, ProtectionLevel

ROOT = Path(__file__).resolve().parent.parent

TEXT = (
    "The lectures were fine.\n"
    "\n"
    "The feedback arrived late.\n"
    "\n"
    "\n"
    "The marking felt unfair."
)


class _ConstantLLM(BaseLLMBackend):
    def complete(self, system_prompt: str, user_prompt: str) -> str:
        return "0.9"


def _seeded(page: str, monkeypatch) -> AppTest:
    monkeypatch.delenv("TEXT_ANONYMISER_PASSWORD", raising=False)
    run = AnonymizationPipeline(
        spacy_model=None, level=ProtectionLevel.FLAG, llm=_ConstantLLM(),
    ).run_text(TEXT)
    at = AppTest.from_file(str(ROOT / "pages" / page), default_timeout=60)
    at.session_state["run_results"] = [{
        "uploaded_name": "comments.txt",
        "raw_text": TEXT,
        "anonymized_text": run.text,
        "stats": run.stats,
        "records": run.records,
        "level_enum": ProtectionLevel.FLAG,
        "risk_threshold": 0.5,
    }]
    return at


def test_comparison_shows_risk_on_each_input_line(monkeypatch) -> None:
    at = _seeded("1_Comparison.py", monkeypatch)
    at.run()
    assert not at.exception

    page = " ".join(m.value for m in at.markdown)
    assert page.count(">0.90</span>") == 3
    for line in ("1", "3", "6"):
        assert f"<small>{line}</small>" in page


def test_privacy_metrics_renders_from_records(monkeypatch) -> None:
    at = _seeded("2_Privacy_Metrics.py", monkeypatch)
    at.run()
    assert not at.exception
