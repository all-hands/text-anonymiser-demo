from __future__ import annotations

import json
import re
import socket

import pytest

from anonymizer.aggregator import Aggregator, ThemesModel
from anonymizer.llm import demo_backend as db
from anonymizer.llm.demo_backend import DemoBackend, is_demo_mode
from anonymizer.paraphraser import _SYSTEM_PROMPT as PARA_PROMPT
from anonymizer.paraphraser import Paraphraser
from anonymizer.quasi_identifiers import LLM_RISK_SYSTEM_PROMPT, _parse_llm_score

COMMENT = (
    "Honestly, [NAME] was a really great lecturer. I don't think the exam "
    "matched the material. The slides were good, thanks [NAME] for the help. "
    "Contact [EMAIL] for the project group."
)
COMMENTS = [
    COMMENT,
    "The exam was too hard and the grading unclear.",
    "The project lab sessions were useful.",
    "Nothing in particular to say.",
]
WORD = re.compile(r"[A-Za-z][A-Za-z'-]*")


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket.socket, "connect", boom)


def test_paraphrase_deterministic_and_keeps_placeholders() -> None:
    be = DemoBackend(delay=0)
    out1 = be.complete(PARA_PROMPT, COMMENT)
    out2 = DemoBackend(delay=0).complete(PARA_PROMPT, COMMENT)
    assert out1 == out2 != COMMENT
    assert sorted(re.findall(r"\[[A-Z_0-9]+\]", out1)) == sorted(
        re.findall(r"\[[A-Z_0-9]+\]", COMMENT)
    )


def test_paraphrase_adds_only_fixed_wording() -> None:
    out = DemoBackend(delay=0).complete(PARA_PROMPT, COMMENT)
    allowed = {w.lower() for w in WORD.findall(COMMENT)}
    for repl in db._SUBSTITUTIONS.values():
        allowed |= {w.lower() for w in WORD.findall(repl)}
    extra = {w.lower() for w in WORD.findall(out)} - allowed
    assert not extra, extra


def test_paraphrase_through_paraphraser_handles_batch_and_blank() -> None:
    res = Paraphraser(DemoBackend(delay=0)).paraphrase_batch(
        [COMMENT, "", "Simple."], max_workers=2
    )
    assert [r.original for r in res] == [COMMENT, "", "Simple."]
    assert res[1].paraphrased == ""
    assert all(r.paraphrased for r in (res[0], res[2]))


def test_risk_score_is_parseable() -> None:
    raw = DemoBackend(delay=0).complete(LLM_RISK_SYSTEM_PROMPT, COMMENT)
    score = _parse_llm_score(raw)
    assert score is not None and 0.0 <= score <= 1.0


def test_structured_validates_against_real_schema() -> None:
    be = DemoBackend(delay=0)
    numbered = "\n".join(f"{i}. {c}" for i, c in enumerate(COMMENTS, 1))
    raw = be.complete_structured(
        "sys", f"Total comments: {len(COMMENTS)}\n\nComments:\n{numbered}",
        ThemesModel.model_json_schema(),
    )
    model = ThemesModel.model_validate_json(raw)
    covered = sorted(i for t in model.themes for i in t.source_indices)
    assert covered == [1, 2, 3, 4]
    assert all(t.comment_count == len(t.source_indices) for t in model.themes)
    assert raw == be.complete_structured(
        "sys", f"Total comments: {len(COMMENTS)}\n\nComments:\n{numbered}", {}
    )


def test_aggregator_end_to_end_and_no_foreign_text() -> None:
    summaries, filtered = Aggregator(DemoBackend(delay=0)).aggregate(COMMENTS)
    assert sum(s.comment_count for s in summaries) == len(filtered) == 4
    blob = " ".join(
        [s.summary + " " + " ".join(x.name for x in s.subthemes) for s in summaries]
    )
    assert "Maria" not in blob and "@" not in blob


def test_structured_with_unparseable_prompt_still_valid() -> None:
    raw = DemoBackend(delay=0).complete_structured("s", "no numbered lines", {})
    assert ThemesModel.model_validate_json(raw).themes


def test_delay_env_and_default(monkeypatch) -> None:
    slept: list[float] = []
    monkeypatch.setattr(db.time, "sleep", slept.append)
    monkeypatch.delenv(db.DELAY_ENV_VAR, raising=False)
    DemoBackend().complete(PARA_PROMPT, "Hi there.")
    monkeypatch.setenv(db.DELAY_ENV_VAR, "0")
    DemoBackend().complete(PARA_PROMPT, "Hi there.")
    assert slept == [0.3]


def test_is_demo_mode(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(db, "_marker_paths", lambda: (tmp_path / db.DEMO_MARKER, tmp_path / "absent"))
    monkeypatch.delenv(db.DEMO_ENV_VAR, raising=False)
    assert not is_demo_mode()
    monkeypatch.setenv(db.DEMO_ENV_VAR, "1")
    assert is_demo_mode()
    monkeypatch.setenv(db.DEMO_ENV_VAR, "0")
    assert not is_demo_mode()


def test_demo_marker_switches_on_only_when_the_variable_is_unset(monkeypatch, tmp_path) -> None:
    marker = tmp_path / db.DEMO_MARKER
    monkeypatch.setattr(db, "_marker_paths", lambda: (marker, tmp_path / "absent"))
    monkeypatch.delenv(db.DEMO_ENV_VAR, raising=False)
    assert not is_demo_mode()
    marker.write_text("", encoding="utf-8")
    assert is_demo_mode()
    for off in ("0", "false", "No", "OFF"):
        monkeypatch.setenv(db.DEMO_ENV_VAR, off)
        assert not is_demo_mode(), off
    monkeypatch.setenv(db.DEMO_ENV_VAR, "on")
    assert is_demo_mode()
    monkeypatch.setenv(db.DEMO_ENV_VAR, "maybe")
    assert is_demo_mode()


def test_json_output_is_plain_json() -> None:
    raw = DemoBackend(delay=0).complete_structured("s", "1. exam", {})
    assert "themes" in json.loads(raw)
