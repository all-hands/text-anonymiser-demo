from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path

import pytest

pytest.importorskip("streamlit", reason="Streamlit app tests need the full dependency set (requirements-dev.lock.txt)")

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
PAGES = sorted((ROOT / "pages").glob("*.py"))
LEVELS = ("Redact", "Flag", "Paraphrase", "Aggregate")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_KINDS = ("title", "header", "subheader", "markdown", "caption", "text", "info",
          "warning", "success", "error", "code", "json", "metric", "expander")


def _rendered(at: AppTest) -> str:
    parts: list[str] = []
    for kind in _KINDS:
        for el in getattr(at, kind, []):
            for attr in ("value", "label", "body"):
                v = getattr(el, attr, None)
                if isinstance(v, str):
                    parts.append(v)
    return "\n".join(parts)


OnText = Callable[[str, str], None]


def enter_demo_mode(monkeypatch) -> None:
    import socket

    monkeypatch.setenv("TEXT_ANONYMISER_DEMO", "1")
    monkeypatch.setenv("TEXT_ANONYMISER_DEMO_DELAY", "0")
    monkeypatch.delenv("TEXT_ANONYMISER_DEMO_SAMPLE", raising=False)
    monkeypatch.delenv("TEXT_ANONYMISER_PASSWORD", raising=False)

    def boom(*a, **k):
        raise AssertionError("network access attempted in demo mode")

    monkeypatch.setattr(socket.socket, "connect", boom)


@pytest.fixture
def demo_env(monkeypatch):
    enter_demo_mode(monkeypatch)


def _check(at: AppTest, where: str, on_text: OnText | None) -> None:
    assert not at.exception, (where, at.exception)
    assert not at.error, (where, [e.value for e in at.error])
    text = _rendered(at)
    assert text.strip(), (where, "rendered no text")
    if on_text is not None:
        on_text(where, text)


def _run(level: str, on_text: OnText | None) -> AppTest:
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=300)
    at.run()
    _check(at, "fresh", on_text)
    [box] = [sb for sb in at.sidebar.selectbox if sb.label == "spaCy model"]
    box.set_value("Regex only (no model)")
    at.sidebar.radio[0].set_value(level)
    at.run()
    _check(at, f"{level}: settings", on_text)
    next(b for b in at.button if b.label == "Run").click()
    at.run()
    _check(at, f"{level}: after run", on_text)
    return at


def sweep(level: str, on_text: OnText | None = None) -> AppTest:
    at = _run(level, on_text)
    for page in PAGES:
        pat = AppTest.from_file(str(page), default_timeout=120)
        pat.session_state["run_results"] = at.session_state["run_results"]
        pat.run()
        _check(pat, f"{level}: {page.name}", on_text)
    return at


@pytest.mark.parametrize("level", LEVELS)
def test_demo_sweep_every_level_and_page(demo_env, level) -> None:
    seen: list[str] = []
    at = sweep(level, lambda where, _text: seen.append(where))
    assert len(seen) == 3 + len(PAGES), seen
    [result] = at.session_state["run_results"]
    assert result["uploaded_name"] == "sample_comments.txt"
    out = result["anonymized_text"]
    assert out.strip()
    raw = (ROOT / "demo" / "sample_comments.txt").read_text(encoding="utf-8")
    emails = set(EMAIL.findall(raw))
    assert len(emails) >= 20
    assert not [e for e in emails if e in out], "a demo e-mail address survived"
    if level == "Aggregate":
        names = [t["name"] for t in json.loads(
            (ROOT / "demo" / "aggregate.json").read_text(encoding="utf-8"))["themes"]]
        assert all(n in out for n in names), "precomputed themes were not replayed"
