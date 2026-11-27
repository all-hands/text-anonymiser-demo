from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("streamlit", reason="Streamlit app tests need the full dependency set (requirements-dev.lock.txt)")

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "streamlit_app.py")
SET_TITLES = [s["title"] for s in json.loads(
    (ROOT / "demo" / "sets" / "index.json").read_text(encoding="utf-8"))["sets"]]


@pytest.fixture
def demo_env(monkeypatch):
    import socket

    monkeypatch.setenv("TEXT_ANONYMISER_DEMO", "1")
    monkeypatch.setenv("TEXT_ANONYMISER_DEMO_DELAY", "0")
    monkeypatch.delenv("TEXT_ANONYMISER_DEMO_SAMPLE", raising=False)
    monkeypatch.delenv("TEXT_ANONYMISER_PASSWORD", raising=False)

    def boom(*a, **k):
        raise AssertionError("network access attempted in demo mode")

    monkeypatch.setattr(socket.socket, "connect", boom)


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception
    return at


def _pick_gliner(at: AppTest) -> None:
    [mt] = [r for r in at.sidebar.radio if r.label == "Model type"]
    mt.set_value("GLiNER (zero-shot)")
    at.run()
    [box] = [sb for sb in at.sidebar.selectbox if sb.label == "GLiNER model"]
    assert all("precomputed" in o for o in box.options)
    box.set_value(next(o for o in box.options if o.startswith("NVIDIA PII")))
    at.run()


def _run(at: AppTest) -> None:
    next(b for b in at.button if b.label == "Run").click()
    at.run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]


def _infos(at: AppTest) -> str:
    return "\n".join(i.value for i in at.info)


@pytest.mark.parametrize("set_title", SET_TITLES)
def test_demo_set_with_cache_only_engine_replays(demo_env, set_title) -> None:
    at = _app()
    [sets] = [sb for sb in at.selectbox if sb.label == "Demo text set"]
    idx = next(i for i in sets.options if str(i).startswith(set_title))
    sets.set_value(sets.options.index(idx) if isinstance(sets.options[0], str) else idx)
    at.run()
    _pick_gliner(at)
    _run(at)
    [result] = at.session_state["run_results"]
    assert result["anonymized_text"].strip()
    note = result["demo_note"]
    assert note and "Precomputed result" in note and "gliner-PII" in note
    assert "ran live on this server" not in note
    assert "Precomputed result" in _infos(at)


def test_pasted_text_with_cache_only_engine_is_explained(demo_env) -> None:
    at = _app()
    at.text_area(key="demo_paste").input("My tutor Quentin Example never answers.")
    at.run()
    _pick_gliner(at)
    next(b for b in at.button if b.label == "Run").click()
    at.run()
    assert not at.exception
    assert at.session_state["run_results"] == []
    assert any("demo texts only" in w.value for w in at.warning)


def test_pasted_text_with_installed_spacy_runs_live(demo_env) -> None:
    from anonymizer.language import is_model_installed

    if not is_model_installed("en_core_web_lg"):
        pytest.skip("en_core_web_lg not installed")
    at = _app()
    at.text_area(key="demo_paste").input("Thanks to Quentin Example for the help.")
    at.run()
    [box] = [sb for sb in at.sidebar.selectbox if sb.label == "spaCy model"]
    box.set_value(next(o for o in box.options if o.startswith("Large")))
    at.run()
    _run(at)
    [result] = at.session_state["run_results"]
    assert result["uploaded_name"] == "pasted_text.txt"
    assert result["demo_note"] is None
    assert "Quentin Example" not in result["anonymized_text"]


def test_demo_widgets_absent_when_demo_mode_is_off() -> None:
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception
    assert not [sb for sb in at.selectbox if sb.label == "Demo text set"]
    assert not [t for t in at.text_area if t.key == "demo_paste"]
    assert not any("precomputed" in o for sb in at.sidebar.selectbox for o in sb.options)


def test_presidio_replay_names_its_versions(demo_env) -> None:
    at = _app()
    [mt] = [r for r in at.sidebar.radio if r.label == "Model type"]
    mt.set_value("Presidio (rules + spaCy)")
    at.run()
    _run(at)
    [result] = at.session_state["run_results"]
    note = result["demo_note"]
    assert "Presidio 2." in note and "version 3." in note and "?" not in note
