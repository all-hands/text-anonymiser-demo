from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("streamlit", reason="Streamlit app tests need the full dependency set (requirements-dev.lock.txt)")

if importlib.util.find_spec("presidio_analyzer") is None:
    pytest.skip("presidio extra not installed", allow_module_level=True)

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent

MODEL_TYPE_OPTION = "Presidio (rules + spaCy)"


def _fresh_app() -> AppTest:
    return AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60)


def test_presidio_option_offered_in_model_type_radio() -> None:
    at = _fresh_app()
    at.run()
    assert not at.exception
    radios = [r for r in at.sidebar.radio if r.label == "Model type"]
    assert radios, "Model type radio not found"
    assert MODEL_TYPE_OPTION in radios[0].options


def test_selecting_presidio_shows_model_selectbox() -> None:
    at = _fresh_app()
    at.run()
    assert not at.exception
    radio = next(r for r in at.sidebar.radio if r.label == "Model type")
    radio.set_value(MODEL_TYPE_OPTION)
    at.run()
    assert not at.exception
    boxes = [sb for sb in at.sidebar.selectbox if sb.label == "Presidio NLP model (spaCy)"]
    assert boxes, "Presidio NLP model selectbox not found"
    assert boxes[0].options[0] == "en_core_web_lg"
