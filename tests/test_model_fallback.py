from __future__ import annotations

import warnings
from pathlib import Path

import pytest

import anonymizer.pipeline as pl
from anonymizer import language as lang
from anonymizer.pipeline import AnonymizationPipeline

ROOT = Path(__file__).resolve().parent.parent


def _installed(monkeypatch, *names: str) -> None:
    monkeypatch.setattr(lang, "spacy_available", lambda: True)
    monkeypatch.setattr(lang, "is_model_installed", lambda n: n in names)


def test_installed_model_is_used_unchanged(monkeypatch):
    _installed(monkeypatch, "en_core_web_trf", "en_core_web_lg")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert lang.resolve_installed_model("en_core_web_trf") == "en_core_web_trf"


@pytest.mark.parametrize(
    ("installed", "expected"),
    [
        (("en_core_web_lg", "en_core_web_md"), "en_core_web_lg"),
        (("en_core_web_md",), "en_core_web_md"),
    ],
)
def test_missing_trf_falls_back_to_best_installed_english(monkeypatch, installed, expected):
    _installed(monkeypatch, *installed)
    with pytest.warns(UserWarning, match="'en_core_web_trf' is not installed"):
        assert lang.resolve_installed_model("en_core_web_trf") == expected


def test_missing_language_model_falls_back_to_english(monkeypatch):
    _installed(monkeypatch, "en_core_web_lg")
    with pytest.warns(UserWarning, match="'el_core_news_lg' is not installed"):
        assert lang.resolve_installed_model("el_core_news_lg") == "en_core_web_lg"


def test_no_model_at_all_degrades_to_regex_only(monkeypatch):
    _installed(monkeypatch)
    with pytest.warns(UserWarning, match="regex-only"):
        assert lang.resolve_installed_model("en_core_web_trf") is None


def test_pipeline_auto_language_uses_installed_model(monkeypatch):
    _installed(monkeypatch, "en_core_web_lg")
    loaded: list[str] = []

    class Fake:
        def __init__(self, model_name, ner_labels=None, **_):
            loaded.append(model_name)

        def detect(self, text):
            return []

    monkeypatch.setattr(pl, "SpacyNERDetector", Fake)
    monkeypatch.setattr(pl, "detect_corpus_language", lambda lines: "en")
    p = AnonymizationPipeline(auto_language=True)
    with pytest.warns(UserWarning, match="falling back to 'en_core_web_lg'"):
        p.anonymize_lines(["Contact me at jane@example.org please"])
    assert loaded == ["en_core_web_lg"]
    assert any("en_core_web_lg" in w for w in p.language_warnings)


def test_pipeline_auto_language_without_any_model_is_regex_only(monkeypatch):
    _installed(monkeypatch)

    def boom(*a, **k):
        raise AssertionError("no detector may be built without a model")

    monkeypatch.setattr(pl, "SpacyNERDetector", boom)
    monkeypatch.setattr(pl, "detect_corpus_language", lambda lines: "en")
    p = AnonymizationPipeline(auto_language=True)
    with pytest.warns(UserWarning, match="regex-only"):
        out = p.anonymize_lines(["Contact me at jane@example.org please"])
    assert "jane@example.org" not in out[0]
    assert any("regex-only" in w for w in p.language_warnings)


def _apptest(monkeypatch, *installed: str):
    pytest.importorskip("streamlit", reason="Streamlit app tests need the full dependency set (requirements-dev.lock.txt)")
    spacy_util = pytest.importorskip("spacy.util")
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("TEXT_ANONYMISER_DEMO", "1")
    monkeypatch.setattr(spacy_util, "is_package", lambda n: n in installed)
    return AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=120)


def _model_box(at, label="spaCy model"):
    return next(sb for sb in at.sidebar.selectbox if sb.label == label)


def _live_options(box) -> list[str]:
    from app_sidebar import PRECOMPUTED_SUFFIX

    opts = list(box.options)
    marked = [o for o in opts if o.endswith(PRECOMPUTED_SUFFIX)]
    assert opts[len(opts) - 1 - len(marked):-1] == marked, opts
    return [o for o in opts if o not in marked]


def test_ui_offers_only_installed_models_defaulting_to_best(monkeypatch):
    at = _apptest(monkeypatch, "en_core_web_lg")
    at.run()
    assert not at.exception
    box = _model_box(at)
    assert _live_options(box) == ["Large (faster)", "Regex only (no model)"]
    assert box.value == "Large (faster)"


def test_ui_prefers_trf_when_installed(monkeypatch):
    at = _apptest(monkeypatch, "en_core_web_trf", "en_core_web_lg", "en_core_web_md")
    at.run()
    box = _model_box(at)
    assert box.options[0] == "Transformer (most accurate)"
    assert box.value == "Transformer (most accurate)"


def test_ui_defaults_to_regex_only_when_no_model(monkeypatch):
    at = _apptest(monkeypatch)
    at.run()
    assert not at.exception
    box = _model_box(at)
    assert _live_options(box) == ["Regex only (no model)"]
    assert box.value == "Regex only (no model)"
    assert any("No spaCy model is installed" in c.value for c in at.sidebar.caption)


@pytest.mark.parametrize("auto", [False, True])
def test_run_with_only_lg_installed_does_not_crash(monkeypatch, auto):
    pytest.importorskip("lingua")
    at = _apptest(monkeypatch, "en_core_web_lg")
    at.run()
    assert not at.exception
    if auto:
        next(t for t in at.sidebar.toggle if t.label == "Auto-detect language").set_value(True)
        at.run()
        assert not at.exception
    next(b for b in at.button if b.label == "Run").click()
    at.run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert at.session_state["run_results"]
