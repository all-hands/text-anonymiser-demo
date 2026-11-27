from __future__ import annotations

from typing import ClassVar

import pytest

import anonymizer.pipeline as pl
from anonymizer import language as lang
from anonymizer.pipeline import AnonymizationPipeline


class FakeSpacy:
    instances: ClassVar[list[FakeSpacy]] = []

    def __init__(self, model_name, ner_labels=None, **_):
        self.model_name = model_name
        FakeSpacy.instances.append(self)

    def detect(self, text):
        return []


@pytest.fixture
def pipe(monkeypatch):
    FakeSpacy.instances = []
    langs = iter(["en", "nl", "de", "fr", "es", "it"])
    monkeypatch.setattr(pl, "SpacyNERDetector", FakeSpacy)
    monkeypatch.setattr(lang, "spacy_available", lambda: True)
    monkeypatch.setattr(lang, "is_model_installed", lambda name: True)
    monkeypatch.setattr(pl, "detect_corpus_language", lambda lines: next(langs))
    return AnonymizationPipeline(auto_language=True)


def _spacy_models(p):
    return [d.model_name for d in p._detectors if isinstance(d, FakeSpacy)]


def test_second_batch_gets_fresh_detector_for_new_language(pipe):
    pipe.anonymize_lines(["Hello Jan"])
    assert _spacy_models(pipe) == ["en_core_web_trf"]
    pipe.anonymize_lines(["Hallo Jan"])
    assert _spacy_models(pipe) == ["nl_core_news_lg"]
    assert pipe._detected_language == "nl"


def test_reset_language_removes_detector_and_state(pipe):
    pipe.anonymize_lines(["Hello"])
    pipe.reset_language()
    assert _spacy_models(pipe) == []
    assert pipe._detected_language is None
    assert pipe._spacy_detector_added is False
    assert len(pipe._detectors) == 1


def test_reset_language_noop_without_auto_language(monkeypatch):
    monkeypatch.setattr(pl, "SpacyNERDetector", FakeSpacy)
    p = AnonymizationPipeline(spacy_model="en_core_web_trf", auto_language=False)
    before = list(p._detectors)
    p.reset_language()
    assert p._detectors == before
    assert p._spacy_detector_added is True


def test_reset_language_noop_before_first_use(pipe):
    pipe.reset_language()
    assert pipe._spacy_detector_added is False


def test_other_batch_entry_points_reset(pipe):
    pipe.anonymize_text("Hello")
    pipe.anonymize_text("Hallo")
    assert _spacy_models(pipe) == ["nl_core_news_lg"]
    pipe.anonymize_structured("Hallo")
    assert _spacy_models(pipe) == ["de_core_news_lg"]
    list(pipe.anonymize_stream(["Bonjour"]))
    assert _spacy_models(pipe) == ["fr_core_news_lg"]


def test_extra_patterns_survive_reset(monkeypatch):
    from anonymizer.detectors import CustomPatternDetector
    monkeypatch.setattr(pl, "SpacyNERDetector", FakeSpacy)
    monkeypatch.setattr(pl, "detect_corpus_language", lambda lines: "en")
    extra = CustomPatternDetector(patterns=[{"pattern": "X\\d", "label": "ID"}])
    p = AnonymizationPipeline(auto_language=True, extra_patterns=extra)
    p.anonymize_lines(["a"])
    p.reset_language()
    assert extra in p._detectors


def test_single_anonymize_calls_keep_language_until_reset(pipe):
    pipe.anonymize("Hello")
    pipe.anonymize("Hallo")
    assert _spacy_models(pipe) == ["en_core_web_trf"]
    pipe.reset_language()
    pipe.anonymize("Hallo")
    assert _spacy_models(pipe) == ["nl_core_news_lg"]
