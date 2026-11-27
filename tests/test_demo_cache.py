from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

from anonymizer import demo_cache as dc
from anonymizer._version import __version__
from anonymizer.detectors import BaseDetector, PIISpan

ROOT = Path(__file__).resolve().parents[1]
DOC = json.loads((ROOT / dc.CACHE_RELPATH).read_text(encoding="utf-8"))
CACHE = dc.load_cache()
LINES = dc.corpus_lines()
BY_KEY = {dc.text_key(ln): ln for ln in LINES}

REQUIRED = {
    "spacy:en_core_web_trf", "spacy:en_core_web_lg", "presidio:en_core_web_lg",
    "gliner:nvidia/gliner-PII", "gliner:knowledgator/gliner-pii-base-v1.0",
}


def test_cache_was_built_from_the_committed_corpus_and_code() -> None:
    meta = DOC["meta"]
    assert DOC["format"] == dc.FORMAT
    assert meta["corpus_sha256"] == dc.corpus_sha256(), "demo corpus changed: rebuild the cache"
    assert meta["detector_code_sha256"] == dc.detector_code_sha256(ROOT), (
        "detector code changed: rebuild with scripts/build_demo_cache.py")
    assert meta["sets"] == [s["file"] for s in dc.demo_sets()]
    assert meta["texts"] == len(BY_KEY)
    assert meta["generator"] == "scripts/build_demo_cache.py"
    assert re.fullmatch(r"\d+\.\d+\.\d+", meta["version"]) and meta["version"] <= __version__
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", meta["built_on"])


def test_every_engine_covers_exactly_the_corpus() -> None:
    assert CACHE.models() >= REQUIRED
    for engine, entry in DOC["engines"].items():
        keys = set(entry["spans"])
        assert keys == set(BY_KEY), engine
        info = entry["info"]
        assert info["spec"] and info["texts"] == len(BY_KEY), engine
        assert info.get("model_version") or info.get("hf_revision") or info.get(
            "presidio_version"), engine


def test_spacy_engines_cover_every_detection_mode() -> None:
    for model in ("en_core_web_trf", "en_core_web_lg"):
        for strict, academic in ((True, False), (True, True), (False, False)):
            assert dc.engine_key(model, dc.ner_labels_for(strict, academic)) in DOC["engines"]


def test_spans_are_valid_offsets_into_their_text() -> None:
    for engine, entry in DOC["engines"].items():
        for key, spans in entry["spans"].items():
            text = BY_KEY[key]
            for start, end, label in spans:
                assert 0 <= start < end <= len(text), (engine, key)
                assert isinstance(label, str) and label, (engine, key)


def test_engine_key_follows_the_app_cache_key() -> None:
    assert dc.engine_key("en_core_web_lg", {"PERSON", "ORG"}) == "spacy:en_core_web_lg|ORG,PERSON"
    assert dc.engine_key("gliner:nvidia/gliner-PII", {"PERSON"}) == "gliner:nvidia/gliner-PII"
    assert dc.engine_key("presidio:en_core_web_lg", set()) == "presidio:en_core_web_lg"


class _Fake(BaseDetector):
    def __init__(self) -> None:
        self.calls = 0

    def detect(self, text: str) -> list[PIISpan]:
        self.calls += 1
        return [PIISpan(0, 1, "LIVE")]


def test_replay_detector_hits_falls_back_or_refuses() -> None:
    engine = "gliner:nvidia/gliner-PII"
    text = LINES[0]
    cached = CACHE.spans(engine, text)
    assert cached is not None
    fake = _Fake()
    made: list[int] = []

    def live() -> BaseDetector:
        made.append(1)
        return fake

    rd = dc.ReplayDetector(CACHE, engine, live)
    assert rd.detect(text) == cached and not made
    assert rd.detect("not a demo text at all") == [PIISpan(0, 1, "LIVE")]
    assert rd.detect("another one") and made == [1] and fake.calls == 2
    assert (rd.hits, rd.live_runs) == (1, 2)
    only = dc.ReplayDetector(CACHE, engine, None)
    assert only.detect(text) == cached
    with pytest.raises(dc.UncachedTextError):
        only.detect("not a demo text at all")


def test_coverage_counts_non_blank_lines() -> None:
    engine = "gliner:nvidia/gliner-PII"
    assert CACHE.coverage(engine, [LINES[0], "", "custom text"]) == (1, 2)


def test_missing_or_foreign_cache_is_empty(tmp_path) -> None:
    assert dc.load_cache(tmp_path / "absent.json").engines == {}
    (tmp_path / "bad.json").write_text('{"format": 99, "engines": {}}', encoding="utf-8")
    assert dc.load_cache(tmp_path / "bad.json").engines == {}


def _live(spec: str, labels) -> BaseDetector:
    from anonymizer.run_config import build_detector_factory

    return build_detector_factory(spec, labels)


@pytest.mark.parametrize("strict,academic", [(True, False), (True, True), (False, False)])
def test_replay_equals_live_spacy_lg_on_every_demo_text(strict, academic) -> None:
    pytest.importorskip("spacy")
    from anonymizer.language import is_model_installed

    if not is_model_installed("en_core_web_lg"):
        pytest.skip("en_core_web_lg not installed")
    labels = dc.ner_labels_for(strict, academic)
    det = _live("en_core_web_lg", labels)
    engine = dc.engine_key("en_core_web_lg", labels)
    for line in LINES:
        assert sorted(det.detect(line)) == CACHE.spans(engine, line), line[:60]


@pytest.mark.parametrize("spec", ["en_core_web_trf", "presidio:en_core_web_lg",
                                  "gliner:knowledgator/gliner-pii-base-v1.0",
                                  "gliner:nvidia/gliner-PII"])
def test_replay_equals_live_on_a_sample(spec, monkeypatch) -> None:
    pytest.importorskip("spacy")
    from anonymizer.language import is_model_installed
    from anonymizer.run_config import parse_model_spec

    parsed = parse_model_spec(spec)
    if parsed.kind == "presidio":
        pytest.importorskip("presidio_analyzer")
    if parsed.kind in ("spacy", "presidio") and not is_model_installed(parsed.name):
        pytest.skip(f"{parsed.name} not installed")
    if parsed.kind == "gliner":
        if os.environ.get("TEXT_ANONYMISER_TEST_GLINER") != "1":
            pytest.skip("set TEXT_ANONYMISER_TEST_GLINER=1 to compare GLiNER replay with live")
        pytest.importorskip("gliner")
        import huggingface_hub
        from huggingface_hub import constants

        if not isinstance(huggingface_hub.try_to_load_from_cache(
                parsed.name, "gliner_config.json"), str):
            pytest.skip(f"{spec} is not in the local Hugging Face cache")
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
        try:
            det = _live(spec, ())
        except Exception as exc:  # noqa: BLE001 (weights not in the local HF cache)
            pytest.skip(f"{spec} weights unavailable offline: {exc}")
    else:
        det = _live(spec, dc.STRICT_NER_LABELS)
    engine = dc.engine_key(spec, dc.STRICT_NER_LABELS)
    sample = LINES[::23]
    assert len(sample) >= 12
    for line in sample:
        assert sorted(det.detect(line)) == CACHE.spans(engine, line), line[:60]
