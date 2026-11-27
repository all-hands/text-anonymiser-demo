from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import ClassVar

import pytest

import anonymizer.pipeline as pl
from anonymizer.detectors import PIISpan
from anonymizer.pipeline import AnonymizationPipeline, SharedModelDetector
from anonymizer.run_config import RunConfig, build_detector_factory, build_pipeline

ROOT = Path(__file__).resolve().parent.parent


class FakeNER:
    built: ClassVar[list[str]] = []

    def __init__(self, model_name=None, ner_labels=None, **_) -> None:
        self.model_name = model_name
        FakeNER.built.append(model_name)

    def detect(self, text: str) -> list[PIISpan]:
        if self.model_name.endswith("_redacts"):
            return [PIISpan(0, len(text), "NAME")]
        return []


class FakeSharedModel:
    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self.busy = False
        self.overlap_detected = False
        self.detect_calls = 0

    def detect(self, text: str) -> list[PIISpan]:
        if self.busy:
            self.overlap_detected = True
        self.busy = True
        try:
            time.sleep(0.002)
            self.detect_calls += 1
            if self.model_id.endswith("_redacts"):
                return [PIISpan(0, len(text), "NAME")]
            return []
        finally:
            self.busy = False


_PHONE_URL_LINE = "Call me at +44 20 7946 0123 or see https://example.org/x."


def test_regex_pipelines_strict_vs_basic_interleaved() -> None:
    strict_pipe = build_pipeline(RunConfig(model=None, strict=True))
    basic_pipe = build_pipeline(RunConfig(model=None, strict=False))

    rounds = 25
    barrier = threading.Barrier(2)
    strict_out: list[str] = []
    basic_out: list[str] = []
    errors: list[Exception] = []

    def run_strict() -> None:
        try:
            for _ in range(rounds):
                barrier.wait()
                out, _ = strict_pipe.anonymize_text(_PHONE_URL_LINE)
                strict_out.append(out)
        except Exception as exc:  # pragma: no cover - failure reporting  # noqa: BLE001
            errors.append(exc)

    def run_basic() -> None:
        try:
            for _ in range(rounds):
                barrier.wait()
                out, _ = basic_pipe.anonymize_text(_PHONE_URL_LINE)
                basic_out.append(out)
        except Exception as exc:  # pragma: no cover - failure reporting  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=run_strict), threading.Thread(target=run_basic)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert len(strict_out) == rounds and len(basic_out) == rounds
    for out in strict_out:
        assert "[PHONE]" in out and "[URL]" in out, out
    for out in basic_out:
        assert "[PHONE]" not in out and "[URL]" not in out, out
        assert "https://example.org/x" in out and "+44 20 7946" in out, out


_EN_LINE = "the professor was excellent"
_NL_LINE = "de vakantie was uitstekend"


@pytest.fixture
def language_routing(monkeypatch):
    FakeNER.built = []
    monkeypatch.setattr(
        pl,
        "detect_corpus_language",
        lambda lines: "nl" if any("vakantie" in line for line in lines) else "en",
    )
    monkeypatch.setattr(
        pl,
        "model_for_language",
        lambda lang: {"en": "model_en_redacts", "nl": "model_nl_passthrough"}[lang],
    )
    monkeypatch.setattr(pl, "resolve_installed_model", lambda model: model)
    monkeypatch.setattr(pl, "SpacyNERDetector", FakeNER)


def _auto_language_session() -> AnonymizationPipeline:
    return build_pipeline(RunConfig(model="en_core_web_trf", auto_language=True))


def test_auto_language_sessions_interleaved_no_cross_contamination(
    language_routing,
) -> None:
    pipe_en = _auto_language_session()
    pipe_nl = _auto_language_session()

    rounds = 15
    barrier = threading.Barrier(2)
    en_out: list[str] = []
    nl_out: list[str] = []
    errors: list[Exception] = []

    def session(pipe, line, sink) -> None:
        try:
            for _ in range(rounds):
                barrier.wait()
                out, _stats = pipe.anonymize_text(line)
                sink.append(out)
        except Exception as exc:  # pragma: no cover - failure reporting  # noqa: BLE001
            errors.append(exc)

    threads = [
        threading.Thread(target=session, args=(pipe_en, _EN_LINE, en_out)),
        threading.Thread(target=session, args=(pipe_nl, _NL_LINE, nl_out)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert en_out == ["[NAME]"] * rounds
    assert nl_out == [_NL_LINE] * rounds

    assert pipe_en._detectors is not pipe_nl._detectors
    assert pipe_en._lazy_detector is not pipe_nl._lazy_detector
    assert pipe_en._lazy_detector.model_name == "model_en_redacts"
    assert pipe_nl._lazy_detector.model_name == "model_nl_passthrough"


def test_reset_language_removes_only_own_detector(language_routing) -> None:
    pipe_a = _auto_language_session()
    pipe_b = _auto_language_session()

    pipe_a.anonymize_text(_EN_LINE)
    pipe_b.anonymize_text(_EN_LINE)

    a_detector = pipe_a._lazy_detector
    b_detector = pipe_b._lazy_detector
    assert a_detector is not None and b_detector is not None
    assert a_detector is not b_detector
    assert a_detector in pipe_a._detectors and b_detector in pipe_b._detectors

    pipe_a.reset_language()
    assert a_detector not in pipe_a._detectors
    assert pipe_a._lazy_detector is None
    assert b_detector in pipe_b._detectors
    out, _ = pipe_b.anonymize_text(_EN_LINE)
    assert out == "[NAME]"

    out2, _ = pipe_a.anonymize_text(_EN_LINE)
    assert out2 == "[NAME]"
    assert pipe_a._lazy_detector is not None
    assert pipe_a._lazy_detector is not a_detector


def _make_shared_factory():
    cache: dict[str, tuple[FakeSharedModel, threading.Lock]] = {}

    def factory(model_spec: str, ner_labels) -> SharedModelDetector:
        if model_spec not in cache:
            cache[model_spec] = (FakeSharedModel(model_spec), threading.Lock())
        detector, lock = cache[model_spec]
        return SharedModelDetector(detector, lock)

    factory.cache = cache  # type: ignore[attr-defined]
    return factory


def _shared_auto_language_session(factory) -> AnonymizationPipeline:
    return build_pipeline(
        RunConfig(model="en_core_web_trf", auto_language=True),
        detector_factory=factory,
    )


def test_auto_language_sessions_share_one_model_per_language(
    language_routing,
) -> None:
    factory = _make_shared_factory()
    pipe_en = _shared_auto_language_session(factory)
    pipe_nl = _shared_auto_language_session(factory)

    rounds = 15
    barrier = threading.Barrier(2)
    en_out: list[str] = []
    nl_out: list[str] = []
    errors: list[Exception] = []

    def session(pipe, line, sink) -> None:
        try:
            for _ in range(rounds):
                barrier.wait()
                out, _stats = pipe.anonymize_text(line)
                sink.append(out)
        except Exception as exc:  # pragma: no cover - failure reporting  # noqa: BLE001
            errors.append(exc)

    threads = [
        threading.Thread(target=session, args=(pipe_en, _EN_LINE, en_out)),
        threading.Thread(target=session, args=(pipe_nl, _NL_LINE, nl_out)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert en_out == ["[NAME]"] * rounds
    assert nl_out == [_NL_LINE] * rounds

    assert set(factory.cache) == {"model_en_redacts", "model_nl_passthrough"}
    assert factory.cache["model_en_redacts"][0].detect_calls == rounds
    assert factory.cache["model_nl_passthrough"][0].detect_calls == rounds
    for model, _lock in factory.cache.values():
        assert not model.overlap_detected
    assert pipe_en._detectors is not pipe_nl._detectors


def test_reset_language_keeps_the_shared_model_loaded(language_routing) -> None:
    factory = _make_shared_factory()
    pipe_a = _shared_auto_language_session(factory)
    pipe_b = _shared_auto_language_session(factory)

    pipe_a.anonymize_text(_EN_LINE)
    pipe_b.anonymize_text(_EN_LINE)

    from anonymizer.demo_cache import ReplayDetector

    def wrappers(pipe):
        dets = [d.live_detector if isinstance(d, ReplayDetector) else d for d in pipe._detectors]
        return [d for d in dets if isinstance(d, SharedModelDetector)]

    wrap_a, wrap_b = wrappers(pipe_a), wrappers(pipe_b)
    assert len(wrap_a) == len(wrap_b) == 1
    assert wrap_a[0] is not wrap_b[0]
    shared = wrap_a[0].shared_detector
    assert wrap_b[0].shared_detector is shared

    pipe_a.reset_language()
    assert not any(isinstance(d, SharedModelDetector) for d in pipe_a._detectors)
    assert wrap_b[0] in pipe_b._detectors
    out, _ = pipe_b.anonymize_text(_EN_LINE)
    assert out == "[NAME]"

    out2, _ = pipe_a.anonymize_text(_EN_LINE)
    assert out2 == "[NAME]"
    [new_wrap] = [d for d in pipe_a._detectors if isinstance(d, SharedModelDetector)]
    assert new_wrap is not wrap_a[0]
    assert new_wrap.shared_detector is shared
    assert len(factory.cache) == 1


def test_shared_model_inference_is_serialised_by_the_lock() -> None:
    model = FakeSharedModel("model_en_redacts")
    lock = threading.Lock()
    wrappers = [SharedModelDetector(model, lock), SharedModelDetector(model, lock)]

    rounds = 25
    barrier = threading.Barrier(2)
    errors: list[Exception] = []

    def session(wrapper: SharedModelDetector) -> None:
        try:
            for _ in range(rounds):
                barrier.wait()
                assert wrapper.detect("some line")[0].label == "NAME"
        except Exception as exc:  # pragma: no cover - failure reporting  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=session, args=(w,)) for w in wrappers]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert model.detect_calls == 2 * rounds
    assert not model.overlap_detected
    assert all(w.shared_detector is model for w in wrappers)


def test_pipeline_vram_release_skips_shared_models() -> None:
    model = FakeSharedModel("model_en_redacts")
    wrapper = SharedModelDetector(model, threading.Lock())
    assert not hasattr(wrapper, "free_memory")

    pipe = build_pipeline(RunConfig(model=None))
    pipe._detectors.append(wrapper)
    pipe._free_detector_memory()
    assert wrapper.shared_detector is model

    class Owner:
        freed = False

        def detect(self, text):
            return []

        def free_memory(self) -> None:
            Owner.freed = True

    owner = Owner()
    pipe._detectors.append(owner)
    pipe._free_detector_memory()
    assert Owner.freed


class _Recording:
    last_args: tuple | None = None

    def __init__(self, *args, **kwargs) -> None:
        _Recording.last_args = (args, kwargs)

    def detect(self, text):  # pragma: no cover - not called here
        return []


def test_build_detector_factory_dispatch(monkeypatch) -> None:
    monkeypatch.setattr(pl, "SpacyNERDetector", _Recording)
    monkeypatch.setattr(pl, "GLiNERDetector", _Recording)

    labels = frozenset({"PERSON"})
    build_detector_factory("en_core_web_lg", labels)
    assert _Recording.last_args == ((), {"model_name": "en_core_web_lg", "ner_labels": labels})

    build_detector_factory("gliner:urchade/gliner_multi_pii-v1", labels)
    assert _Recording.last_args == (
        (), {"model_name": "urchade/gliner_multi_pii-v1"},
    )

    build_detector_factory("gliner_pii", labels)
    assert _Recording.last_args == ((), {})


def test_ui_cache_loads_one_model_for_every_session(monkeypatch, tmp_path) -> None:
    pytest.importorskip("streamlit", reason="the UI cache path needs the full dependency set (requirements-dev.lock.txt)")
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    from anonymizer import detectors

    loads: list[str] = []

    class CountingSpacy(FakeNER):
        def __init__(self, model_name=None, ner_labels=None, **kwargs) -> None:
            loads.append(model_name)
            super().__init__(model_name=model_name, ner_labels=ner_labels, **kwargs)

    sample = tmp_path / "sample_comments.txt"
    sample.write_text("Alice wrote this comment about the course.\n", encoding="utf-8")
    monkeypatch.setattr(detectors, "SpacyNERDetector", CountingSpacy)
    monkeypatch.setenv("TEXT_ANONYMISER_DEMO", "1")
    monkeypatch.setenv("TEXT_ANONYMISER_DEMO_DELAY", "0")
    monkeypatch.setenv("TEXT_ANONYMISER_DEMO_SAMPLE", str(sample))
    monkeypatch.delenv("TEXT_ANONYMISER_PASSWORD", raising=False)

    def run_session() -> AppTest:
        at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60)
        at.run()
        assert not at.exception
        [model_box] = [sb for sb in at.sidebar.selectbox if sb.label == "spaCy model"]
        model_box.set_value("Large (faster)")
        at.run()
        run = next(b for b in at.button if b.label == "Run")
        run.click()
        at.run()
        assert not at.exception, at.exception
        assert not at.error, [e.value for e in at.error]
        return at

    st.cache_resource.clear()
    try:
        first = run_session()
        second = run_session()
    finally:
        st.cache_resource.clear()

    assert loads == ["en_core_web_lg"], "the shared cache must load the model once"

    pipe_a = first.session_state["pipeline"]
    pipe_b = second.session_state["pipeline"]
    assert pipe_a is not pipe_b, "each session owns its own pipeline"
    from anonymizer.demo_cache import ReplayDetector

    def wrappers(pipe):
        dets = [d.live_detector if isinstance(d, ReplayDetector) else d for d in pipe._detectors]
        return [d for d in dets if isinstance(d, SharedModelDetector)]

    wrap_a, wrap_b = wrappers(pipe_a), wrappers(pipe_b)
    assert len(wrap_a) == len(wrap_b) == 1
    assert wrap_a[0] is not wrap_b[0]
    assert wrap_a[0].shared_detector is wrap_b[0].shared_detector
