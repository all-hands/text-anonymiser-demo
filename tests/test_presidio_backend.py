from __future__ import annotations

import importlib.util

import pytest

from anonymizer.presidio_backend import (
    DEFAULT_SPACY_MODEL,
    PRESIDIO_LABEL_MAP,
    PresidioDetector,
)

PRESIDIO_INSTALLED = importlib.util.find_spec("presidio_analyzer") is not None


def test_nrp_maps_to_demographic_not_location() -> None:
    from anonymizer.detectors import SPACY_LABEL_MAP

    assert PRESIDIO_LABEL_MAP["NRP"] == "DEMOGRAPHIC"
    assert PRESIDIO_LABEL_MAP["NRP"] == SPACY_LABEL_MAP["NORP"]


@pytest.mark.parametrize(
    ("presidio_type", "internal"),
    [
        ("PERSON", "NAME"),
        ("EMAIL_ADDRESS", "EMAIL"),
        ("PHONE_NUMBER", "PHONE"),
        ("LOCATION", "LOCATION"),
        ("GPE", "LOCATION"),
        ("ORGANIZATION", "ORG"),
        ("DATE_TIME", "DATE"),
        ("URL", "URL"),
        ("US_SSN", "ID"),
        ("CREDIT_CARD", "ID"),
        ("IBAN_CODE", "ID"),
        ("IP_ADDRESS", "ID"),
    ],
)
def test_core_presidio_types_are_mapped(presidio_type: str, internal: str) -> None:
    assert PRESIDIO_LABEL_MAP[presidio_type] == internal


def test_default_spacy_model_is_en_core_web_lg() -> None:
    assert DEFAULT_SPACY_MODEL == "en_core_web_lg"


@pytest.mark.skipif(PRESIDIO_INSTALLED, reason="presidio extra is installed")
def test_guarded_import_raises_with_install_hint() -> None:
    with pytest.raises(ImportError, match=r"(?i)presidio extra"):
        PresidioDetector()


@pytest.mark.skipif(PRESIDIO_INSTALLED, reason="presidio extra is installed")
def test_benchmark_spec_reports_unavailable_without_extra() -> None:
    from benchmark.detection.evaluate import DetectorUnavailable, build_detector

    with pytest.raises(DetectorUnavailable, match=r"(?i)presidio"):
        build_detector("presidio")


@pytest.fixture(scope="module")
def detector() -> PresidioDetector:
    pytest.importorskip("presidio_analyzer", reason="presidio extra not installed")
    return PresidioDetector()


@pytest.mark.skipif(not PRESIDIO_INSTALLED, reason="presidio extra not installed")
def test_spacy_model_override_is_respected() -> None:
    det = PresidioDetector(spacy_model="en_core_web_lg")
    assert det._spacy_model == "en_core_web_lg"
    det = PresidioDetector(spacy_model=None)
    assert det._spacy_model == DEFAULT_SPACY_MODEL


@pytest.mark.skipif(not PRESIDIO_INSTALLED, reason="presidio extra not installed")
def test_detects_email_and_national_mobile(detector: PresidioDetector) -> None:
    text = "Contact maria92@example.com or call 691 234 5678 today."
    found = {(text[s.start:s.end], s.label) for s in detector.detect(text)}
    assert ("maria92@example.com", "EMAIL") in found
    assert ("691 234 5678", "PHONE") in found


@pytest.mark.skipif(not PRESIDIO_INSTALLED, reason="presidio extra not installed")
def test_detects_initials(detector: PresidioDetector) -> None:
    text = "Supervised by J.S. last semester."
    found = {(text[s.start:s.end], s.label) for s in detector.detect(text)}
    assert ("J.S.", "NAME") in found


@pytest.mark.skipif(not PRESIDIO_INSTALLED, reason="presidio extra not installed")
def test_detects_person_via_spacy_recognizer(detector: PresidioDetector) -> None:
    text = "Professor Sarah Johnson gave excellent feedback."
    found = {(text[s.start:s.end], s.label) for s in detector.detect(text)}
    assert any(label == "NAME" and "Sarah Johnson" in surface for surface, label in found)


@pytest.mark.skipif(not PRESIDIO_INSTALLED, reason="presidio extra not installed")
def test_results_are_deduplicated(detector: PresidioDetector) -> None:
    text = "Call +44 20 7946 0958 now."
    spans = detector.detect(text)
    assert len(spans) == len(set(spans))
    assert any(s.label == "PHONE" for s in spans)


@pytest.mark.skipif(not PRESIDIO_INSTALLED, reason="presidio extra not installed")
def test_url_inside_email_is_dropped(detector: PresidioDetector) -> None:
    text = "Mail s.johnson@example.org or ping @demo_handle_02."
    found = {(text[s.start:s.end], s.label) for s in detector.detect(text)}
    assert ("s.johnson@example.org", "EMAIL") in found
    assert not any(
        label == "URL" and surface in "s.johnson@example.org"
        for surface, label in found
    )


@pytest.mark.skipif(not PRESIDIO_INSTALLED, reason="presidio extra not installed")
def test_benchmark_spec_builds_backend(detector: PresidioDetector) -> None:
    from benchmark.detection.evaluate import build_detector

    built = build_detector("presidio")
    assert isinstance(built, PresidioDetector)


@pytest.mark.skipif(not PRESIDIO_INSTALLED, reason="presidio extra not installed")
def test_cli_detector_factory_builds_presidio() -> None:
    from anonymizer.detectors import STRICT_NER_LABELS
    from anonymizer.run_config import build_detector_factory as _build_detector_factory

    det = _build_detector_factory("presidio", STRICT_NER_LABELS)
    assert isinstance(det, PresidioDetector)
    assert det._spacy_model == DEFAULT_SPACY_MODEL

    det = _build_detector_factory("presidio:en_core_web_lg", STRICT_NER_LABELS)
    assert isinstance(det, PresidioDetector)
    assert det._spacy_model == "en_core_web_lg"


def test_cli_detector_factory_delegates_non_presidio_specs(monkeypatch) -> None:
    import anonymizer.pipeline as pipeline_mod
    from anonymizer.run_config import build_detector_factory as _build_detector_factory

    sentinel = object()
    seen: dict = {}

    def fake_default(spec: str, labels) -> object:
        seen["spec"], seen["labels"] = spec, labels
        return sentinel

    monkeypatch.setattr(pipeline_mod, "default_detector_factory", fake_default)
    out = _build_detector_factory("en_core_web_trf", {"PERSON"})
    assert out is sentinel
    assert seen == {"spec": "en_core_web_trf", "labels": {"PERSON"}}

    out = _build_detector_factory("gliner_pii", set())
    assert out is sentinel
    assert seen == {"spec": "gliner_pii", "labels": set()}
