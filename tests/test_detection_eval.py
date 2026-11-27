from __future__ import annotations

import json
from pathlib import Path

import pytest

from anonymizer.detectors import BaseDetector, PIISpan
from benchmark.detection.evaluate import (
    DetectorUnavailable,
    _iou,
    build_detector,
    evaluate,
)
from benchmark.detection.gold import (
    GoldDocument,
    GoldSpan,
    GoldValidationError,
    load_gold,
)

GOLD_PATH = Path("benchmark/data/detection_gold.jsonl")


class FakeDetector(BaseDetector):
    def __init__(self, mapping: dict[str, list[PIISpan]]) -> None:
        self._mapping = mapping

    def detect(self, text: str) -> list[PIISpan]:
        return list(self._mapping.get(text, []))


def _doc(doc_id: str, text: str, spans: list[GoldSpan]) -> GoldDocument:
    return GoldDocument(id=doc_id, text=text, lang="en", spans=tuple(spans))


def test_iou_math() -> None:
    assert _iou(PIISpan(0, 10, "NAME"), PIISpan(0, 10, "NAME")) == 1.0
    assert _iou(PIISpan(0, 10, "NAME"), PIISpan(20, 30, "NAME")) == 0.0
    assert _iou(PIISpan(0, 10, "NAME"), PIISpan(5, 15, "NAME")) == pytest.approx(1 / 3)


def test_perfect_detection_scores_one() -> None:
    text = "Alice met Bob"
    gold = [_doc("d1", text, [GoldSpan(0, 5, "NAME"), GoldSpan(10, 13, "NAME")])]
    det = FakeDetector({text: [PIISpan(0, 5, "NAME"), PIISpan(10, 13, "NAME")]})

    report = _evaluate_with(det, gold)
    ov = report.modes["exact"].overall
    assert (ov.tp, ov.fp, ov.fn) == (2, 0, 0)
    assert ov.precision == 1.0 and ov.recall == 1.0 and ov.f1 == 1.0


def test_partial_vs_exact_matching() -> None:
    text = "Contact Dr. Alice Smith today"
    gold = [_doc("d1", text, [GoldSpan(12, 23, "NAME")])]
    det = FakeDetector({text: [PIISpan(12, 17, "NAME")]})

    report = _evaluate_with(det, gold, iou_threshold=0.5)
    exact = report.modes["exact"].overall
    partial = report.modes["partial"].overall

    assert (exact.tp, exact.fp, exact.fn) == (0, 1, 1)
    assert (partial.tp, partial.fp, partial.fn) == (0, 1, 1)


def test_partial_match_above_threshold() -> None:
    text = "Contact Alice Smith today"
    gold = [_doc("d1", text, [GoldSpan(8, 19, "NAME")])]
    det = FakeDetector({text: [PIISpan(8, 18, "NAME")]})

    report = _evaluate_with(det, gold, iou_threshold=0.5)
    exact = report.modes["exact"].overall
    partial = report.modes["partial"].overall
    assert (exact.tp, exact.fp, exact.fn) == (0, 1, 1)
    assert (partial.tp, partial.fp, partial.fn) == (1, 0, 0)
    assert partial.f1 == 1.0


def test_label_mismatch_is_not_a_match() -> None:
    text = "Thornwick is great"
    gold = [_doc("d1", text, [GoldSpan(0, 9, "LOCATION")])]
    det = FakeDetector({text: [PIISpan(0, 9, "ORG")]})

    report = _evaluate_with(det, gold)
    loc = report.modes["exact"].per_label["LOCATION"]
    org = report.modes["exact"].per_label["ORG"]
    assert (loc.tp, loc.fn) == (0, 1)
    assert (org.fp, org.tp) == (1, 0)


def test_precision_recall_with_mixed_counts() -> None:
    t1, t2 = "Alice and Bob", "Carol here"
    gold = [
        _doc("d1", t1, [GoldSpan(0, 5, "NAME"), GoldSpan(10, 13, "NAME")]),
        _doc("d2", t2, [GoldSpan(0, 5, "NAME")]),
    ]
    det = FakeDetector(
        {
            t1: [PIISpan(0, 5, "NAME"), PIISpan(10, 13, "NAME")],
            t2: [PIISpan(6, 10, "NAME")],
        }
    )
    report = _evaluate_with(det, gold)
    ov = report.modes["exact"].overall
    assert (ov.tp, ov.fp, ov.fn) == (2, 1, 1)
    assert ov.precision == pytest.approx(2 / 3)
    assert ov.recall == pytest.approx(2 / 3)
    assert ov.f1 == pytest.approx(2 / 3)


def test_negative_doc_with_false_positive() -> None:
    text = "The review was clear"
    gold = [_doc("d1", text, [])]
    det = FakeDetector({text: [PIISpan(4, 10, "NAME")]})
    report = _evaluate_with(det, gold)
    ov = report.modes["exact"].overall
    assert (ov.tp, ov.fp, ov.fn) == (0, 1, 0)
    assert ov.precision == 0.0
    assert ov.recall == 0.0


def test_out_of_label_predictions_ignored() -> None:
    text = "he said it was fine"
    gold = [_doc("d1", text, [])]
    det = FakeDetector({text: [PIISpan(0, 2, "PRONOUN")]})
    report = _evaluate_with(det, gold)
    ov = report.modes["exact"].overall
    assert (ov.tp, ov.fp, ov.fn) == (0, 0, 0)
    assert report.results_pred_count == 0


def _evaluate_with(det: BaseDetector, gold, iou_threshold: float = 0.5):
    import benchmark.detection.evaluate as ev

    orig = ev.build_detector
    try:
        ev.build_detector = lambda spec: det  # type: ignore[assignment]
        result = ev.evaluate_detector("fake", gold, iou_threshold)
    finally:
        ev.build_detector = orig
    result.results_pred_count = result.num_pred_spans  # type: ignore[attr-defined]
    return result


def _write(tmp_path: Path, *lines: str) -> Path:
    p = tmp_path / "gold.jsonl"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def test_loader_accepts_valid_and_ignores_blank_lines(tmp_path: Path) -> None:
    obj = {"id": "x1", "text": "Alice here", "lang": "en",
           "spans": [{"start": 0, "end": 5, "label": "NAME"}]}
    p = _write(tmp_path, json.dumps(obj), "", "   ")
    docs = load_gold(p)
    assert len(docs) == 1
    assert docs[0].spans[0] == GoldSpan(0, 5, "NAME")


def test_loader_rejects_out_of_bounds_span(tmp_path: Path) -> None:
    obj = {"id": "x1", "text": "short", "lang": "en",
           "spans": [{"start": 0, "end": 99, "label": "NAME"}]}
    p = _write(tmp_path, json.dumps(obj))
    with pytest.raises(GoldValidationError, match="out of bounds"):
        load_gold(p)


def test_loader_rejects_overlapping_spans(tmp_path: Path) -> None:
    obj = {"id": "x1", "text": "Alice Smith", "lang": "en",
           "spans": [{"start": 0, "end": 6, "label": "NAME"},
                     {"start": 5, "end": 11, "label": "NAME"}]}
    p = _write(tmp_path, json.dumps(obj))
    with pytest.raises(GoldValidationError, match="overlapping"):
        load_gold(p)


def test_loader_rejects_unknown_label(tmp_path: Path) -> None:
    obj = {"id": "x1", "text": "Alice here", "lang": "en",
           "spans": [{"start": 0, "end": 5, "label": "GHOST"}]}
    p = _write(tmp_path, json.dumps(obj))
    with pytest.raises(GoldValidationError, match="unknown label"):
        load_gold(p)


def test_loader_rejects_bad_lang(tmp_path: Path) -> None:
    obj = {"id": "x1", "text": "Alice here", "lang": "fr", "spans": []}
    p = _write(tmp_path, json.dumps(obj))
    with pytest.raises(GoldValidationError, match="lang"):
        load_gold(p)


def test_loader_rejects_missing_key(tmp_path: Path) -> None:
    p = _write(tmp_path, json.dumps({"id": "x1", "text": "hi", "lang": "en"}))
    with pytest.raises(GoldValidationError, match="missing required key"):
        load_gold(p)


def test_loader_rejects_duplicate_ids(tmp_path: Path) -> None:
    obj = {"id": "dup", "text": "hi", "lang": "en", "spans": []}
    p = _write(tmp_path, json.dumps(obj), json.dumps(obj))
    with pytest.raises(GoldValidationError, match="duplicate"):
        load_gold(p)


def test_loader_rejects_invalid_json(tmp_path: Path) -> None:
    p = _write(tmp_path, "{not json}")
    with pytest.raises(GoldValidationError, match="invalid JSON"):
        load_gold(p)


def test_loader_missing_file() -> None:
    with pytest.raises(GoldValidationError, match="not found"):
        load_gold("does/not/exist.jsonl")


def test_build_detector_regex_variants() -> None:
    from anonymizer.detectors import RegexDetector

    assert isinstance(build_detector("regex"), RegexDetector)
    assert isinstance(build_detector("regex:academic"), RegexDetector)
    assert isinstance(build_detector("regex:strict"), RegexDetector)


def test_build_detector_unknown_spec_raises() -> None:
    with pytest.raises(DetectorUnavailable):
        build_detector("bogus:thing")


def test_build_detector_combination_unions_spans() -> None:
    text = "Email ab@example.org and course QZX90417 now"
    combined = build_detector("regex+regex:academic")
    spans = combined.detect(text)
    labels = {s.label for s in spans}
    assert "EMAIL" in labels
    assert "COURSE_CODE" in labels


def test_regex_integration_over_gold_subset() -> None:
    docs = load_gold(GOLD_PATH)
    wanted = {"en-006", "en-008", "en-023", "neg-en-001"}
    subset = [d for d in docs if d.id in wanted]
    assert len(subset) == len(wanted)

    report = evaluate(subset, ["regex:academic"], gold_path=str(GOLD_PATH))
    res = report.results[0]
    assert res.available
    exact = res.modes["exact"]
    assert exact.per_label["EMAIL"].tp == 1
    assert exact.per_label["ID"].tp == 1
    assert exact.per_label["COURSE_CODE"].tp == 1
    assert exact.overall.fp == 0
    assert res.mean_latency_ms >= 0.0


def test_evaluate_skips_unavailable_detector() -> None:
    docs = load_gold(GOLD_PATH)[:3]
    report = evaluate(docs, ["spacy:__no_such_model__"], gold_path=str(GOLD_PATH))
    res = report.results[0]
    assert res.available is False
    assert res.skip_reason and "spaCy" in res.skip_reason


def test_email_domain_is_not_also_reported_as_handle() -> None:
    from anonymizer.detectors import RegexDetector

    text = "Mail s.johnson@example.org or ping @demo_handle_02"
    found = [(text[s.start:s.end], s.label) for s in RegexDetector(strict=True).detect(text)]
    assert ("s.johnson@example.org", "EMAIL") in found
    assert ("@demo_handle_02", "HANDLE") in found
    assert not any(label == "HANDLE" and surface == "@example" for surface, label in found)
