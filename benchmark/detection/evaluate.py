from __future__ import annotations

import time
from dataclasses import dataclass, field

from anonymizer.detectors import (
    STRICT_NER_LABELS,
    BaseDetector,
    PIISpan,
    RegexDetector,
)
from benchmark.detection.gold import GoldDocument, GoldSpan

OUT_OF_SCOPE_LABELS: frozenset[str] = frozenset({"PRONOUN", "DEMOGRAPHIC"})

MatchMode = str
MATCH_MODES: tuple[str, str] = ("exact", "partial")


class DetectorUnavailable(RuntimeError): ...


class CombinedDetector(BaseDetector):
    def __init__(self, detectors: list[BaseDetector]) -> None:
        self._detectors = detectors

    def detect(self, text: str) -> list[PIISpan]:
        spans: list[PIISpan] = []
        for det in self._detectors:
            spans.extend(det.detect(text))
        return spans


def _build_part(spec: str) -> BaseDetector:
    spec = spec.strip()
    head, _, tail = spec.partition(":")
    head = head.lower()

    if head == "regex":
        mode = tail.lower()
        if mode in ("", "base"):
            return RegexDetector()
        if mode == "strict":
            return RegexDetector(strict=True)
        if mode == "academic":
            return RegexDetector(academic=True)
        raise DetectorUnavailable(f"unknown regex mode {tail!r} in spec {spec!r}")

    if head == "spacy":
        if not tail:
            raise DetectorUnavailable("spacy spec needs a model, e.g. 'spacy:en_core_web_sm'")
        from anonymizer.detectors import SpacyNERDetector

        try:
            return SpacyNERDetector(model_name=tail, ner_labels=STRICT_NER_LABELS)
        except Exception as exc:
            raise DetectorUnavailable(
                f"could not load spaCy model {tail!r}: {exc}"
            ) from exc

    if head == "gliner":
        from anonymizer.detectors import GLiNERDetector

        try:
            if tail:
                return GLiNERDetector(model_name=tail)
            return GLiNERDetector()
        except Exception as exc:
            raise DetectorUnavailable(
                f"could not load GLiNER model {tail or '(default)'}: {exc}"
            ) from exc

    if head == "presidio":
        from anonymizer.presidio_backend import PresidioDetector

        try:
            return PresidioDetector(spacy_model=tail or None)
        except Exception as exc:
            raise DetectorUnavailable(f"could not initialise Presidio: {exc}") from exc

    raise DetectorUnavailable(f"unknown detector spec {spec!r}")


def build_detector(spec: str) -> BaseDetector:
    parts = [p for p in spec.split("+") if p.strip()]
    if not parts:
        raise DetectorUnavailable(f"empty detector spec {spec!r}")
    if len(parts) == 1:
        return _build_part(parts[0])
    return CombinedDetector([_build_part(p) for p in parts])


def _iou(a: GoldSpan | PIISpan, b: GoldSpan | PIISpan) -> float:
    inter = max(0, min(a.end, b.end) - max(a.start, b.start))
    if inter == 0:
        return 0.0
    union = (a.end - a.start) + (b.end - b.start) - inter
    return inter / union if union > 0 else 0.0


def _is_match(g: GoldSpan, p: PIISpan, mode: MatchMode, thr: float) -> bool:
    if g.label != p.label:
        return False
    if mode == "exact":
        return g.start == p.start and g.end == p.end
    return _iou(g, p) >= thr


@dataclass
class LabelMetrics:
    label: str
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def support(self) -> int:
        return self.tp + self.fn

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return self.tp / denom if denom else 0.0

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return self.tp / denom if denom else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "support": self.support,
            "precision": round(self.precision, 6),
            "recall": round(self.recall, 6),
            "f1": round(self.f1, 6),
        }


@dataclass
class ModeMetrics:
    mode: MatchMode
    per_label: dict[str, LabelMetrics] = field(default_factory=dict)

    def _bucket(self, label: str) -> LabelMetrics:
        return self.per_label.setdefault(label, LabelMetrics(label))

    @property
    def overall(self) -> LabelMetrics:
        agg = LabelMetrics("OVERALL")
        for lm in self.per_label.values():
            agg.tp += lm.tp
            agg.fp += lm.fp
            agg.fn += lm.fn
        return agg

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "overall": self.overall.to_dict(),
            "per_label": {k: v.to_dict() for k, v in sorted(self.per_label.items())},
        }


@dataclass
class DetectorResult:
    spec: str
    available: bool
    mean_latency_ms: float = 0.0
    num_gold_spans: int = 0
    num_pred_spans: int = 0
    modes: dict[str, ModeMetrics] = field(default_factory=dict)
    skip_reason: str | None = None

    def to_dict(self) -> dict:
        return {
            "spec": self.spec,
            "available": self.available,
            "skip_reason": self.skip_reason,
            "mean_latency_ms": round(self.mean_latency_ms, 4),
            "num_gold_spans": self.num_gold_spans,
            "num_pred_spans": self.num_pred_spans,
            "modes": {k: v.to_dict() for k, v in self.modes.items()},
        }


@dataclass
class EvaluationReport:
    gold_path: str
    num_docs: int
    iou_threshold: float
    results: list[DetectorResult] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "gold_path": self.gold_path,
            "num_docs": self.num_docs,
            "iou_threshold": self.iou_threshold,
            "results": [r.to_dict() for r in self.results],
        }


def _score_document(
    gold: tuple[GoldSpan, ...],
    pred: list[PIISpan],
    mode: MatchMode,
    thr: float,
    metrics: ModeMetrics,
) -> None:
    candidates: list[tuple[float, int, int]] = []
    for gi, g in enumerate(gold):
        for pi, p in enumerate(pred):
            if _is_match(g, p, mode, thr):
                score = 1.0 if mode == "exact" else _iou(g, p)
                candidates.append((score, gi, pi))
    candidates.sort(key=lambda c: c[0], reverse=True)

    gold_used: set[int] = set()
    pred_used: set[int] = set()
    for _, gi, pi in candidates:
        if gi in gold_used or pi in pred_used:
            continue
        gold_used.add(gi)
        pred_used.add(pi)
        metrics._bucket(gold[gi].label).tp += 1

    for gi, g in enumerate(gold):
        if gi not in gold_used:
            metrics._bucket(g.label).fn += 1
    for pi, p in enumerate(pred):
        if pi not in pred_used:
            metrics._bucket(p.label).fp += 1


def evaluate_detector(
    spec: str,
    docs: list[GoldDocument],
    iou_threshold: float = 0.5,
) -> DetectorResult:
    try:
        detector = build_detector(spec)
    except DetectorUnavailable as exc:
        return DetectorResult(spec=spec, available=False, skip_reason=str(exc))

    modes = {m: ModeMetrics(m) for m in MATCH_MODES}
    total_latency = 0.0
    num_gold = 0
    num_pred = 0

    for doc in docs:
        t0 = time.perf_counter()
        pred = detector.detect(doc.text)
        total_latency += (time.perf_counter() - t0) * 1000.0
        pred = [p for p in pred if p.label not in OUT_OF_SCOPE_LABELS]
        num_gold += len(doc.spans)
        num_pred += len(pred)
        for mode, mm in modes.items():
            _score_document(doc.spans, pred, mode, iou_threshold, mm)

    return DetectorResult(
        spec=spec,
        available=True,
        mean_latency_ms=total_latency / len(docs) if docs else 0.0,
        num_gold_spans=num_gold,
        num_pred_spans=num_pred,
        modes=modes,
    )


def evaluate(
    docs: list[GoldDocument],
    detector_specs: list[str],
    iou_threshold: float = 0.5,
    gold_path: str = "",
) -> EvaluationReport:
    report = EvaluationReport(
        gold_path=gold_path,
        num_docs=len(docs),
        iou_threshold=iou_threshold,
    )
    for spec in detector_specs:
        report.results.append(evaluate_detector(spec, docs, iou_threshold))
    return report
