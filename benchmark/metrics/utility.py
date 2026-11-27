from __future__ import annotations

from ._embedding import DEFAULT_SENTENCE_MODEL, sentence_model
from .base import BaseMetric, MetricResult, non_empty_pairs


class SemanticSimilarity(BaseMetric):
    def __init__(self, model_name: str = DEFAULT_SENTENCE_MODEL) -> None:
        self._model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            self._model = sentence_model(self._model_name)

    def name(self) -> str:
        return "semantic_similarity"

    def compute(
        self, originals: list[str], transformed: list[str]
    ) -> MetricResult:
        import numpy as np

        self._load()

        non_empty = non_empty_pairs(originals, transformed)
        if not non_empty:
            return MetricResult(self.name(), 0.0, "higher_is_better")

        origs, trans = zip(*non_empty)
        emb_o = self._model.encode(list(origs), normalize_embeddings=True)
        emb_t = self._model.encode(list(trans), normalize_embeddings=True)

        cosine_sims = np.sum(emb_o * emb_t, axis=1)
        mean_sim = float(np.mean(cosine_sims))

        return MetricResult(
            self.name(),
            round(mean_sim, 4),
            "higher_is_better",
            details={
                "std": round(float(np.std(cosine_sims)), 4),
                "min": round(float(np.min(cosine_sims)), 4),
                "max": round(float(np.max(cosine_sims)), 4),
                "n_pairs": len(non_empty),
            },
        )


class SentimentPreservation(BaseMetric):
    def __init__(self, model_name: str = "distilbert-base-uncased-finetuned-sst-2-english") -> None:
        self._model_name = model_name
        self._pipe = None

    def _load(self):
        if self._pipe is None:
            from transformers import pipeline
            self._pipe = pipeline(
                "sentiment-analysis",
                model=self._model_name,
                device=-1,
                truncation=True,
            )

    def name(self) -> str:
        return "sentiment_preservation"

    def compute(
        self, originals: list[str], transformed: list[str]
    ) -> MetricResult:
        self._load()

        non_empty = non_empty_pairs(originals, transformed)
        if not non_empty:
            return MetricResult(self.name(), 0.0, "higher_is_better")

        origs, trans = zip(*non_empty)

        batch_size = 32
        orig_labels = [
            r["label"] for r in self._pipe(list(origs), batch_size=batch_size)
        ]
        trans_labels = [
            r["label"] for r in self._pipe(list(trans), batch_size=batch_size)
        ]

        matches = sum(o == t for o, t in zip(orig_labels, trans_labels))
        preservation = matches / len(orig_labels)

        return MetricResult(
            self.name(),
            round(preservation, 4),
            "higher_is_better",
            details={
                "matched": matches,
                "total": len(orig_labels),
            },
        )


class BERTScoreMetric(BaseMetric):
    def __init__(self, model_type: str = "microsoft/deberta-xlarge-mnli") -> None:
        self._model_type = model_type

    def name(self) -> str:
        return "bert_score_f1"

    def compute(
        self, originals: list[str], transformed: list[str]
    ) -> MetricResult:
        from bert_score import score as bert_score

        non_empty = non_empty_pairs(originals, transformed)
        if not non_empty:
            return MetricResult(self.name(), 0.0, "higher_is_better")

        origs, trans = zip(*non_empty)
        P, R, F1 = bert_score(
            list(trans), list(origs),
            model_type=self._model_type,
            verbose=False,
        )
        mean_f1 = float(F1.mean())

        return MetricResult(
            self.name(),
            round(mean_f1, 4),
            "higher_is_better",
            details={
                "mean_precision": round(float(P.mean()), 4),
                "mean_recall": round(float(R.mean()), 4),
                "n_pairs": len(non_empty),
            },
        )
