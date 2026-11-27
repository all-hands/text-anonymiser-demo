from __future__ import annotations

from ._embedding import DEFAULT_SENTENCE_MODEL, sentence_model
from .base import NOT_AVAILABLE, BaseMetric, MetricResult, non_empty_pairs


class EmbeddingDistance(BaseMetric):
    def __init__(self, model_name: str = DEFAULT_SENTENCE_MODEL) -> None:
        self._model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            self._model = sentence_model(self._model_name)

    def name(self) -> str:
        return "embedding_distance"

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
        distances = 1.0 - cosine_sims
        mean_dist = float(np.mean(distances))

        return MetricResult(
            self.name(),
            round(mean_dist, 4),
            "higher_is_better",
            details={
                "mean_cosine_similarity": round(1.0 - mean_dist, 4),
                "std_distance": round(float(np.std(distances)), 4),
                "n_pairs": len(non_empty),
            },
        )


class AuthorshipResistance(BaseMetric):
    def __init__(self, group_size: int = 5) -> None:
        self._group_size = group_size

    def name(self) -> str:
        return "authorship_resistance"

    def compute(
        self, originals: list[str], transformed: list[str]
    ) -> MetricResult:
        import numpy as np
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import cross_val_score

        non_empty = non_empty_pairs(originals, transformed)
        if len(non_empty) < 4:
            return MetricResult(self.name(), NOT_AVAILABLE, "higher_is_better",
                                details={"note": "too few samples; not measured"})

        _, trans = zip(*non_empty)
        labels = [i // self._group_size for i in range(len(trans))]

        n_classes = len(set(labels))
        if n_classes < 2:
            return MetricResult(self.name(), NOT_AVAILABLE, "higher_is_better",
                                details={"note": "single author group; not measured"})

        vec = TfidfVectorizer(max_features=3000, stop_words="english")
        X = vec.fit_transform(list(trans))

        cv_folds = min(5, min(np.bincount(labels)))
        cv_folds = max(cv_folds, 2)

        clf = LogisticRegression(max_iter=300, solver="saga")
        try:
            scores = cross_val_score(clf, X, labels, cv=cv_folds, scoring="accuracy")
        except ValueError:
            return MetricResult(self.name(), NOT_AVAILABLE, "higher_is_better",
                                details={"note": "cv failed; not measured"})

        attribution_acc = float(np.mean(scores))
        resistance = 1.0 - attribution_acc

        return MetricResult(
            self.name(),
            round(resistance, 4),
            "higher_is_better",
            details={
                "attribution_accuracy": round(attribution_acc, 4),
                "n_classes": n_classes,
                "n_samples": len(trans),
                "grouping": f"synthetic: consecutive blocks of {self._group_size}",
            },
        )
