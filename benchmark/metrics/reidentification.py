from __future__ import annotations

from ._embedding import DEFAULT_SENTENCE_MODEL, sentence_model
from .base import NOT_AVAILABLE, BaseMetric, MetricResult, non_empty_pairs


class ReidentificationAttack(BaseMetric):
    def __init__(self, model_name: str = DEFAULT_SENTENCE_MODEL) -> None:
        self._model_name = model_name
        self._model = None

    def _load(self) -> None:
        if self._model is None:
            self._model = sentence_model(self._model_name)

    def name(self) -> str:
        return "reidentification_attack"

    def compute(
        self, originals: list[str], transformed: list[str]
    ) -> MetricResult:
        import numpy as np

        self._load()

        pairs = non_empty_pairs(originals, transformed)
        if len(pairs) < 2:
            return MetricResult(
                self.name(), NOT_AVAILABLE, "higher_is_better",
                details={"note": "too few samples for attack simulation; not measured"},
            )

        origs, trans = zip(*pairs)
        emb_o = self._model.encode(list(origs), normalize_embeddings=True)
        emb_t = self._model.encode(list(trans), normalize_embeddings=True)

        sim_matrix = emb_t @ emb_o.T
        n = len(pairs)
        k5 = min(5, n)

        top1_hits = 0
        top5_hits = 0
        for i in range(n):
            ranked = np.argsort(sim_matrix[i])[::-1]
            if ranked[0] == i:
                top1_hits += 1
            if i in ranked[:k5]:
                top5_hits += 1

        top1_rate = top1_hits / n
        top5_rate = top5_hits / n
        random_baseline = 1.0 / n
        privacy_gain = 1.0 - top1_rate

        return MetricResult(
            self.name(),
            round(privacy_gain, 4),
            "higher_is_better",
            details={
                "top_1_attack_rate": round(top1_rate, 4),
                "top_5_attack_rate": round(top5_rate, 4),
                "random_baseline_top1": round(random_baseline, 4),
                "n_pairs": n,
            },
        )
