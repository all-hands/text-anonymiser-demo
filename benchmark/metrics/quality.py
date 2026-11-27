from __future__ import annotations

import math

from .base import TRANSFORMED_ONLY, BaseMetric, MetricResult, non_empty_texts


class Perplexity(BaseMetric):
    pairing = TRANSFORMED_ONLY

    def __init__(self, model_name: str = "gpt2") -> None:
        self._model_name = model_name
        self._model = None
        self._tokenizer = None

    def _load(self):
        if self._model is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self._model_name)
            self._model = AutoModelForCausalLM.from_pretrained(self._model_name)
            self._model.eval()
            if torch.cuda.is_available():
                self._model = self._model.cuda()

    def name(self) -> str:
        return "perplexity"

    def compute(
        self, originals: list[str], transformed: list[str]
    ) -> MetricResult:
        import torch

        self._load()

        non_empty = non_empty_texts(transformed)
        if not non_empty:
            return MetricResult(self.name(), float("inf"), "lower_is_better")

        total_loss = 0.0
        total_tokens = 0
        device = next(self._model.parameters()).device

        for text in non_empty:
            encodings = self._tokenizer(
                text, return_tensors="pt", truncation=True, max_length=512,
            )
            input_ids = encodings.input_ids.to(device)

            if input_ids.shape[1] < 2:
                continue

            with torch.no_grad():
                outputs = self._model(input_ids, labels=input_ids)
                total_loss += outputs.loss.item() * (input_ids.shape[1] - 1)
                total_tokens += input_ids.shape[1] - 1

        if total_tokens == 0:
            return MetricResult(self.name(), float("inf"), "lower_is_better")

        ppl = math.exp(total_loss / total_tokens)

        return MetricResult(
            self.name(),
            round(ppl, 2),
            "lower_is_better",
            details={"total_tokens": total_tokens, "n_texts": len(non_empty)},
        )


class Fluency(BaseMetric):
    pairing = TRANSFORMED_ONLY

    def __init__(
        self,
        model_name: str = "textattack/distilbert-base-uncased-CoLA",
    ) -> None:
        self._model_name = model_name
        self._pipe = None

    def _load(self):
        if self._pipe is None:
            from transformers import pipeline
            self._pipe = pipeline(
                "text-classification",
                model=self._model_name,
                device=-1,
                truncation=True,
            )

    def name(self) -> str:
        return "fluency"

    def compute(
        self, originals: list[str], transformed: list[str]
    ) -> MetricResult:
        self._load()

        non_empty = non_empty_texts(transformed)
        if not non_empty:
            return MetricResult(self.name(), 0.0, "higher_is_better")

        results = self._pipe(non_empty, batch_size=32)

        acceptable = sum(
            1 for r in results
            if r["label"].lower() in ("acceptable", "label_1", "1")
        )
        score = acceptable / len(non_empty)

        return MetricResult(
            self.name(),
            round(score, 4),
            "higher_is_better",
            details={"acceptable": acceptable, "total": len(non_empty)},
        )
