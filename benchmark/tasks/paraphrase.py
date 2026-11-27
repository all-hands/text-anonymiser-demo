from __future__ import annotations

import time

from benchmark.adapters.base import ModelAdapter

from .base import BenchmarkTask, TaskResult

_SYSTEM_PROMPT = (
    "You are a professional text rewriter specialising in academic feedback "
    "anonymization. Your goal is to rewrite the comment so that the original "
    "author's writing style is completely unrecognisable, while keeping every "
    "factual point, sentiment, and suggestion intact.\n\n"
    "Rules:\n"
    "1. Preserve the exact meaning, sentiment, and all factual points.\n"
    "2. Use a completely neutral, generic academic writing style.\n"
    "3. Do NOT add, invent, or remove any information.\n"
    "4. Keep placeholder tokens like [NAME], [EMAIL], [ORG] etc. exactly as "
    "they appear — do not expand or remove them.\n"
    "5. Return ONLY the rewritten comment, nothing else.\n"
    "6. Maintain roughly the same length as the original."
)


class ParaphraseTask(BenchmarkTask):
    def __init__(self, system_prompt: str | None = None) -> None:
        self._system_prompt = system_prompt or _SYSTEM_PROMPT

    def name(self) -> str:
        return "paraphrase"

    def run(self, adapter: ModelAdapter, texts: list[str]) -> TaskResult:
        non_empty = [t for t in texts if t.strip()]

        t0 = time.perf_counter()
        paraphrased = adapter.generate_batch(self._system_prompt, non_empty)
        elapsed = time.perf_counter() - t0

        return TaskResult(
            task_name=self.name(),
            model_name=adapter.info().name,
            originals=non_empty,
            transformed=[p.strip() for p in paraphrased],
            elapsed_seconds=elapsed,
            metadata={"n_comments": len(non_empty)},
        )
