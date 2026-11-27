from __future__ import annotations

import time

from benchmark.adapters.base import ModelAdapter

from .base import BenchmarkTask, TaskResult

_SYSTEM_PROMPT = (
    "You are an expert in qualitative data analysis for academic feedback.\n\n"
    "Given a list of anonymized student comments (one per line), do the "
    "following:\n"
    "1. Group them into 3-7 coherent themes.\n"
    "2. For each theme, write a summary paragraph that captures the key "
    "points WITHOUT quoting any individual comment verbatim.\n"
    "3. Include the overall sentiment for each theme (positive / negative / "
    "mixed / neutral).\n"
    "4. Include how many comments belong to each theme.\n\n"
    "Respond with ONLY a JSON array of objects:\n"
    '[{{"theme": "...", "summary": "...", "comment_count": N, '
    '"sentiment": "..."}}, ...]'
)


class SummarizationTask(BenchmarkTask):
    def __init__(self, system_prompt: str | None = None) -> None:
        self._system_prompt = system_prompt or _SYSTEM_PROMPT

    def name(self) -> str:
        return "summarization"

    def run(self, adapter: ModelAdapter, texts: list[str]) -> TaskResult:
        non_empty = [t for t in texts if t.strip()]
        combined = "\n".join(non_empty)

        t0 = time.perf_counter()
        response = adapter.generate(self._system_prompt, combined)
        elapsed = time.perf_counter() - t0

        return TaskResult(
            task_name=self.name(),
            model_name=adapter.info().name,
            originals=non_empty,
            transformed=[response.strip()],
            elapsed_seconds=elapsed,
            metadata={"n_comments": len(non_empty)},
        )
