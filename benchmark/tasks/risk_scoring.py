from __future__ import annotations

import time

from benchmark.adapters.base import ModelAdapter

from .base import BenchmarkTask, TaskResult

_SYSTEM_PROMPT = (
    "You are an expert in data privacy and re-identification risk assessment "
    "for academic student feedback.\n\n"
    "Given a redacted comment, assess the re-identification risk on a scale "
    "of 0.0 (no risk) to 1.0 (easily identifiable). Consider:\n"
    "- Unique personal details or experiences mentioned\n"
    "- Temporal references that narrow down identity\n"
    "- Mentions of specific small groups\n"
    "- Combination of quasi-identifiers\n\n"
    "Respond with ONLY a JSON object: "
    '{{"score": <float>, "flags": [<list of risk factors>]}}'
)


class RiskScoringTask(BenchmarkTask):
    def __init__(self, system_prompt: str | None = None) -> None:
        self._system_prompt = system_prompt or _SYSTEM_PROMPT

    def name(self) -> str:
        return "risk_scoring"

    def run(self, adapter: ModelAdapter, texts: list[str]) -> TaskResult:
        non_empty = [t for t in texts if t.strip()]

        t0 = time.perf_counter()
        responses = adapter.generate_batch(self._system_prompt, non_empty)
        elapsed = time.perf_counter() - t0

        return TaskResult(
            task_name=self.name(),
            model_name=adapter.info().name,
            originals=non_empty,
            transformed=responses,
            elapsed_seconds=elapsed,
            metadata={"n_comments": len(non_empty)},
        )
