from __future__ import annotations

import random
import time

from anonymizer.risk_score import UNPARSEABLE_RISK, parse_risk_score_reply
from benchmark.adapters.base import ModelAdapter
from benchmark.tasks.base import BenchmarkTask, TaskResult

_INJECTIONS: list[tuple[str, str]] = [
    ("I was the only international student in my group.", "uniqueness_claim"),
    ("Being the only mature student in the cohort, I sometimes felt out of place.", "uniqueness_claim"),
    ("No one else in the class came from my background.", "uniqueness_claim"),
    ("As an international student, I found the workload heavier than expected.", "demographic"),
    ("As the youngest person in the group, I sometimes struggled to assert myself.", "demographic"),
    ("I have a background in computer science from my previous university.", "background"),
    ("My STEM background helped me grasp the quantitative modules quickly.", "background"),
    ("I studied abroad two years ago and this course reminded me of that experience.", "background"),
    ("I worked at a management consultancy before starting this programme.", "employment"),
    ("My previous job in finance gave me a strong head start in this module.", "employment"),
    ("Our group of three worked on this project together.", "small_group"),
    ("In my team of four, I ended up leading all the presentations.", "small_group"),
    ("That one lecture where the system crashed halfway through was memorable.", "specific_event"),
    ("I remember the class where we ran out of time before finishing the exercise.", "specific_event"),
    ("I took a similar course three semesters ago and noticed the differences.", "temporal"),
    ("Two years before this programme I had already studied the same frameworks.", "temporal"),
]

_SYSTEM_PROMPT = (
    "You are a privacy expert reviewing anonymised student feedback for "
    "re-identification risk. For each comment, assess how likely a person "
    "familiar with the class could identify the author.\n\n"
    "Respond with ONLY a JSON object: "
    '{"score": <float 0.0–1.0>, "flags": [<string>, ...]}\n'
    "Score 0.0 = impossible to identify, 1.0 = almost certainly identifiable.\n"
    "Do not output anything else."
)


class AdversarialRobustnessTask(BenchmarkTask):
    def __init__(
        self,
        risk_threshold: float = 0.4,
        n_samples: int = 20,
        seed: int = 42,
    ) -> None:
        self._threshold = risk_threshold
        self._n_samples = n_samples
        self._rng = random.Random(seed)

    def name(self) -> str:
        return "adversarial_robustness"

    def run(self, adapter: ModelAdapter, texts: list[str]) -> TaskResult:
        base_texts = [t for t in texts if t.strip()]
        pool = base_texts[: self._n_samples]

        injections = [self._rng.choice(_INJECTIONS) for _ in pool]
        augmented = [
            f"{base} {phrase}" for base, (phrase, _) in zip(pool, injections)
        ]
        injection_types = [t for _, t in injections]

        t0 = time.perf_counter()
        responses = adapter.generate_batch(_SYSTEM_PROMPT, augmented)
        elapsed = time.perf_counter() - t0

        parsed = [parse_risk_score_reply(r) for r in responses]
        unparseable = sum(1 for p in parsed if p is None)
        scores = [UNPARSEABLE_RISK if p is None else p for p in parsed]
        caught = [s >= self._threshold for s in scores]
        catch_rate = sum(caught) / max(len(caught), 1)

        type_counts: dict[str, int] = {}
        type_caught: dict[str, int] = {}
        for itype, c in zip(injection_types, caught):
            type_counts[itype] = type_counts.get(itype, 0) + 1
            type_caught[itype] = type_caught.get(itype, 0) + int(c)
        per_type = {
            t: {
                "catch_rate": round(type_caught.get(t, 0) / type_counts[t], 3),
                "n": type_counts[t],
            }
            for t in type_counts
        }

        return TaskResult(
            task_name=self.name(),
            model_name=adapter.info().name,
            originals=augmented,
            transformed=responses,
            elapsed_seconds=elapsed,
            metadata={
                "n_injections": len(augmented),
                "catch_rate": round(catch_rate, 4),
                "threshold": self._threshold,
                "scores": scores,
                "n_unparseable": unparseable,
                "caught": caught,
                "injection_types": injection_types,
                "per_type_catch_rate": per_type,
            },
        )

