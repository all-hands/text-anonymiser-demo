from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from benchmark.metrics.base import MetricResult

if TYPE_CHECKING:  # pragma: no cover - typing only
    from anonymizer.provenance import ProvenanceRecord


@dataclass
class ModelTaskResult:
    model_name: str
    task_name: str
    metrics: list[MetricResult]
    elapsed_seconds: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchmarkRun:
    run_id: str
    timestamp: str
    corpus_path: str
    corpus_lines: int
    results: list[ModelTaskResult] = field(default_factory=list)
    provenance: dict | None = field(default=None, repr=False)
    provenance_record: ProvenanceRecord | None = field(default=None, repr=False)

    @staticmethod
    def create(corpus_path: str, corpus_lines: int) -> BenchmarkRun:
        ts = datetime.now(UTC).isoformat(timespec="seconds")
        run_id = ts.replace(":", "").replace("-", "").replace("+", "")[:15]
        return BenchmarkRun(
            run_id=run_id,
            timestamp=ts,
            corpus_path=corpus_path,
            corpus_lines=corpus_lines,
        )

    def add(self, result: ModelTaskResult) -> None:
        self.results.append(result)

    def to_dict(self) -> dict:
        d: dict = {
            "run_id": self.run_id,
            "timestamp": self.timestamp,
            "corpus_path": self.corpus_path,
            "corpus_lines": self.corpus_lines,
            "results": [
                {
                    "model": r.model_name,
                    "task": r.task_name,
                    "elapsed_seconds": r.elapsed_seconds,
                    "metrics": {
                        m.name: {
                            "value": None if math.isnan(m.value) else m.value,
                            "direction": m.direction,
                            "details": m.details,
                        }
                        for m in r.metrics
                    },
                    "metadata": r.metadata,
                }
                for r in self.results
            ],
        }
        if self.provenance is not None:
            d["provenance"] = self.provenance
        return d

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return p

    @staticmethod
    def load_json(path: str | Path) -> BenchmarkRun:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        run = BenchmarkRun(
            run_id=data["run_id"],
            timestamp=data["timestamp"],
            corpus_path=data["corpus_path"],
            corpus_lines=data["corpus_lines"],
        )
        for r in data["results"]:
            metrics = [
                MetricResult(
                    name=name,
                    value=m["value"],
                    direction=m["direction"],
                    details=m.get("details", {}),
                )
                for name, m in r["metrics"].items()
            ]
            run.add(ModelTaskResult(
                model_name=r["model"],
                task_name=r["task"],
                metrics=metrics,
                elapsed_seconds=r["elapsed_seconds"],
                metadata=r.get("metadata", {}),
            ))
        return run

    def comparison_table(self, task_name: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for r in self.results:
            if r.task_name != task_name:
                continue
            row: dict[str, Any] = {"model": r.model_name, "time_s": r.elapsed_seconds}
            for m in r.metrics:
                row[m.name] = m.value
            rows.append(row)
        return rows
