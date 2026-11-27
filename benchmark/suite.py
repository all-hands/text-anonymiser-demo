from __future__ import annotations

from datetime import UTC, datetime

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from benchmark.adapters.base import ModelAdapter
from benchmark.config import default_metric_suite
from benchmark.metrics.base import MetricResult, MetricSuite
from benchmark.results import BenchmarkRun, ModelTaskResult
from benchmark.tasks.base import BenchmarkTask, TaskResult

console = Console()


class BenchmarkSuite:
    def __init__(
        self,
        models: list[ModelAdapter],
        tasks: list[BenchmarkTask],
        metrics: MetricSuite | None = None,
        corpus: list[str] | None = None,
        corpus_path: str = "<in-memory>",
        responsible_party: str = "",
    ) -> None:
        self._models = models
        self._tasks = tasks
        self._metrics = metrics or default_metric_suite()
        self._corpus = corpus or []
        self._corpus_path = corpus_path
        self._responsible_party = responsible_party

    def _evaluate(
        self, task_result: TaskResult
    ) -> tuple[list[MetricResult], dict[str, str]]:
        results: list[MetricResult] = []
        skipped: dict[str, str] = {}
        for metric in self._metrics.metrics:
            reason = metric.pairing_mismatch(
                task_result.originals, task_result.transformed
            )
            if reason is not None:
                skipped[metric.name()] = reason
                continue
            results.append(
                metric.compute(task_result.originals, task_result.transformed)
            )
        return results, skipped

    def run(self, warmup: bool = True) -> BenchmarkRun:
        from anonymizer.provenance import ProcessingStep, build_provenance

        started_at = datetime.now(UTC).isoformat()
        run = BenchmarkRun.create(self._corpus_path, len(self._corpus))

        total_steps = len(self._models) * len(self._tasks)

        with Progress(
            SpinnerColumn(),
            TextColumn("[bold blue]{task.description}"),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            overall = progress.add_task("Benchmarking…", total=total_steps)

            for adapter in self._models:
                model_info = adapter.info()

                if warmup:
                    progress.update(
                        overall,
                        description=f"Warming up {model_info.name}…",
                    )
                    try:
                        adapter.warmup()
                    except Exception as exc:  # noqa: BLE001
                        console.print(
                            f"[yellow]Warmup failed for {model_info.name}: {exc}[/]"
                        )

                for task in self._tasks:
                    progress.update(
                        overall,
                        description=(
                            f"[{model_info.name}] running {task.name()}…"
                        ),
                    )

                    try:
                        task_result = task.run(adapter, self._corpus)
                    except Exception as exc:  # noqa: BLE001
                        console.print(
                            f"[red]FAILED: {model_info.name} × {task.name()}: "
                            f"{exc}[/]"
                        )
                        progress.advance(overall)
                        continue

                    progress.update(
                        overall,
                        description=(
                            f"[{model_info.name}] evaluating {task.name()} "
                            f"metrics…"
                        ),
                    )

                    metric_results, skipped = self._evaluate(task_result)
                    metadata = dict(task_result.metadata)
                    if skipped:
                        metadata["skipped_metrics"] = skipped
                        for metric_name, reason in skipped.items():
                            console.print(
                                f"[yellow]Skipped {metric_name} for "
                                f"{model_info.name} × {task.name()}: {reason}[/]"
                            )

                    run.add(ModelTaskResult(
                        model_name=model_info.name,
                        task_name=task.name(),
                        metrics=metric_results,
                        elapsed_seconds=task_result.elapsed_seconds,
                        metadata=metadata,
                    ))

                    progress.advance(overall)

        ended_at = datetime.now(UTC).isoformat()

        completed_tasks = list(dict.fromkeys(r.task_name for r in run.results))
        model_infos = [
            {"name": a.info().name, "backend": a.info().backend}
            for a in self._models
        ]
        metric_names = [
            m.name() for m in self._metrics.metrics
        ]
        prov_step = ProcessingStep(
            step="benchmark",
            config={
                "tasks": completed_tasks,
                "models": model_infos,
                "metrics": metric_names,
                "corpus_lines": len(self._corpus),
            },
        )
        prov = build_provenance(
            input_file=self._corpus_path if self._corpus_path != "<in-memory>" else None,
            output_file=f"benchmark_run_{run.run_id}.json",
            started_at=started_at,
            ended_at=ended_at,
            steps=[prov_step],
            responsible_party=self._responsible_party,
            input_record_count=len(self._corpus),
        )
        run.provenance_record = prov
        run.provenance = prov.to_document()

        return run
