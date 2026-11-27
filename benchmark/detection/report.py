from __future__ import annotations

import json
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from benchmark.detection.evaluate import EvaluationReport, ModeMetrics

console = Console()


def mode_table(spec: str, mode: str, mm: ModeMetrics) -> Table:
    table = Table(title=f"{spec} — {mode} match", show_lines=False)
    table.add_column("Label", style="bold cyan", no_wrap=True)
    table.add_column("Support", justify="right")
    table.add_column("TP", justify="right")
    table.add_column("FP", justify="right")
    table.add_column("FN", justify="right")
    table.add_column("Precision", justify="right")
    table.add_column("Recall", justify="right")
    table.add_column("F1", justify="right")

    for label, lm in sorted(mm.per_label.items()):
        table.add_row(
            label,
            str(lm.support),
            str(lm.tp),
            str(lm.fp),
            str(lm.fn),
            f"{lm.precision:.3f}",
            f"{lm.recall:.3f}",
            f"{lm.f1:.3f}",
        )

    ov = mm.overall
    table.add_section()
    table.add_row(
        "[bold]OVERALL[/]",
        f"[bold]{ov.support}[/]",
        f"[bold]{ov.tp}[/]",
        f"[bold]{ov.fp}[/]",
        f"[bold]{ov.fn}[/]",
        f"[bold]{ov.precision:.3f}[/]",
        f"[bold]{ov.recall:.3f}[/]",
        f"[bold green]{ov.f1:.3f}[/]",
    )
    return table


def _summary_table(report: EvaluationReport) -> Table:
    table = Table(title="Detection benchmark — overall summary", show_lines=True)
    table.add_column("Detector", style="bold cyan", no_wrap=True)
    table.add_column("Latency (ms)", justify="right")
    table.add_column("Gold", justify="right")
    table.add_column("Pred", justify="right")
    table.add_column("Exact F1", justify="right")
    table.add_column("Partial F1", justify="right")
    table.add_column("Partial P", justify="right")
    table.add_column("Partial R", justify="right")

    for res in report.results:
        if not res.available:
            table.add_row(
                res.spec,
                "[yellow]skipped[/]",
                "—", "—", "—", "—", "—", "—",
            )
            continue
        exact = res.modes["exact"].overall
        partial = res.modes["partial"].overall
        table.add_row(
            res.spec,
            f"{res.mean_latency_ms:.2f}",
            str(res.num_gold_spans),
            str(res.num_pred_spans),
            f"{exact.f1:.3f}",
            f"[bold green]{partial.f1:.3f}[/]",
            f"{partial.precision:.3f}",
            f"{partial.recall:.3f}",
        )
    return table


def print_report(report: EvaluationReport, detailed: bool = True) -> None:
    console.print()
    console.print(
        Panel(
            f"[bold]Gold:[/] {report.gold_path or '(in-memory)'}  |  "
            f"[bold]Docs:[/] {report.num_docs}  |  "
            f"[bold]IoU threshold:[/] {report.iou_threshold}  |  "
            f"[bold]Detectors:[/] {len(report.results)}",
            title="[bold]Detection Quality Benchmark[/]",
            expand=False,
        )
    )
    console.print()
    console.print(_summary_table(report))

    for res in report.results:
        if not res.available:
            console.print(
                f"\n[yellow]Skipped[/] [bold]{res.spec}[/]: {res.skip_reason}"
            )
            continue
        if not detailed:
            continue
        for mode in ("exact", "partial"):
            console.print()
            console.print(mode_table(res.spec, mode, res.modes[mode]))
    console.print()


def save_json(report: EvaluationReport, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return p
