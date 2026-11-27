from __future__ import annotations

from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from benchmark.results import BenchmarkRun

console = Console()

_DIRECTION_ARROW = {"higher_is_better": "↑", "lower_is_better": "↓"}
_DIRECTION_BEST = {"higher_is_better": max, "lower_is_better": min}


def _metric_direction(run: BenchmarkRun, metric_name: str) -> str:
    for r in run.results:
        for m in r.metrics:
            if m.name == metric_name:
                return m.direction
    return "higher_is_better"


def print_comparison_table(run: BenchmarkRun, task_name: str) -> None:
    rows = run.comparison_table(task_name)
    if not rows:
        console.print(f"[yellow]No results for task '{task_name}'.[/]")
        return

    metric_names = [k for k in rows[0] if k not in ("model", "time_s")]

    table = Table(title=f"Model Comparison — {task_name}", show_lines=True)
    table.add_column("Model", style="bold cyan", no_wrap=True)
    table.add_column("Time (s)", justify="right")

    for mn in metric_names:
        direction = _metric_direction(run, mn)
        arrow = _DIRECTION_ARROW.get(direction, "")
        table.add_column(f"{mn} {arrow}", justify="right")

    best: dict[str, float] = {}
    for mn in metric_names:
        direction = _metric_direction(run, mn)
        fn = _DIRECTION_BEST.get(direction, max)
        values = [r[mn] for r in rows if mn in r and isinstance(r[mn], (int, float))]
        if values:
            best[mn] = fn(values)

    for row in rows:
        cells = [row["model"], f"{row['time_s']:.2f}"]
        for mn in metric_names:
            val = row.get(mn, "—")
            if isinstance(val, float):
                text = f"{val:.4f}"
                if mn in best and val == best[mn]:
                    text = f"[bold green]{text}[/]"
                cells.append(text)
            else:
                cells.append(str(val))
        table.add_row(*cells)

    console.print(table)


def print_full_report(run: BenchmarkRun) -> None:
    console.print()
    console.print(Panel(
        f"[bold]Run:[/] {run.run_id}  |  "
        f"[bold]Timestamp:[/] {run.timestamp}  |  "
        f"[bold]Corpus:[/] {run.corpus_path} ({run.corpus_lines} lines)  |  "
        f"[bold]Models:[/] {len({r.model_name for r in run.results})}  |  "
        f"[bold]Tasks:[/] {len({r.task_name for r in run.results})}",
        title="[bold]Benchmark Report[/]",
        expand=False,
    ))

    task_names = list(dict.fromkeys(r.task_name for r in run.results))
    for task_name in task_names:
        console.print()
        print_comparison_table(run, task_name)

    console.print()


def plot_pareto_frontier(
    run: BenchmarkRun,
    task_name: str,
    privacy_metric: str = "embedding_distance",
    utility_metric: str = "semantic_similarity",
    output_path: str | Path | None = None,
) -> Path | None:
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        console.print("[yellow]matplotlib not installed — skipping Pareto plot.[/]")
        return None

    rows = run.comparison_table(task_name)
    if not rows:
        console.print(f"[yellow]No data for task '{task_name}'.[/]")
        return None

    valid = [
        r for r in rows
        if privacy_metric in r and utility_metric in r
    ]
    if not valid:
        console.print(
            f"[yellow]Metrics '{privacy_metric}' / '{utility_metric}' not found.[/]"
        )
        return None

    names = [r["model"] for r in valid]
    xs = np.array([r[privacy_metric] for r in valid])
    ys = np.array([r[utility_metric] for r in valid])

    sorted_idx = np.argsort(-xs)
    pareto_x, pareto_y = [], []
    max_y = -np.inf
    for i in sorted_idx:
        if ys[i] > max_y:
            pareto_x.append(xs[i])
            pareto_y.append(ys[i])
            max_y = ys[i]

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.scatter(xs, ys, s=120, zorder=5, edgecolors="black", linewidths=0.8)

    for name, x, y in zip(names, xs, ys):
        ax.annotate(
            name, (x, y),
            textcoords="offset points", xytext=(8, 8),
            fontsize=9, fontweight="bold",
        )

    if len(pareto_x) > 1:
        ax.plot(pareto_x, pareto_y, "r--", linewidth=1.5, label="Pareto frontier")
        ax.legend()

    ax.set_xlabel(f"Privacy ({privacy_metric}) →", fontsize=12)
    ax.set_ylabel(f"Utility ({utility_metric}) →", fontsize=12)
    ax.set_title(f"Privacy vs. Utility — {task_name}", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)

    if output_path is None:
        output_path = Path(f"benchmark_pareto_{task_name}.png")
    else:
        output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    console.print(f"[green]Pareto plot saved to {output_path}[/]")
    return output_path
