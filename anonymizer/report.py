from __future__ import annotations

from pathlib import Path

from rich.columns import Columns
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .pipeline import AnonymizationStats, ProtectionLevel
from .quasi_identifiers import RISK_HIGH, RISK_MEDIUM
from .replacer import DEFAULT_PLACEHOLDERS

console = Console()

_LABEL_STYLES: dict[str, str] = {
    "NAME":        "cyan",
    "EMAIL":       "yellow",
    "ID":          "magenta",
    "ORG":         "green",
    "LOCATION":    "blue",
    "DATE":        "bright_red",
    "PHONE":       "bright_yellow",
    "URL":         "bright_blue",
    "HANDLE":      "bright_magenta",
    "PROGRAM":     "orange3",
    "COURSE_CODE": "steel_blue1",
    "DEMOGRAPHIC": "dark_orange",
    "PRONOUN":     "medium_purple",
}
_LABEL_COLORS: dict[str, str] = {label: _LABEL_STYLES[label] for label in DEFAULT_PLACEHOLDERS}
_BAR_CHAR = "█"
_BAR_MAX_WIDTH = 20

_LEVEL_DESCRIPTIONS: dict[str, str] = {
    "redact":     "Redaction — token-level PII replacement (risk reduction, not anonymisation)",
    "flag":       "Redaction + Flag — per-comment re-identification risk scoring",
    "paraphrase": "Paraphrased redaction — LLM rewrites in neutral voice (near-anonymisation)",
    "aggregate":  "Aggregated anonymisation — LLM produces themed summaries only (strongest)",
}


def _summary_table(stats: AnonymizationStats, output_path: Path, level: ProtectionLevel) -> Table:
    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column(style="bold", justify="right")
    table.add_column()

    pct_modified = (
        100 * stats.modified_lines / stats.total_lines if stats.total_lines else 0
    )

    table.add_row("Level",            _LEVEL_DESCRIPTIONS[level.value])
    table.add_row("Output",           str(output_path))
    table.add_row("Total lines",      str(stats.total_lines))
    table.add_row(
        "Modified",
        f"[bold green]{stats.modified_lines}[/] [dim]({pct_modified:.1f}%)[/]",
    )
    table.add_row("Clean",            str(stats.clean_lines))
    table.add_row("Blank / skipped",  str(stats.blank_lines))
    table.add_row("Total redactions", f"[bold]{stats.total_redactions}[/]")
    table.add_row(
        "Speed",
        f"{stats.lines_per_second:.1f} lines/s  [dim]({stats.elapsed_seconds:.2f}s)[/]",
    )

    if stats.dp_enabled:
        table.add_row(
            "Differential privacy",
            f"[bold green]ON[/]  per-count ε={stats.dp_epsilon}, counts only  "
            f"[dim]({stats.dp_suppressed_themes} theme(s) suppressed; "
            "summaries are not DP)[/]",
        )

    return table


def _label_table(stats: AnonymizationStats) -> Table:
    total = stats.total_redactions or 1
    table = Table(title="Redactions by type", show_lines=False)
    table.add_column("Label", style="bold", min_width=10)
    table.add_column("Count", justify="right")
    table.add_column("Share", justify="right")
    table.add_column("Bar")

    for label, count in sorted(stats.redactions_by_label.items(), key=lambda kv: -kv[1]):
        color = _LABEL_COLORS.get(label, "white")
        share = count / total
        bar = Text(_BAR_CHAR * max(1, round(share * _BAR_MAX_WIDTH)), style=color)
        table.add_row(Text(label, style=color), str(count), f"{share * 100:.1f}%", bar)
    return table


def _top_terms_table(stats: AnonymizationStats) -> Table:
    table = Table(title=f"Top {len(stats.top_terms)} redacted terms")
    table.add_column("Rank", justify="right", style="dim")
    table.add_column("Term", style="italic")
    table.add_column("Occurrences", justify="right")
    for rank, (term, count) in enumerate(stats.top_terms, start=1):
        table.add_row(str(rank), term, str(count))
    return table


def _flagged_table(stats: AnonymizationStats, threshold: float) -> Table:
    table = Table(title=f"Flagged comments (risk >= {threshold})")
    table.add_column("Line", justify="right", style="dim")
    table.add_column("Risk", justify="right")
    table.add_column("Flags")

    for idx, assessment in enumerate(stats.risk_assessments, 1):
        if assessment.score < threshold:
            continue
        if assessment.score >= RISK_HIGH:
            color = "bold red"
        elif assessment.score >= RISK_MEDIUM:
            color = "yellow"
        else:
            color = "green"
        table.add_row(
            str(idx),
            Text(f"{assessment.score:.2f}", style=color),
            ", ".join(assessment.flags) or "LLM-assessed",
        )
    return table


def _theme_table(stats: AnonymizationStats) -> Table:
    has_dp = stats.dp_enabled
    title = "Aggregated theme summaries"
    if has_dp:
        title += " [dim](DP noise on the counts only)[/]"
    table = Table(title=title)
    table.add_column("Theme", style="bold")
    table.add_column("Comments", justify="right")
    if has_dp:
        table.add_column("DP", justify="center")
    table.add_column("Summary", max_width=60)

    for ts in stats.theme_summaries:
        count_str = str(ts.comment_count)
        if ts.noisy:
            count_str = f"~{ts.comment_count}"
        summary_text = ts.summary[:200] + ("…" if len(ts.summary) > 200 else "")

        if has_dp:
            if ts.suppressed:
                dp_marker = Text("suppressed", style="bold red")
            elif ts.noisy:
                dp_marker = Text("noisy", style="yellow")
            else:
                dp_marker = Text("—", style="dim")
            table.add_row(ts.theme, count_str, dp_marker, summary_text)
        else:
            table.add_row(ts.theme, count_str, summary_text)
    return table


def print_report(
    stats: AnonymizationStats,
    output_path: Path,
    level: ProtectionLevel,
    risk_threshold: float,
    show_terms: bool = False,
) -> None:
    console.print()
    console.print(
        Panel(
            _summary_table(stats, output_path, level),
            title="[bold]Processing complete[/]",
            expand=False,
        )
    )

    if stats.redactions_by_label:
        tables = [_label_table(stats)]
        if show_terms and stats.top_terms:
            tables.append(_top_terms_table(stats))
        console.print(Columns(tables, equal=False, expand=False))
    else:
        console.print("[yellow]No PII detected in the file.[/yellow]")

    if level == ProtectionLevel.FLAG and stats.risk_assessments:
        console.print()
        console.print(_flagged_table(stats, risk_threshold))
        console.print(
            f"\n[bold]{stats.flagged_comments}[/] comment(s) above risk threshold "
            f"({risk_threshold})."
        )

    if level == ProtectionLevel.AGGREGATE and stats.theme_summaries:
        console.print()
        console.print(_theme_table(stats))

    if level == ProtectionLevel.PARAPHRASE:
        console.print(
            f"\n[bold]{sum(1 for pr in stats.paraphrase_results if pr.original.strip())}[/] "
            "comment(s) paraphrased."
        )

