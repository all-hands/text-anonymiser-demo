from __future__ import annotations

from anonymizer.aggregator import ThemeSummary
from anonymizer.cli_parser import build_parser
from anonymizer.pipeline import AnonymizationStats
from anonymizer.report import _theme_table


def _stats(dp: bool) -> AnonymizationStats:
    stats = AnonymizationStats()
    stats.dp_enabled = dp
    stats.theme_summaries = [
        ThemeSummary(theme="Workload", summary="Too much.", comment_count=4,
                     sentiment="neutral", noisy=dp),
    ]
    return stats


def test_theme_table_has_no_sentiment_column():
    for dp in (False, True):
        table = _theme_table(_stats(dp))
        headers = [str(c.header) for c in table.columns]
        assert "Sentiment" not in headers
        assert headers[:2] == ["Theme", "Comments"]


def test_theme_table_dp_title_says_counts_only():
    table = _theme_table(_stats(True))
    assert "counts only" in str(table.title)


def test_dp_help_says_counts_only():
    help_text = " ".join(build_parser().format_help().split())
    assert "Only the counts are differentially private" in help_text
