from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable

from tqdm import tqdm

from .detectors import BaseDetector, PIISpan
from .replacer import PIIReplacer, PseudonymAssigner, RedactionKey
from .run_types import AnonymizationStats


def token_source(
    pseudonyms: PseudonymAssigner | None,
    key: RedactionKey | None,
) -> Callable[..., str | None] | None:
    if pseudonyms is not None:
        def consistent(span: PIISpan, original: str) -> str | None:
            assigned = pseudonyms.assign(span.label, original)
            if assigned is None:
                return None
            token, display = assigned
            if key is not None:
                key.forward[token] = display
            return f"[{token}]"

        return consistent
    if key is not None:
        return key.token_for
    return None


def redact_text(
    text: str,
    detectors: list[BaseDetector],
    replacer: PIIReplacer,
    pseudonyms: PseudonymAssigner | None,
    *,
    whitelist: frozenset[str] = frozenset(),
    key: RedactionKey | None = None,
) -> tuple[str, list[PIISpan]]:
    if not text.strip():
        return text, []

    all_spans: list[PIISpan] = []
    for detector in detectors:
        all_spans.extend(detector.detect(text))

    if not all_spans:
        return text, []

    keep = None
    if whitelist:
        def keep(span: PIISpan) -> bool:
            return text[span.start:span.end].lower() not in whitelist

    return replacer.replace(
        text, all_spans, keep=keep, token_for=token_source(pseudonyms, key)
    )


def redact_lines(
    lines: list[str],
    detectors: list[BaseDetector],
    replacer: PIIReplacer,
    pseudonyms: PseudonymAssigner | None,
    *,
    show_progress: bool = False,
    top_terms_limit: int = 10,
    progress_callback: Callable[[int, int], None] | None = None,
    whitelist: frozenset[str] = frozenset(),
    build_key: bool = False,
) -> tuple[list[str], list[list[PIISpan]], AnonymizationStats]:
    stats = AnonymizationStats(total_lines=len(lines))
    anonymized: list[str] = []
    per_line_spans: list[list[PIISpan]] = []
    term_counter: Counter = Counter()
    total = len(lines)

    key = RedactionKey() if build_key else None

    iterable = (
        tqdm(lines, desc="Redacting", unit="line") if show_progress else lines
    )

    t0 = time.perf_counter()
    for idx, line in enumerate(iterable, 1):
        if not line.strip():
            stats.blank_lines += 1
            anonymized.append(line)
            per_line_spans.append([])
            continue

        redacted, spans = redact_text(
            line, detectors, replacer, pseudonyms, whitelist=whitelist, key=key,
        )
        anonymized.append(redacted)
        per_line_spans.append(spans)

        if spans:
            stats.modified_lines += 1
            for span in spans:
                stats.redactions_by_label[span.label] += 1
                term_counter[line[span.start : span.end].lower()] += 1

        if progress_callback:
            progress_callback(idx, total)

    stats.elapsed_seconds = time.perf_counter() - t0
    stats.top_terms = term_counter.most_common(top_terms_limit)
    if key is not None:
        stats.redaction_key = key.forward
    if pseudonyms is not None:
        stats.pseudonym_map = pseudonyms.flat_map
    return anonymized, per_line_spans, stats
