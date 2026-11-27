from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

from .detectors import PIISpan
from .pseudonym_map import (
    MAP_FORMAT,
    MAP_VERSION,
    decrypt_map_bytes,  # noqa: F401 - re-exported for existing importers
    encrypt_map_bytes,  # noqa: F401 - re-exported for existing importers
    load_pseudonym_map,  # noqa: F401 - re-exported for existing importers
    save_pseudonym_map,  # noqa: F401 - re-exported for existing importers
)

DEFAULT_PLACEHOLDERS: dict[str, str] = {
    "NAME":        "[NAME]",
    "EMAIL":       "[EMAIL]",
    "ID":          "[ID]",
    "ORG":         "[ORG]",
    "LOCATION":    "[LOCATION]",
    "DATE":        "[DATE]",
    "PHONE":       "[PHONE]",
    "URL":         "[URL]",
    "HANDLE":      "[HANDLE]",
    "PROGRAM":     "[PROGRAM]",
    "COURSE_CODE": "[COURSE_CODE]",
    "DEMOGRAPHIC": "[DEMOGRAPHIC]",
    "PRONOUN":     "[PRONOUN]",
}

_DEFAULT_PLACEHOLDERS = DEFAULT_PLACEHOLDERS


TokenFor = Callable[[PIISpan, str], str | None]


def _merge_spans(spans: list[PIISpan]) -> list[PIISpan]:
    sorted_spans = sorted(
        spans, key=lambda s: (s.start, -s.end, s.label == "NAME", s.label)
    )
    merged: list[PIISpan] = []

    for span in sorted_spans:
        if not merged:
            merged.append(span)
            continue

        prev = merged[-1]
        if span.start < prev.end or (span.start == prev.end and span.label == prev.label):
            merged[-1] = PIISpan(prev.start, max(prev.end, span.end), prev.label)
        else:
            merged.append(span)

    return merged


def _render(
    text: str,
    spans: list[PIISpan],
    token_for: TokenFor | None,
    placeholders: dict[str, str],
    default: str,
) -> str:
    parts: list[str] = []
    cursor = 0

    for span in spans:
        parts.append(text[cursor : span.start])
        replacement = None
        if token_for is not None:
            replacement = token_for(span, text[span.start : span.end])
        if replacement is None:
            replacement = placeholders.get(span.label, default)
        parts.append(replacement)
        cursor = span.end

    parts.append(text[cursor:])
    return "".join(parts)


class PIIReplacer:
    def __init__(
        self,
        placeholders: dict[str, str] | None = None,
        default_placeholder: str = "[REDACTED]",
    ) -> None:
        self._placeholders = placeholders or DEFAULT_PLACEHOLDERS
        self._default = default_placeholder

    def replace(
        self,
        text: str,
        spans: list[PIISpan],
        *,
        keep: Callable[[PIISpan], bool] | None = None,
        token_for: TokenFor | None = None,
    ) -> tuple[str, list[PIISpan]]:
        merged = _merge_spans(spans)
        if keep is not None:
            merged = [span for span in merged if keep(span)]
        if not merged:
            return text, []
        redacted = _render(text, merged, token_for, self._placeholders, self._default)
        return redacted, merged


TUSSENVOEGSELS: frozenset[str] = frozenset({
    "'t", "de", "den", "der", "des", "het", "t", "ten", "ter",
    "vd", "ver", "van", "vanden", "vander",
})

UNNUMBERED_LABELS: frozenset[str] = frozenset({"PRONOUN"})


def format_token(label: str, number: int, *, padded: bool) -> str:
    return f"{label}_{number:02d}" if padded else f"{label}_{number}"


def _clean_name_token(token: str) -> str:
    return token.strip(".,;:!?\"'`´()[]{}").casefold()


def _split_name(text: str) -> tuple[list[str], bool]:
    tokens = [_clean_name_token(t) for t in text.split()]
    core = [t for t in tokens if t and t not in TUSSENVOEGSELS]
    has_tv = any(t in TUSSENVOEGSELS for t in tokens if t)
    return core, has_tv


def _lookup_key(label: str, normalized: str) -> str:
    return f"{label}:{normalized}"


@dataclass
class _PseudonymRecord:
    token: str
    label: str
    display: str
    aliases: list[str] = field(default_factory=list)
    surname: str | None = None
    full_name: bool = False


class PseudonymAssigner:
    def __init__(
        self,
        placeholders: dict[str, str] | None = None,
        default_placeholder: str = "[REDACTED]",
    ) -> None:
        self._placeholders = placeholders or DEFAULT_PLACEHOLDERS
        self._default = default_placeholder
        self.reset()

    def reset(self) -> None:
        self._records: list[_PseudonymRecord] = []
        self._by_key: dict[str, _PseudonymRecord] = {}
        self._by_surname: dict[str, list[_PseudonymRecord]] = {}
        self._counters: Counter = Counter()

    def substitute(
        self, text: str, spans: list[PIISpan]
    ) -> tuple[str, dict[str, str]]:
        assignments: dict[str, str] = {}

        def token_for(span: PIISpan, original: str) -> str | None:
            assigned = self.assign(span.label, original)
            if assigned is None:
                return None
            token, display = assigned
            assignments[token] = display
            return f"[{token}]"

        redacted = _render(text, spans, token_for, self._placeholders, self._default)
        return redacted, assignments

    def assign(self, label: str, original: str) -> tuple[str, str] | None:
        if label in UNNUMBERED_LABELS:
            return None
        if label == "NAME":
            record = self._resolve_name(original)
        else:
            normalized = " ".join(
                t for t in (_clean_name_token(x) for x in original.split()) if t
            )
            if not normalized:
                return None
            key = _lookup_key(label, normalized)
            record = self._by_key.get(key)
            if record is None:
                record = self._new_record(label, original)
                self._by_key[key] = record
        if original != record.display and original not in record.aliases:
            record.aliases.append(original)
        return record.token, record.display

    @property
    def flat_map(self) -> dict[str, str]:
        return {r.token: r.display for r in self._records}

    def to_document(self) -> dict:
        return {
            "format": MAP_FORMAT,
            "version": MAP_VERSION,
            "records": [
                {
                    "token": r.token,
                    "label": r.label,
                    "canonical": r.display,
                    "aliases": list(r.aliases),
                }
                for r in self._records
            ],
        }

    def _new_record(
        self,
        label: str,
        original: str,
        *,
        surname: str | None = None,
        full_name: bool = False,
    ) -> _PseudonymRecord:
        self._counters[label] += 1
        record = _PseudonymRecord(
            token=format_token(label, self._counters[label], padded=False),
            label=label,
            display=original,
            surname=surname,
            full_name=full_name,
        )
        self._records.append(record)
        return record

    def _resolve_name(self, original: str) -> _PseudonymRecord:
        core, has_tv = _split_name(original)
        if not core:
            key = _lookup_key("NAME", original.casefold())
            record = self._by_key.get(key)
            if record is None:
                record = self._new_record("NAME", original)
                self._by_key[key] = record
            return record

        if len(core) >= 2:
            return self._resolve_full_name(original, core)

        return self._resolve_single_name(original, core[0], has_tv)

    def _resolve_full_name(
        self, original: str, core: list[str]
    ) -> _PseudonymRecord:
        key = _lookup_key("NAME", " ".join(core))
        record = self._by_key.get(key)
        if record is not None:
            return record

        surname = core[-1]
        adoptable = [
            r for r in self._by_surname.get(surname, []) if not r.full_name
        ]
        if len(adoptable) == 1:
            record = adoptable[0]
            if record.display != original and record.display not in record.aliases:
                record.aliases.append(record.display)
            record.display = original
            record.full_name = True
            self._by_key[key] = record
            return record

        record = self._new_record("NAME", original, surname=surname, full_name=True)
        self._by_key[key] = record
        self._by_surname.setdefault(surname, []).append(record)
        return record

    def _resolve_single_name(
        self, original: str, token: str, has_tv: bool
    ) -> _PseudonymRecord:
        candidates = self._by_surname.get(token, [])
        full_names = [r for r in candidates if r.full_name]
        if len(full_names) > 1:
            key = _lookup_key("NAME", f"ambiguous surname:{token}")
            record = self._by_key.get(key)
            if record is None:
                record = self._new_record("NAME", original)
                self._by_key[key] = record
            return record
        if len(full_names) == 1:
            return full_names[0]

        key = _lookup_key("NAME", token)
        record = self._by_key.get(key)
        if record is not None:
            return record

        record = self._new_record("NAME", original)
        self._by_key[key] = record
        self._by_surname.setdefault(token, []).append(record)
        return record


class RedactionKey:
    def __init__(self) -> None:
        self.forward: dict[str, str] = {}
        self._reverse: dict[str, dict[str, str]] = {}
        self._counters: Counter = Counter()

    def identifier(self, label: str, original: str) -> str:
        table = self._reverse.setdefault(label, {})
        lowered = original.lower()
        if lowered not in table:
            self._counters[label] += 1
            identifier = format_token(label, self._counters[label], padded=True)
            table[lowered] = identifier
            self.forward[identifier] = original
        return table[lowered]

    def token_for(self, span: PIISpan, original: str) -> str:
        return f"[{self.identifier(span.label, original)}]"
