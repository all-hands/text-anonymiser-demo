from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field, StrictInt, ValidationError, model_validator
from pydantic_core import ErrorDetails

from anonymizer.replacer import DEFAULT_PLACEHOLDERS

_NON_SPAN_LABELS: frozenset[str] = frozenset({"DEMOGRAPHIC", "PRONOUN"})
VALID_LABELS: frozenset[str] = frozenset(DEFAULT_PLACEHOLDERS) - _NON_SPAN_LABELS

SUPPORTED_LANGS: frozenset[str] = frozenset({"de", "en", "nl"})


class GoldValidationError(ValueError): ...


@dataclass(frozen=True, order=True)
class GoldSpan:
    start: int
    end: int
    label: str

    def to_dict(self) -> dict:
        return {"start": self.start, "end": self.end, "label": self.label}


@dataclass(frozen=True)
class GoldDocument:
    id: str
    text: str
    lang: str
    spans: tuple[GoldSpan, ...]

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "text": self.text,
            "lang": self.lang,
            "spans": [s.to_dict() for s in self.spans],
        }


def _fail(line_no: int, msg: str) -> GoldValidationError:
    return GoldValidationError(f"line {line_no}: {msg}")


class _SpanModel(BaseModel):
    """One entry of ``spans``: integer offsets and a string label.

    ``StrictInt`` rejects bools, floats and numeric strings, which the
    loader has always refused.  The label is checked against
    :data:`VALID_LABELS` by the enclosing document model.
    """

    start: StrictInt
    end: StrictInt
    label: str


class _DocumentModel(BaseModel):
    """Schema for one corpus line.

    Field-level checks (presence and type) run first.  Only when they pass do
    :meth:`check_semantics` run the language, bounds, label and overlap checks
    that depend on other fields or on the registered label set.
    """

    id: str = Field(min_length=1)
    text: str
    lang: str
    spans: list[_SpanModel]

    @model_validator(mode="after")
    def check_semantics(self) -> _DocumentModel:
        if self.lang not in SUPPORTED_LANGS:
            raise ValueError(
                f"'lang' must be one of {sorted(SUPPORTED_LANGS)}, got {self.lang!r}"
            )
        n = len(self.text)
        for i, span in enumerate(self.spans):
            if not (0 <= span.start < span.end <= n):
                raise ValueError(
                    f"span {i} out of bounds: (start={span.start}, end={span.end}) "
                    f"not within 0..{n} with start < end"
                )
            if span.label not in VALID_LABELS:
                raise ValueError(
                    f"span {i} has unknown label {span.label!r} "
                    f"(valid: {sorted(VALID_LABELS)})"
                )
        ordered = sorted(GoldSpan(s.start, s.end, s.label) for s in self.spans)
        for a, b in itertools.pairwise(ordered):
            if b.start < a.end:
                raise ValueError(
                    f"overlapping spans: ({a.start},{a.end}) and ({b.start},{b.end})"
                )
        return self


def _describe_error(err: ErrorDetails) -> str:
    loc = err["loc"]
    msg = err["msg"].removeprefix("Value error, ")
    if not loc:
        return msg
    if loc[0] == "spans" and len(loc) >= 2:
        span = f"span {loc[1]}"
        if len(loc) == 2:
            return f"{span}: {msg}"
        if err["type"] == "missing":
            return f"{span} missing key {loc[2]!r}"
        return f"{span} {loc[2]!r}: {msg}"
    if err["type"] == "missing":
        return f"missing required key {loc[0]!r}"
    return f"{loc[0]!r}: {msg}"


def _validate_document(obj: object, line_no: int) -> GoldDocument:
    if not isinstance(obj, dict):
        raise _fail(line_no, f"expected a JSON object, got {type(obj).__name__}")
    try:
        doc = _DocumentModel.model_validate(obj)
    except ValidationError as exc:
        raise _fail(line_no, _describe_error(exc.errors()[0])) from exc
    spans = sorted(GoldSpan(s.start, s.end, s.label) for s in doc.spans)
    return GoldDocument(id=doc.id, text=doc.text, lang=doc.lang, spans=tuple(spans))


def load_gold(path: str | Path) -> list[GoldDocument]:
    p = Path(path)
    if not p.is_file():
        raise GoldValidationError(f"gold file not found: {p}")

    docs: list[GoldDocument] = []
    seen: set[str] = set()
    for line_no, raw_line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise _fail(line_no, f"invalid JSON: {exc}") from exc
        doc = _validate_document(obj, line_no)
        if doc.id in seen:
            raise _fail(line_no, f"duplicate document id {doc.id!r}")
        seen.add(doc.id)
        docs.append(doc)

    if not docs:
        raise GoldValidationError(f"gold file is empty: {p}")
    return docs
