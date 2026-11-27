from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class CommentRecord:
    line_number: int
    level: str
    anonymized: str
    pii_labels: list[str]
    pii_count: int

    risk_score: float | None = None
    risk_flags: list[str] = field(default_factory=list)
    paraphrased: str | None = None

    original: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return {k: v for k, v in d.items() if v is not None}


def records_to_json(
    records: list[CommentRecord],
    metadata: dict[str, Any] | None = None,
    indent: int = 2,
) -> str:
    payload: dict[str, Any] = {
        "comments": [r.to_dict() for r in records],
    }
    if metadata:
        payload["metadata"] = metadata
    return json.dumps(payload, indent=indent, ensure_ascii=False)


def save_records(
    records: list[CommentRecord],
    path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(records_to_json(records, metadata=metadata), encoding="utf-8")
    return p
