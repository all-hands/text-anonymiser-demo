from __future__ import annotations

from collections.abc import MutableMapping, Sequence
from dataclasses import dataclass

APPROVE = "Approve"
EDIT = "Edit"
SUPPRESS = "Suppress"
ACTIONS: tuple[str, ...] = (APPROVE, EDIT, SUPPRESS)


@dataclass(frozen=True)
class Decision:
    action: str
    text: str


def decision_key(file_key: str, index: int) -> str:
    return f"{file_key}_{index}"


def parse_decision_key(key: str) -> tuple[str, int] | None:
    file_key, sep, index = key.rpartition("_")
    if not sep or not index.isdigit():
        return None
    return file_key, int(index)


class ReviewStore:
    def __init__(self, decisions: MutableMapping[str, dict]) -> None:
        self._decisions = decisions

    def record(
        self,
        file_key: str,
        index: int,
        action: str,
        *,
        original: str,
        edited: str,
    ) -> None:
        text = edited if action == EDIT else original
        self._decisions[decision_key(file_key, index)] = {"action": action, "text": text}

    def get(self, file_key: str, index: int) -> Decision | None:
        raw = self._decisions.get(decision_key(file_key, index))
        if raw is None:
            return None
        return Decision(action=raw["action"], text=raw["text"])

    def suppressed_count(self, file_key: str) -> int:
        count = 0
        for key, raw in self._decisions.items():
            parsed = parse_decision_key(key)
            if parsed is None or parsed[0] != file_key:
                continue
            if raw["action"] == SUPPRESS:
                count += 1
        return count

    def reviewed_lines(self, file_key: str, lines: Sequence[str]) -> list[str]:
        kept: list[str] = []
        for index, line in enumerate(lines):
            decision = self.get(file_key, index)
            if decision is None or decision.action == APPROVE:
                kept.append(line)
            elif decision.action == SUPPRESS:
                continue
            elif decision.action == EDIT:
                kept.append(decision.text)
            else:
                kept.append(line)
        return kept
