from __future__ import annotations

import pytest

from anonymizer.risk_score import (
    UNPARSEABLE_RISK,
    parse_risk_score,
    parse_risk_score_reply,
)
from benchmark.adapters.base import ModelAdapter, ModelInfo
from benchmark.tasks.adversarial import AdversarialRobustnessTask


class _FixedReplyAdapter(ModelAdapter):
    def __init__(self, reply: str) -> None:
        self._reply = reply

    def info(self) -> ModelInfo:
        return ModelInfo(name="fixed-reply", backend="test")

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        return self._reply


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ('{"score": 0.9, "flags": ["uniqueness"]}', 0.9),
        ('```json\n{"score": 0.25, "flags": []}\n```', 0.25),
        ("0.7", 0.7),
        (" 0.35\n", 0.35),
        ('{"score": 7}', 1.0),
        ('{"score": -2}', 0.0),
    ],
)
def test_well_formed_reply_is_read(reply: str, expected: float) -> None:
    assert parse_risk_score_reply(reply) == pytest.approx(expected)


@pytest.mark.parametrize(
    "reply",
    [
        "",
        "not json at all",
        "The risk is 0.2",
        '{"score": ',
        '{"flags": ["x"]}',
        '{"score": "high"}',
        '{"score": NaN}',
        '{"score": 0.2} trailing prose',
    ],
)
def test_malformed_reply_is_none_in_the_shared_parser(reply: str) -> None:
    assert parse_risk_score_reply(reply) is None


@pytest.mark.parametrize("reply", ["high risk", "", "nan", "inf"])
def test_bare_number_parser_fails_closed_to_none(reply: str) -> None:
    assert parse_risk_score(reply) is None


def test_unparseable_risk_is_maximum() -> None:
    assert UNPARSEABLE_RISK == 1.0


def test_malformed_reply_is_caught_by_adversarial_task_not_scored_zero() -> None:
    task = AdversarialRobustnessTask(risk_threshold=0.4, n_samples=3, seed=1)
    texts = ["Comment one.", "Comment two.", "Comment three."]

    result = task.run(_FixedReplyAdapter('{"score": 0.'), texts)

    scores = result.metadata["scores"]
    assert scores == [UNPARSEABLE_RISK] * 3
    assert 0.0 not in scores
    assert result.metadata["catch_rate"] == 1.0
    assert all(result.metadata["caught"])
    assert result.metadata["n_unparseable"] == 3


def test_well_formed_replies_are_not_counted_unparseable() -> None:
    task = AdversarialRobustnessTask(risk_threshold=0.4, n_samples=2, seed=1)
    result = task.run(_FixedReplyAdapter('{"score": 0.2, "flags": []}'), ["A.", "B."])
    assert result.metadata["n_unparseable"] == 0
