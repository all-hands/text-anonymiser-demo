from __future__ import annotations

import warnings

import pytest

from anonymizer.llm.base import BaseLLMBackend
from anonymizer.quasi_identifiers import LLM_UNPARSEABLE_FLAG, QuasiIdentifierScorer


class FakeLLM(BaseLLMBackend):
    def __init__(self, reply: str) -> None:
        self.reply = reply

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        return self.reply


BENIGN = "The lectures were fine."


@pytest.mark.parametrize("reply", ["high risk", "", "Risk: 0.4", "nan", "inf"])
def test_score_unparseable_reply_is_max_risk(reply):
    scorer = QuasiIdentifierScorer(llm=FakeLLM(reply))
    with pytest.warns(RuntimeWarning, match="non-numeric"):
        a = scorer.score(BENIGN)
    assert a.score == 1.0
    assert LLM_UNPARSEABLE_FLAG in a.flags


@pytest.mark.parametrize("reply", ["high risk", "", "nan"])
def test_score_batch_unparseable_reply_is_max_risk(reply):
    scorer = QuasiIdentifierScorer(llm=FakeLLM(reply))
    with pytest.warns(RuntimeWarning, match="non-numeric"):
        out = scorer.score_batch([BENIGN, BENIGN])
    assert [a.score for a in out] == [1.0, 1.0]
    assert all(LLM_UNPARSEABLE_FLAG in a.flags for a in out)


def test_valid_reply_unchanged():
    scorer = QuasiIdentifierScorer(llm=FakeLLM(" 0.35\n"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        a = scorer.score(BENIGN)
        b = scorer.score_batch([BENIGN])[0]
    assert a.score == b.score == 0.35
    assert LLM_UNPARSEABLE_FLAG not in a.flags


def test_out_of_range_reply_is_clamped_not_failed():
    scorer = QuasiIdentifierScorer(llm=FakeLLM("7"))
    assert scorer.score(BENIGN).score == 1.0
    assert LLM_UNPARSEABLE_FLAG not in scorer.score(BENIGN).flags


def test_no_llm_no_flag():
    a = QuasiIdentifierScorer().score(BENIGN)
    assert a.score == 0.0 and a.flags == []
