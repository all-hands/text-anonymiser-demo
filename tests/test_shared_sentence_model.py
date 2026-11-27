from __future__ import annotations

import sys
import types

import pytest

from benchmark.metrics import _embedding
from benchmark.metrics.privacy import EmbeddingDistance
from benchmark.metrics.reidentification import ReidentificationAttack
from benchmark.metrics.utility import SemanticSimilarity


@pytest.fixture
def fake_sentence_transformers(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    built: list[str] = []

    class FakeSentenceTransformer:
        def __init__(self, model_name: str) -> None:
            built.append(model_name)

    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    _embedding.sentence_model.cache_clear()
    yield built
    _embedding.sentence_model.cache_clear()


def test_embedding_metrics_share_one_model(fake_sentence_transformers: list[str]) -> None:
    metrics = [EmbeddingDistance(), SemanticSimilarity(), ReidentificationAttack()]
    for m in metrics:
        m._load()

    assert fake_sentence_transformers == ["all-MiniLM-L6-v2"]
    assert len({id(m._model) for m in metrics}) == 1


def test_a_different_model_name_gets_its_own_model(fake_sentence_transformers: list[str]) -> None:
    a, b = EmbeddingDistance(), SemanticSimilarity(model_name="other-model")
    a._load()
    b._load()

    assert fake_sentence_transformers == ["all-MiniLM-L6-v2", "other-model"]
    assert a._model is not b._model


def test_constructing_a_metric_loads_nothing(fake_sentence_transformers: list[str]) -> None:
    EmbeddingDistance()
    SemanticSimilarity()
    ReidentificationAttack()
    assert fake_sentence_transformers == []
