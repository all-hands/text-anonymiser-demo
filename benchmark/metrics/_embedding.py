from __future__ import annotations

from functools import cache
from typing import Any

DEFAULT_SENTENCE_MODEL = "all-MiniLM-L6-v2"


@cache
def sentence_model(model_name: str = DEFAULT_SENTENCE_MODEL) -> Any:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)
