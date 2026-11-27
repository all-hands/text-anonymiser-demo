from __future__ import annotations

import gc

from .detectors import BaseDetector
from .llm.base import BaseLLMBackend


def free_detector_memory(detectors: list[BaseDetector]) -> None:
    for detector in detectors:
        if hasattr(detector, "free_memory"):
            detector.free_memory()

    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except ImportError:
        pass


def free_llm_memory(llm: BaseLLMBackend | None) -> None:
    if llm is not None and hasattr(llm, "free_memory"):
        llm.free_memory()
