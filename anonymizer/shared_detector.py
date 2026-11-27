from __future__ import annotations

import threading

from .detectors import BaseDetector, PIISpan


class SharedModelDetector(BaseDetector):
    def __init__(self, detector: BaseDetector, lock: threading.Lock) -> None:
        self._shared = detector
        self._lock = lock

    @property
    def shared_detector(self) -> BaseDetector:
        return self._shared

    def detect(self, text: str) -> list[PIISpan]:
        with self._lock:
            return self._shared.detect(text)
