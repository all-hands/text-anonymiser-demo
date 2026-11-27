from __future__ import annotations

import threading
import time
from collections.abc import Callable

DEFAULT_MAX_FAILURES = 5
DEFAULT_BASE_DELAY = 30.0
DEFAULT_MAX_DELAY = 900.0
_STALE_AFTER = 3600.0
_MAX_KEYS = 10_000


class LoginLimiter:
    def __init__(
        self,
        max_failures: int = DEFAULT_MAX_FAILURES,
        base_delay: float = DEFAULT_BASE_DELAY,
        max_delay: float = DEFAULT_MAX_DELAY,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_failures < 1 or base_delay <= 0 or max_delay < base_delay:
            raise ValueError("invalid limiter parameters")
        self.max_failures = max_failures
        self.base_delay = base_delay
        self.max_delay = max_delay
        self._clock = clock
        self._lock = threading.Lock()
        self._state: dict[str, tuple[int, float, float]] = {}

    def locked_for(self, key: str) -> float:
        with self._lock:
            entry = self._state.get(key)
            if entry is None:
                return 0.0
            return max(0.0, entry[1] - self._clock())

    def record_failure(self, key: str) -> float:
        with self._lock:
            now = self._clock()
            self._prune(now)
            failures = self._state.get(key, (0, 0.0, 0.0))[0] + 1
            delay = 0.0
            if failures >= self.max_failures:
                exponent = min(failures - self.max_failures, 62)
                delay = min(self.base_delay * (2 ** exponent), self.max_delay)
            self._state[key] = (failures, now + delay, now)
            return delay

    def record_success(self, key: str) -> None:
        with self._lock:
            self._state.pop(key, None)

    def _prune(self, now: float) -> None:
        stale = [
            k for k, (_, until, last) in self._state.items()
            if until <= now and now - last > _STALE_AFTER
        ]
        for k in stale:
            del self._state[k]
        if len(self._state) >= _MAX_KEYS:
            for k, _ in sorted(
                self._state.items(), key=lambda kv: kv[1][2]
            )[: _MAX_KEYS // 10]:
                del self._state[k]
