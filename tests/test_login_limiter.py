from __future__ import annotations

import pytest

from anonymizer.login_limiter import LoginLimiter


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _lim(clock: Clock, **kw) -> LoginLimiter:
    return LoginLimiter(max_failures=3, base_delay=30, max_delay=240,
                        clock=clock, **kw)


def test_no_lock_below_threshold() -> None:
    c = Clock()
    lim = _lim(c)
    assert lim.record_failure("a") == 0
    assert lim.record_failure("a") == 0
    assert lim.locked_for("a") == 0


def test_lock_then_exponential_backoff_capped() -> None:
    c = Clock()
    lim = _lim(c)
    for _ in range(2):
        lim.record_failure("a")
    delays = []
    for _ in range(5):
        delays.append(lim.record_failure("a"))
        assert lim.locked_for("a") == delays[-1]
        c.now += delays[-1] + 1
    assert delays == [30, 60, 120, 240, 240]


def test_lock_counts_down_and_expires() -> None:
    c = Clock()
    lim = _lim(c)
    for _ in range(3):
        lim.record_failure("a")
    c.now += 10
    assert lim.locked_for("a") == pytest.approx(20)
    c.now += 20
    assert lim.locked_for("a") == 0


def test_success_resets() -> None:
    c = Clock()
    lim = _lim(c)
    for _ in range(3):
        lim.record_failure("a")
    lim.record_success("a")
    assert lim.locked_for("a") == 0
    assert lim.record_failure("a") == 0


def test_keys_are_independent() -> None:
    c = Clock()
    lim = _lim(c)
    for _ in range(3):
        lim.record_failure("a")
    assert lim.locked_for("a") > 0
    assert lim.locked_for("b") == 0


def test_stale_records_pruned_and_key_count_bounded() -> None:
    c = Clock()
    lim = _lim(c)
    lim.record_failure("old")
    c.now += 7200
    lim.record_failure("new")
    assert "old" not in lim._state
    for i in range(10_500):
        lim.record_failure(f"k{i}")
    assert len(lim._state) <= 10_000


def test_invalid_parameters() -> None:
    with pytest.raises(ValueError):
        LoginLimiter(max_failures=0)
    with pytest.raises(ValueError):
        LoginLimiter(base_delay=10, max_delay=5)
