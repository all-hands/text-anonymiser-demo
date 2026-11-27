from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _demo_mode_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEXT_ANONYMISER_DEMO", "0")
