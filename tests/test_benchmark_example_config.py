from __future__ import annotations

from pathlib import Path

import pytest

import benchmark.config as bc

EXAMPLE = Path(__file__).resolve().parents[1] / "benchmark_config.example.yaml"


def test_example_config_builds() -> None:
    pytest.importorskip("httpx")
    pytest.importorskip("ollama")
    config = bc.load_config(EXAMPLE)
    assert config["corpus"]
    adapters = bc.build_adapters(config)
    assert adapters and len(adapters) == len(config["models"])
    assert len(bc.build_tasks(config)) == len(config["tasks"])
    bc._ensure_metric_registry()
    assert set(config["metrics"]) <= set(bc._METRIC_FACTORIES)
