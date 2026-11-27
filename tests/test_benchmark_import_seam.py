from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _run(code: str) -> str:
    result = subprocess.run(
        [sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(REPO)!r}); {code}"],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def test_metrics_base_import_loads_no_anonymizer_module() -> None:
    count = _run(
        "import benchmark.metrics.base as m; "
        "print(sum(1 for k in sys.modules if k.startswith('anonymizer')))"
    )
    assert count == "0"


def test_adapter_base_import_loads_no_anonymizer_module() -> None:
    count = _run(
        "import benchmark.adapters.base as m; "
        "print(sum(1 for k in sys.modules if k.startswith('anonymizer')))"
    )
    assert count == "0"


def test_lazy_facade_names_still_resolve() -> None:
    out = _run(
        "from benchmark import MetricResult, ModelAdapter, ModelInfo, BenchmarkRun; "
        "from benchmark.adapters import OllamaAdapter, ClaudeAdapter; "
        "print(MetricResult.__name__, ModelAdapter.__name__, ModelInfo.__name__, "
        "BenchmarkRun.__name__, OllamaAdapter.__name__, ClaudeAdapter.__name__)"
    )
    assert out == "MetricResult ModelAdapter ModelInfo BenchmarkRun OllamaAdapter ClaudeAdapter"


def test_unknown_facade_name_raises_import_error() -> None:
    code = f"import sys; sys.path.insert(0, {str(REPO)!r}); from benchmark import no_such_name"
    result = subprocess.run(
        [sys.executable, "-I", "-c", code],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "no_such_name" in result.stderr
