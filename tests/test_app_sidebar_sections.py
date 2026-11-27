from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import pytest

from anonymizer.pipeline import ProtectionLevel
from app_catalogues import LEVEL_CHOICES

ROOT = Path(__file__).resolve().parent.parent
SIDEBAR = ROOT / "app_sidebar.py"

MAX_UNIT_LINES = 150

SECTION_HELPERS_IN_PAGE_ORDER = (
    "_protection_level_section",
    "_llm_section",
    "_performance_section",
    "_flag_section",
    "_dp_section",
    "_detection_mode_section",
    "_custom_patterns_section",
    "_model_section",
    "_replacement_tokens_section",
    "_report_section",
    "_whitelist_section",
    "_compliance_section",
)


def _module_functions() -> dict[str, ast.FunctionDef]:
    tree = ast.parse(SIDEBAR.read_text(encoding="utf-8"), str(SIDEBAR))
    return {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}


def _unit_lines(fn: ast.FunctionDef) -> int:
    return fn.end_lineno - fn.lineno + 1


def test_no_sidebar_function_exceeds_the_unit_size() -> None:
    too_big = {
        name: _unit_lines(fn)
        for name, fn in _module_functions().items()
        if _unit_lines(fn) > MAX_UNIT_LINES
    }
    assert too_big == {}


def test_every_section_has_a_helper() -> None:
    assert set(SECTION_HELPERS_IN_PAGE_ORDER) <= set(_module_functions())


def test_render_sidebar_calls_the_section_helpers_in_page_order() -> None:
    body = _module_functions()["render_sidebar"]
    calls = sorted(
        (node.lineno, node.func.id)
        for node in ast.walk(body)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in SECTION_HELPERS_IN_PAGE_ORDER
    )
    assert tuple(name for _, name in calls) == SECTION_HELPERS_IN_PAGE_ORDER


@pytest.mark.skipif(
    importlib.util.find_spec("streamlit") is None,
    reason="AppTest needs Streamlit (full-dependency run)",
)
def test_dp_controls_appear_only_at_the_aggregate_level() -> None:
    from streamlit.testing.v1 import AppTest

    aggregate = next(lbl for lbl, lvl in LEVEL_CHOICES.items()
                     if lvl == ProtectionLevel.AGGREGATE)
    other = next(lbl for lbl, lvl in LEVEL_CHOICES.items()
                 if lvl != ProtectionLevel.AGGREGATE)

    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60)
    at.run()
    assert not at.exception
    assert "Enable DP noise" not in [t.label for t in at.sidebar.toggle]

    level = next(r for r in at.sidebar.radio if r.label == "level")
    level.set_value(aggregate).run()
    assert not at.exception
    assert "Enable DP noise" in [t.label for t in at.sidebar.toggle]

    level = next(r for r in at.sidebar.radio if r.label == "level")
    level.set_value(other).run()
    assert not at.exception
    assert "Enable DP noise" not in [t.label for t in at.sidebar.toggle]
