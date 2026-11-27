import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE_LINK = re.compile(r"^https://github\.com/[\w.-]+/[\w.-]+$")


def _pyproject_source_url() -> str:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return data["project"]["urls"]["Source"]


def test_package_metadata_names_a_source_url() -> None:
    assert SOURCE_LINK.match(_pyproject_source_url())


def test_footer_links_to_the_same_source_url(monkeypatch) -> None:
    import pytest

    pytest.importorskip("streamlit", reason="the footer is a Streamlit element")
    import app_common

    shown: list[str] = []
    monkeypatch.setattr(app_common.st, "markdown", lambda body, **kw: shown.append(body))
    app_common.page_license_footer()
    html = "\n".join(shown)
    assert SOURCE_LINK.match(app_common.SOURCE_URL)
    assert app_common.SOURCE_URL == _pyproject_source_url()
    assert f'href="{app_common.SOURCE_URL}"' in html
    assert "Source code" in html
