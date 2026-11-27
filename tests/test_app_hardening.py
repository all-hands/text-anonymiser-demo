from __future__ import annotations

import ast
from pathlib import Path

import pytest

from anonymizer.pipeline import ProtectionLevel
from app_settings import llm_destination, privacy_caption

ROOT = Path(__file__).resolve().parent.parent
APP_SOURCE = (ROOT / "streamlit_app.py").read_text(encoding="utf-8")
APP_COMMON_SOURCE = (ROOT / "app_common.py").read_text(encoding="utf-8")
UI_FILES = [
    ROOT / "streamlit_app.py",
    *sorted(ROOT.glob("app_*.py")),
    *sorted((ROOT / "pages").glob("*.py")),
]


def _load_config() -> dict:
    tomllib = pytest.importorskip("tomllib")
    return tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text())


def test_config_telemetry_off() -> None:
    cfg = _load_config()
    assert cfg["browser"]["gatherUsageStats"] is False


def test_config_does_not_force_a_theme() -> None:
    cfg = _load_config()
    assert not cfg.get("theme")


def test_theme_css_module_is_gone() -> None:
    assert not (ROOT / "theme.py").exists()
    assert "from theme import" not in APP_SOURCE
    for page in (ROOT / "pages").glob("*.py"):
        assert "from theme import" not in page.read_text(encoding="utf-8")


_OLLAMA_URL = "http://ollama.internal.example:11434"
_LOCAL_COPY = "Processing runs on the **server hosting this app**"


@pytest.mark.parametrize("level", list(ProtectionLevel))
@pytest.mark.parametrize("provider", [None, "ollama", "claude"])
@pytest.mark.parametrize("demo_mode", [False, True])
def test_privacy_copy_is_accurate_when_hosted(level, provider, demo_mode) -> None:
    copy = privacy_caption(level, provider, demo_mode=demo_mode, ollama_url=_OLLAMA_URL)

    assert "no data leaves your machine" not in copy.lower()
    assert _LOCAL_COPY in copy


def test_redact_level_sends_nothing_outside_the_server() -> None:
    copy = privacy_caption(ProtectionLevel.REDACT, "claude", demo_mode=False, ollama_url=_OLLAMA_URL)

    assert copy.startswith(_LOCAL_COPY)
    assert "does not go to any external service" in copy


def test_ollama_url_is_shown_only_for_a_real_ollama_endpoint() -> None:
    live = privacy_caption(ProtectionLevel.FLAG, "ollama", demo_mode=False, ollama_url=_OLLAMA_URL)
    demo = privacy_caption(ProtectionLevel.FLAG, "ollama", demo_mode=True, ollama_url=_OLLAMA_URL)

    assert _OLLAMA_URL in live
    assert _OLLAMA_URL not in demo
    assert "built-in simulator" in demo
    assert _OLLAMA_URL not in llm_destination("ollama", demo_mode=True, ollama_url=_OLLAMA_URL)
    assert llm_destination("ollama", demo_mode=False, ollama_url=_OLLAMA_URL) == (
        f"the Ollama server this app is configured with (`{_OLLAMA_URL}`)"
    )


def test_no_print_anywhere_in_the_ui() -> None:
    offenders = [p.name for p in UI_FILES if "print(" in p.read_text(encoding="utf-8")]
    assert offenders == []
    assert all("=== Redaction Key" not in p.read_text(encoding="utf-8") for p in UI_FILES)


def test_no_your_machine_wording_anywhere_in_the_ui() -> None:
    for path in UI_FILES:
        assert "no data leaves your machine" not in path.read_text(encoding="utf-8").lower(), path.name


def _decorated_cache_functions(source: str) -> list[ast.FunctionDef]:
    tree = ast.parse(source)
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        for dec in node.decorator_list:
            is_cache = (
                (isinstance(dec, ast.Call)
                 and isinstance(dec.func, ast.Attribute)
                 and dec.func.attr == "cache_resource")
                or (isinstance(dec, ast.Attribute) and dec.attr == "cache_resource")
            )
            if is_cache:
                found.append(node)
    return found


def test_cache_resource_functions_take_no_credentials() -> None:
    offenders = []
    for func in _decorated_cache_functions(APP_SOURCE):
        arg_names = [a.arg for a in func.args.args]
        bad = [
            name for name in arg_names
            if any(s in name.lower() for s in ("key", "secret", "token", "api"))
        ]
        if bad:
            offenders.append((func.name, bad))
    assert offenders == [], offenders


def test_shared_model_cache_owns_only_model_objects() -> None:
    funcs = {
        f.name: f for f in _decorated_cache_functions(APP_SOURCE)
    }
    assert "_shared_ner_model" in funcs, "shared model cache layer missing"
    args = [a.arg for a in funcs["_shared_ner_model"].args.args]
    assert set(args) == {"kind", "model_name", "labels_frozen"}, args


def test_password_gate_uses_timing_safe_compare() -> None:
    assert "hmac.compare_digest" in APP_COMMON_SOURCE


def _app_common():
    pytest.importorskip("streamlit", reason="app_common imports Streamlit")
    import app_common

    return app_common


def test_env_helpers_fall_back_on_unset_empty_or_junk(monkeypatch) -> None:
    app_common = _app_common()
    name = "TA_TEST_LIMIT"

    monkeypatch.delenv(name, raising=False)
    assert app_common.env_float(name, 5.0) == 5.0
    assert app_common.env_int(name, 2_000_000) == 2_000_000

    monkeypatch.setenv(name, "")
    assert app_common.env_float(name, 5.0) == 5.0

    monkeypatch.setenv(name, "lots")
    assert app_common.env_float(name, 5.0) == 5.0
    assert app_common.env_int(name, 2_000_000) == 2_000_000

    monkeypatch.setenv(name, "0.5")
    assert app_common.env_float(name, 5.0) == 0.5
    monkeypatch.setenv(name, "7")
    assert app_common.env_int(name, 2_000_000) == 7
    monkeypatch.setenv(name, "2.5")
    assert app_common.env_int(name, 2_000_000) == 2_000_000


def _demo_env(monkeypatch, tmp_path: Path, text: str) -> None:
    sample = tmp_path / "sample_comments.txt"
    sample.write_text(text, encoding="utf-8")
    monkeypatch.setenv("TEXT_ANONYMISER_DEMO", "1")
    monkeypatch.setenv("TEXT_ANONYMISER_DEMO_DELAY", "0")
    monkeypatch.setenv("TEXT_ANONYMISER_DEMO_SAMPLE", str(sample))
    monkeypatch.delenv("TEXT_ANONYMISER_PASSWORD", raising=False)


def _run_regex_only(at) -> None:
    [model_box] = [sb for sb in at.sidebar.selectbox if sb.label == "spaCy model"]
    model_box.set_value("Regex only (no model)")
    at.run()
    run = next(b for b in at.button if b.label == "Run")
    run.click()
    at.run()


def _apptest():
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60)


_SAMPLE_TEXT = "Email alice.fictional@example.org about the course. " * 6


def test_upload_limit_is_read_from_the_environment(monkeypatch, tmp_path) -> None:
    pytest.importorskip("streamlit", reason="the app needs the full dependency set (requirements-dev.lock.txt)")
    _demo_env(monkeypatch, tmp_path, _SAMPLE_TEXT)

    monkeypatch.delenv("MAX_UPLOAD_MB", raising=False)
    control = _apptest()
    control.run()
    _run_regex_only(control)
    assert not control.exception, control.exception
    assert len(control.session_state["run_results"]) == 1
    assert not any("per-file limit" in e.value for e in control.error)

    monkeypatch.setenv("MAX_UPLOAD_MB", "0.0001")
    limited = _apptest()
    limited.run()
    _run_regex_only(limited)
    assert any("per-file limit" in e.value for e in limited.error)
    assert limited.session_state["run_results"] == []


def test_run_char_limit_is_read_from_the_environment(monkeypatch, tmp_path) -> None:
    pytest.importorskip("streamlit", reason="the app needs the full dependency set (requirements-dev.lock.txt)")
    _demo_env(monkeypatch, tmp_path, _SAMPLE_TEXT)
    monkeypatch.setenv("MAX_RUN_CHARS", "10")

    at = _apptest()
    at.run()
    _run_regex_only(at)

    assert any("Run limit reached" in e.value for e in at.error)
    assert at.session_state["run_results"] == []


def test_run_with_no_results_renders_without_exception(monkeypatch, tmp_path) -> None:
    pytest.importorskip("streamlit", reason="the app needs the full dependency set (requirements-dev.lock.txt)")
    _demo_env(monkeypatch, tmp_path, _SAMPLE_TEXT)
    monkeypatch.setenv("MAX_RUN_CHARS", "10")

    at = _apptest()
    at.run()
    _run_regex_only(at)

    assert not at.exception, at.exception


def test_redaction_key_is_kept_out_of_server_stdout(monkeypatch, tmp_path, capsys) -> None:
    pytest.importorskip("streamlit", reason="the app needs the full dependency set (requirements-dev.lock.txt)")
    _demo_env(monkeypatch, tmp_path, _SAMPLE_TEXT)

    at = _apptest()
    at.run()
    [key_toggle] = [t for t in at.sidebar.toggle if t.label == "Build redaction key"]
    key_toggle.set_value(True)
    at.run()
    capsys.readouterr()
    _run_regex_only(at)
    assert not at.exception, at.exception

    printed = capsys.readouterr().out
    assert "Redaction Key" not in printed
    assert "=== " not in printed
    [result] = at.session_state["run_results"]
    assert result["stats"].redaction_key


def test_default_limits_are_5_mb_per_file_and_2_000_000_chars_per_run(
    monkeypatch, tmp_path,
) -> None:
    pytest.importorskip("streamlit", reason="the app needs the full dependency set (requirements-dev.lock.txt)")
    monkeypatch.delenv("MAX_UPLOAD_MB", raising=False)
    monkeypatch.delenv("MAX_RUN_CHARS", raising=False)
    from anonymizer.pipeline import AnonymizationPipeline

    def admitted(*a, **k):
        raise AssertionError("the input was admitted past the default limit")

    monkeypatch.setattr(AnonymizationPipeline, "run_text", admitted)

    _demo_env(monkeypatch, tmp_path, "x" * (5 * 1024 * 1024 + 1))
    big = _apptest()
    big.run()
    _run_regex_only(big)
    assert any("server's 5 MB per-file limit" in e.value for e in big.error), [
        e.value for e in big.error
    ]
    assert big.session_state["run_results"] == []

    _demo_env(monkeypatch, tmp_path, "x" * 2_000_001)
    long = _apptest()
    long.run()
    _run_regex_only(long)
    assert any("2,000,000 characters per run" in e.value for e in long.error), [
        e.value for e in long.error
    ]
    assert long.session_state["run_results"] == []


def test_ollama_endpoint_is_read_from_the_environment(monkeypatch, tmp_path) -> None:
    pytest.importorskip("streamlit", reason="the app needs the full dependency set (requirements-dev.lock.txt)")
    import socket

    configured = "http://ollama-from-env.invalid:11434"
    monkeypatch.setenv("OLLAMA_BASE_URL", configured + "/")
    monkeypatch.setenv("TEXT_ANONYMISER_DEMO", "0")
    monkeypatch.delenv("TEXT_ANONYMISER_PASSWORD", raising=False)

    def refuse(*a, **k):
        raise ConnectionRefusedError("no network in tests")

    monkeypatch.setattr(socket.socket, "connect", refuse)

    at = _apptest()
    at.run()
    at.sidebar.radio[0].set_value("Paraphrase")
    at.run()
    assert not at.exception, at.exception

    shown = " ".join(c.value for c in at.sidebar.caption) + " ".join(
        e.value for e in at.sidebar.error
    )
    assert f"Ollama endpoint (server-configured): `{configured}`" in shown
    assert f"`{configured}/" not in shown
    assert "localhost:11434" not in shown
