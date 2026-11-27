from __future__ import annotations

import pytest

pytest.importorskip("streamlit", reason="Streamlit app tests need the full dependency set (requirements-dev.lock.txt)")

from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent


def _fresh_app() -> AppTest:
    return AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60)


def test_apptest_renders_in_regex_mode() -> None:
    at = _fresh_app()
    at.run()
    assert not at.exception

    model_boxes = [sb for sb in at.sidebar.selectbox if sb.label == "spaCy model"]
    assert model_boxes, "spaCy model selectbox not found"
    model_boxes[0].set_value("Regex only (no model)")
    at.run()
    assert not at.exception

    assert any("Upload comments" in (u.label or "") for u in at.file_uploader), \
        "upload widget missing"
    assert any(b.label == "Run" for b in at.button), "Run button missing"
    all_text = " ".join(x.value for x in at.caption) + " ".join(x.value for x in at.info)
    assert "no data leaves your machine" not in all_text.lower()


def test_apptest_no_ollama_url_input() -> None:
    at = _fresh_app()
    at.run()
    assert not at.exception
    labels = [tb.label for tb in at.sidebar.text_input] + [tb.label for tb in at.text_input]
    assert "Ollama URL" not in labels


def _has_main_uploader(at) -> bool:
    return any("Upload comments" in (u.label or "") for u in at.file_uploader)


def test_apptest_password_gate_blocks_without_password(monkeypatch) -> None:
    monkeypatch.setenv("TEXT_ANONYMISER_PASSWORD", "sesame")
    at = _fresh_app()
    at.run()
    assert not at.exception
    assert len(at.file_uploader) == 0
    assert len(at.sidebar.radio) == 0
    assert any(tb.label == "Password" for tb in at.text_input)


def test_apptest_password_gate_rejects_wrong_password(monkeypatch) -> None:
    monkeypatch.setenv("TEXT_ANONYMISER_PASSWORD", "sesame")
    at = _fresh_app()
    at.run()
    at.text_input[0].set_value("wrong")
    at.run()
    assert not at.exception
    assert len(at.file_uploader) == 0, "wrong password must not reveal the app"
    assert any("Wrong password" in (e.value or "") for e in at.error)


def test_apptest_password_gate_admits_correct_password(monkeypatch) -> None:
    monkeypatch.setenv("TEXT_ANONYMISER_PASSWORD", "sesame")
    at = _fresh_app()
    at.run()
    at.text_input[0].set_value("sesame")
    at.run()
    assert not at.exception
    assert _has_main_uploader(at)
    assert len(at.sidebar.radio) >= 1


def test_apptest_password_gate_off_when_env_unset(monkeypatch) -> None:
    monkeypatch.delenv("TEXT_ANONYMISER_PASSWORD", raising=False)
    at = _fresh_app()
    at.run()
    assert not at.exception
    assert _has_main_uploader(at)
    assert not any(tb.label == "Password" for tb in at.text_input)


def test_apptest_password_gate_locks_out_and_skips_compare(monkeypatch) -> None:
    import app_common
    from anonymizer.login_limiter import LoginLimiter

    clock = [0.0]
    monkeypatch.setattr(
        app_common, "_CLIENT_LIMITER",
        LoginLimiter(2, 30, 60, clock=lambda: clock[0]),
    )
    monkeypatch.setattr(
        app_common, "_GLOBAL_LIMITER",
        LoginLimiter(100, 30, 60, clock=lambda: clock[0]),
    )
    monkeypatch.setenv("TEXT_ANONYMISER_PASSWORD", "sesame")

    def attempt(pw: str) -> AppTest:
        at = _fresh_app()
        at.run()
        at.text_input[0].set_value(pw)
        at.run()
        assert not at.exception
        return at

    attempt("bad1")
    locked = attempt("bad2")
    assert any("Too many failed attempts" in e.value for e in locked.error)
    refused = attempt("sesame")
    assert not _has_main_uploader(refused)
    assert any("Too many failed attempts" in e.value for e in refused.error)
    clock[0] += 31
    assert _has_main_uploader(attempt("sesame"))


def test_apptest_demo_mode_loads_sample_and_paraphrases_offline(
    monkeypatch, tmp_path
) -> None:
    import socket

    sample = tmp_path / "sample_comments.txt"
    sample.write_text(
        "Dr. Alice Fictional taught the course well. The exam was fair.\n"
        "Email me at alice.fictional@example.org about the project.\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("TEXT_ANONYMISER_DEMO", "1")
    monkeypatch.setenv("TEXT_ANONYMISER_DEMO_DELAY", "0")
    monkeypatch.setenv("TEXT_ANONYMISER_DEMO_SAMPLE", str(sample))
    monkeypatch.delenv("TEXT_ANONYMISER_PASSWORD", raising=False)

    def boom(*a, **k):
        raise AssertionError("network access attempted in demo mode")

    monkeypatch.setattr(socket.socket, "connect", boom)

    at = _fresh_app()
    at.run()
    assert not at.exception
    assert not any(tb.label == "Password" for tb in at.text_input)
    assert any("Demo mode: fictional sample data loaded" in i.value for i in at.info)
    assert any("sample_comments.txt" in i.value for i in at.info)

    model_boxes = [sb for sb in at.sidebar.selectbox if sb.label == "spaCy model"]
    model_boxes[0].set_value("Regex only (no model)")
    at.sidebar.radio[0].set_value("Paraphrase")
    at.run()
    assert not at.exception
    assert any(
        "(demo)" in str(getattr(sb, "value", "")) for sb in at.sidebar.selectbox
    ), "demo model label not selected"

    run = next(b for b in at.button if b.label == "Run")
    assert not run.proto.disabled
    run.click()
    at.run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    [result] = at.session_state["run_results"]
    assert result["uploaded_name"] == "sample_comments.txt"
    out = result["anonymized_text"]
    assert "alice.fictional@example.org" not in out
    assert out.strip()
    records = result["records"]
    assert records, "the run produced no records"
    shown = [r.anonymized for r in records] + [r.paraphrased or "" for r in records]
    assert not any("alice.fictional@example.org" in text for text in shown)
    assert any(text.strip() for text in shown)
