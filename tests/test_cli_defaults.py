import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT = "Call +44 7700 900123 or see https://example.org/jan today.\n"


def _run(tmp_path, *flags):
    src, dst = tmp_path / "in.txt", tmp_path / "out.txt"
    src.write_text(TEXT, encoding="utf-8")
    subprocess.run(
        [sys.executable, str(ROOT / "anonymize.py"), "-i", str(src), "-o", str(dst), "--no-ner", *flags],
        check=True, capture_output=True, cwd=ROOT,
    )
    return dst.read_text(encoding="utf-8")


def test_strict_is_default(tmp_path):
    out = _run(tmp_path)
    assert "+44 7700" not in out and "example.org" not in out


def test_basic_opts_out_of_strict_patterns(tmp_path):
    out = _run(tmp_path, "--basic")
    assert "example.org" in out
