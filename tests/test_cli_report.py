from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from anonymizer import report
from anonymizer.compliance import MODE_BASIC
from anonymizer.replacer import DEFAULT_PLACEHOLDERS

ROOT = Path(__file__).resolve().parents[1]
TEXT = "Call +44 7700 900123 today.\nNothing to see here.\n"


def _cli(tmp_path: Path, *flags: str) -> subprocess.CompletedProcess[str]:
    src, dst = tmp_path / "in.txt", tmp_path / "out.txt"
    src.write_text(TEXT, encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(ROOT / "anonymize.py"), "-i", str(src), "-o", str(dst),
         "--no-ner", "--basic", *flags],
        check=True, capture_output=True, text=True, cwd=ROOT,
    )


def test_every_redaction_label_has_its_own_colour() -> None:
    assert set(report._LABEL_COLORS) == set(DEFAULT_PLACEHOLDERS)
    assert set(report._LABEL_STYLES) == set(DEFAULT_PLACEHOLDERS)
    assert report._LABEL_COLORS["PRONOUN"] == "medium_purple"


def test_stream_writes_sidecars_and_no_report(tmp_path: Path) -> None:
    result = _cli(tmp_path, "--stream", "--provenance", "--ropa", "--responsible-party", "Tester")

    assert result.stdout.splitlines() == ["Call +44 7700 [ID] today.", "Nothing to see here."]
    assert "Processing complete" not in result.stdout
    assert "written" not in result.stdout
    assert "Provenance written" in result.stderr
    assert "RoPA entry written" in result.stderr

    prov = json.loads((tmp_path / "out.txt.prov.json").read_text(encoding="utf-8"))
    ropa = json.loads((tmp_path / "out.txt.ropa.json").read_text(encoding="utf-8"))
    assert prov["provenance"]["responsible_party"] == "Tester"
    assert prov["provenance"]["processing_steps"]
    assert ropa["ropa_entry"]["technical_measures"]["detection_mode"] == MODE_BASIC
    assert not (tmp_path / "out.txt").exists()


def test_stream_without_flags_writes_no_sidecars(tmp_path: Path) -> None:
    result = _cli(tmp_path, "--stream")

    assert result.stdout.splitlines() == ["Call +44 7700 [ID] today.", "Nothing to see here."]
    assert "written" not in result.stderr
    assert not list(tmp_path.glob("*.json"))


def test_stream_save_map_message_stays_off_stdout(tmp_path: Path) -> None:
    result = _cli(tmp_path, "--stream", "--consistent", "--save-map", str(tmp_path / "map.json"))

    assert result.stdout.splitlines() == ["Call +44 7700 [ID_1] today.", "Nothing to see here."]
    assert "pseudonym map" not in result.stdout.lower()
    assert "pseudonym map" in result.stderr.lower()
    assert (tmp_path / "map.json").exists()


def test_file_mode_still_prints_the_report(tmp_path: Path) -> None:
    result = _cli(tmp_path, "--provenance")

    assert "Processing complete" in result.stdout
    assert "Provenance written" in result.stdout
    assert (tmp_path / "out.txt.prov.json").exists()
