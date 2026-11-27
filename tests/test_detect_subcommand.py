from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmark_cli import DEFAULT_GOLD_PATH, build_detection_parser, run_detection

NUM_GOLD_DOCS = 78
NUM_DE_DOCS = 8
NUM_NL_DOCS = 15


def _run_to_json(tmp_path: Path, extra_args: list[str]) -> dict:
    out = tmp_path / "detection.json"
    run_detection(["--no-detail", "-o", str(out), *extra_args])
    return json.loads(out.read_text(encoding="utf-8"))


def test_detection_parser_defaults() -> None:
    args = build_detection_parser().parse_args([])
    assert args.gold == DEFAULT_GOLD_PATH == "benchmark/data/detection_gold.jsonl"
    assert args.detectors is None
    assert args.mode == "both"
    assert args.iou == 0.5
    assert args.lang == "all"
    assert args.no_detail is False


def test_detect_writes_json_report(tmp_path: Path) -> None:
    data = _run_to_json(tmp_path, ["--detector", "regex:academic"])
    assert data["num_docs"] == NUM_GOLD_DOCS
    assert data["iou_threshold"] == 0.5
    res = data["results"][0]
    assert res["spec"] == "regex:academic"
    assert res["available"] is True
    assert set(res["modes"]) == {"exact", "partial"}
    assert res["modes"]["exact"]["overall"]["support"] > 0


def test_detect_defaults_to_regex_academic(tmp_path: Path) -> None:
    data = _run_to_json(tmp_path, [])
    assert data["results"][0]["spec"] == "regex:academic"


def test_detect_lang_filter(tmp_path: Path) -> None:
    data = _run_to_json(tmp_path, ["--lang", "nl"])
    assert data["num_docs"] == NUM_NL_DOCS


def test_detect_lang_filter_german(tmp_path: Path) -> None:
    data = _run_to_json(tmp_path, ["--lang", "de"])
    assert data["num_docs"] == NUM_DE_DOCS


def test_detect_lang_filter_with_no_docs_exits(tmp_path: Path) -> None:
    gold = tmp_path / "gold.jsonl"
    obj = {"id": "e1", "text": "Alice here", "lang": "en", "spans": []}
    gold.write_text(json.dumps(obj) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        run_detection(["--gold", str(gold), "--lang", "nl"])


def test_detect_missing_gold_exits(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        run_detection(["--gold", str(tmp_path / "nope.jsonl")])


def test_detect_single_mode_still_writes_both_modes(tmp_path: Path) -> None:
    data = _run_to_json(tmp_path, ["--mode", "exact"])
    assert set(data["results"][0]["modes"]) == {"exact", "partial"}


def test_detect_iou_threshold_recorded(tmp_path: Path) -> None:
    data = _run_to_json(tmp_path, ["--iou", "0.7"])
    assert data["iou_threshold"] == 0.7
