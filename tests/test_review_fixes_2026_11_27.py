from __future__ import annotations

import io
import json
import math
import zipfile

import pytest

from anonymizer.aggregator import Aggregator, SubTheme, ThemeSummary
from anonymizer.diagnostics import text_length_bucket
from anonymizer.level_runners import themes_json


def _theme(name: str, indices: tuple[int, ...]) -> ThemeSummary:
    return ThemeSummary(
        theme=name,
        summary=f"{name} summary",
        comment_count=len(indices),
        sentiment="neutral",
        source_indices=indices,
        subthemes=(SubTheme(name=f"{name} sub", source_indices=indices),),
        recommendations=(f"Fix {name}",),
    )


def test_local_source_assignment_keeps_subthemes_and_recommendations() -> None:
    themes = [_theme("Parking", (1,)), _theme("Catering", ())]
    out = Aggregator._assign_sources_locally(themes, ["parking is bad", "catering food"])
    for before, after in zip(themes, out):
        assert after.subthemes == before.subthemes
        assert after.recommendations == before.recommendations
    assert out[0].source_indices == (1,)
    assert out[1].source_indices


def test_themes_json_carries_public_subthemes_and_recommendations() -> None:
    doc = json.loads(themes_json([_theme("Parking", (1, 2))]))
    assert doc[0]["subthemes"] == ["Parking sub"]
    assert doc[0]["recommendations"] == ["Fix Parking"]
    text = json.dumps(doc)
    assert "source_indices" not in text and "source_positions" not in text


def test_length_bucket_boundary_label() -> None:
    assert text_length_bucket("x" * 299) == "Long (150–300)"
    assert text_length_bucket("x" * 300) == "Very long (300+)"


def test_zip_member_that_understates_its_size_cannot_expand_past_it() -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("big.xml", b"a" * 1_000_000)
    raw = bytearray(buf.getvalue())
    for sig, offset in ((b"PK\x03\x04", 22), (b"PK\x01\x02", 24)):
        pos = raw.find(sig)
        raw[pos + offset:pos + offset + 4] = (10).to_bytes(4, "little")
    with zipfile.ZipFile(io.BytesIO(bytes(raw))) as zf:
        try:
            data = zf.read("big.xml")
        except zipfile.BadZipFile:
            return
    assert len(data) <= 10


def test_xlsx_cell_with_a_newline_stays_one_comment() -> None:
    openpyxl = pytest.importorskip("openpyxl")
    from anonymizer.ingest import read_document

    wb = openpyxl.Workbook()
    wb.active.append(["Line one\nLine two"])
    buf = io.BytesIO()
    wb.save(buf)
    assert read_document(buf.getvalue(), "x.xlsx") == "Line one Line two"


def test_docx_line_break_stays_one_comment() -> None:
    docx = pytest.importorskip("docx")
    from anonymizer.ingest import read_document

    document = docx.Document()
    paragraph = document.add_paragraph("Line one")
    paragraph.add_run().add_break()
    paragraph.add_run("Line two")
    buf = io.BytesIO()
    document.save(buf)
    assert read_document(buf.getvalue(), "x.docx") == "Line one Line two"


def test_unmeasured_authorship_resistance_is_not_a_perfect_score() -> None:
    pytest.importorskip("sklearn")
    from benchmark.metrics.privacy import AuthorshipResistance

    result = AuthorshipResistance().compute(["a", "b"], ["a", "b"])
    assert math.isnan(result.value)
    assert "not measured" in result.details["note"]


def test_results_write_unmeasured_values_as_null(tmp_path) -> None:
    from benchmark.metrics.base import NOT_AVAILABLE, MetricResult
    from benchmark.results import BenchmarkRun, ModelTaskResult

    res = BenchmarkRun.create(corpus_path="c", corpus_lines=1)
    res.results.append(ModelTaskResult(
        model_name="m", task_name="t", elapsed_seconds=0.0,
        metrics=[MetricResult("x", NOT_AVAILABLE, "higher_is_better")],
    ))
    path = tmp_path / "r.json"
    res.save_json(path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["results"][0]["metrics"]["x"]["value"] is None


def test_unknown_prediction_labels_count_as_false_positives(monkeypatch) -> None:
    from anonymizer.detectors import BaseDetector, PIISpan
    from benchmark.detection import evaluate as ev
    from benchmark.detection.gold import GoldDocument

    class Stub(BaseDetector):
        def detect(self, text):
            return [PIISpan(0, 3, "PII"), PIISpan(4, 7, "PRONOUN")]

    monkeypatch.setattr(ev, "build_detector", lambda spec: Stub())
    doc = GoldDocument(id="t-1", lang="en", text="abc she", spans=())
    result = ev.evaluate_detector("stub", [doc])
    assert result.num_pred_spans == 1
    assert sum(lm.fp for lm in result.modes["exact"].per_label.values()) == 1


def test_provenance_namespace_is_a_urn() -> None:
    from anonymizer import provenance

    assert provenance._PROV_NS.startswith("urn:")
