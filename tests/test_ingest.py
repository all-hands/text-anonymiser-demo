from __future__ import annotations

import io
import zipfile

import pytest

from anonymizer.ingest import (
    _MAX_ARCHIVE_COMPRESSION_RATIO,
    _MAX_ARCHIVE_UNCOMPRESSED_BYTES,
    read_document,
    read_document_file,
)


def test_txt_bytes_are_decoded_unchanged() -> None:
    text = "first comment\nsecond comment\n"
    assert read_document(text.encode("utf-8"), "comments.txt") == text


def test_txt_utf8_error_is_a_value_error() -> None:
    with pytest.raises(ValueError, match="utf-?8"):
        read_document(b"\xff\xfe\x00bad", "comments.txt")


def test_unsupported_suffix_is_rejected() -> None:
    with pytest.raises(ValueError, match="unsupported file type"):
        read_document(b"{}", "config.json")


def test_suffix_match_is_case_insensitive() -> None:
    assert read_document(b"hi", "NOTES.TXT") == "hi"


def test_read_document_file_missing_path() -> None:
    with pytest.raises(ValueError, match="file not found"):
        read_document_file("/nonexistent/comments.txt")


def _zip_bytes(
    members: dict[str, bytes], compression: int = zipfile.ZIP_DEFLATED
) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression) as zf:
        for name, payload in members.items():
            zf.writestr(name, payload)
    return buf.getvalue()


def test_guard_rejects_extreme_compression_ratio() -> None:
    bomb = _zip_bytes({"word/document.xml": b"A" * (1024 * 1024)})
    assert len(bomb) < 20 * 1024
    with pytest.raises(ValueError, match="unsafe compression ratio"):
        read_document(bomb, "bomb.docx")


def test_guard_rejects_oversized_archive(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        "anonymizer.ingest._MAX_ARCHIVE_UNCOMPRESSED_BYTES", 1000
    )
    payload = "".join(
        f"comment line {i} with ordinary text\n" for i in range(2000)
    ).encode()
    assert len(payload) > 1000
    archive = _zip_bytes({"word/document.xml": payload})
    ratio = len(payload) / max(len(archive), 1)
    assert ratio < _MAX_ARCHIVE_COMPRESSION_RATIO
    with pytest.raises(ValueError, match="too large to process"):
        read_document(archive, "big.docx")


def test_guard_rejects_non_zip_data() -> None:
    with pytest.raises(ValueError, match="not a valid .xlsx/.docx"):
        read_document(b"this is not a zip at all", "renamed.docx")


def test_guard_constants_are_sane() -> None:
    assert _MAX_ARCHIVE_UNCOMPRESSED_BYTES == 512 * 1024 * 1024
    assert _MAX_ARCHIVE_COMPRESSION_RATIO == 100


def test_guard_accepts_an_honest_small_archive() -> None:
    from anonymizer.ingest import _guard_zip_archive

    small = _zip_bytes({"word/document.xml": b"<doc>hello</doc>"})
    _guard_zip_archive(small, "small.docx")


def test_docx_paragraphs_become_lines() -> None:
    docx = pytest.importorskip("docx")
    document = docx.Document()
    document.add_paragraph("Maria said the course was great.")
    document.add_paragraph("")
    document.add_paragraph("Kwame disagreed.")
    buf = io.BytesIO()
    document.save(buf)

    text = read_document(buf.getvalue(), "feedback.docx")
    assert text == (
        "Maria said the course was great.\n\nKwame disagreed."
    )


def test_docx_reaches_the_anonymization_pipeline() -> None:
    docx = pytest.importorskip("docx")
    document = docx.Document()
    document.add_paragraph("e-mail jane.doe@example.org please")
    buf = io.BytesIO()
    document.save(buf)

    from anonymizer.pipeline import AnonymizationPipeline

    pipe = AnonymizationPipeline(spacy_model=None, strict=True)
    out = pipe.anonymize(read_document(buf.getvalue(), "feedback.docx"))
    assert out == "e-mail [EMAIL] please"


def test_xlsx_rows_become_tab_separated_lines() -> None:
    openpyxl = pytest.importorskip("openpyxl")
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.title = "comments"
    sheet.append(["id", "comment"])
    sheet.append([1, "The lecturer was rude."])
    sheet.append([2, None])
    buf = io.BytesIO()
    workbook.save(buf)

    text = read_document(buf.getvalue(), "feedback.xlsx")
    assert text == (
        "id\tcomment\n1\tThe lecturer was rude.\n2\t"
    )


def test_xlsx_skips_fully_empty_rows_and_separates_sheets() -> None:
    openpyxl = pytest.importorskip("openpyxl")
    workbook = openpyxl.Workbook()
    first = workbook.active
    first.title = "a"
    first.append(["alpha comment"])
    second = workbook.create_sheet("b")
    second.append(["beta comment"])
    buf = io.BytesIO()
    workbook.save(buf)

    text = read_document(buf.getvalue(), "two.xlsx")
    assert text == "alpha comment\n\nbeta comment"


def test_xlsx_invalid_member_is_a_value_error() -> None:
    pytest.importorskip("openpyxl")
    not_a_workbook = _zip_bytes({"README.txt": b"hello"})
    with pytest.raises(ValueError, match="could not read the uploaded .xlsx"):
        read_document(not_a_workbook, "fake.xlsx")
