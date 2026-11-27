from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

# SECURITY: These limits are checked before any member is read. Real, highly
# compressible Office parts stay far below the ratio limit.  They use the
# sizes the archive declares; a member that understates its size cannot
# expand past it, because zipfile stops each member's output at its declared
# file_size (tests/test_ingest.py checks this).
_MAX_ARCHIVE_UNCOMPRESSED_BYTES = 512 * 1024 * 1024

_MAX_ARCHIVE_COMPRESSION_RATIO = 100

_INNER_BREAKS = re.compile(r"\r\n|[\r\n\v\f\u2028\u2029]")

SUPPORTED_SUFFIXES = (".txt", ".docx", ".xlsx")


def read_document(data: bytes | bytearray, filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix == ".txt":
        return data.decode("utf-8")
    if suffix == ".docx":
        return _docx_text(bytes(data), filename)
    if suffix == ".xlsx":
        return _xlsx_text(bytes(data), filename)
    raise ValueError(
        f"unsupported file type '{suffix or filename}': "
        f"upload one of {', '.join(SUPPORTED_SUFFIXES)}"
    )


def read_document_file(path: str | Path) -> str:
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"file not found: {p}")
    return read_document(p.read_bytes(), p.name)


def _guard_zip_archive(data: bytes, filename: str) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            infos = zf.infolist()
    except zipfile.BadZipFile as exc:
        raise ValueError(
            f"'{filename}' is not a valid .xlsx/.docx document"
        ) from exc

    total_uncompressed = sum(info.file_size for info in infos)
    total_compressed = sum(info.compress_size for info in infos)
    if total_uncompressed > _MAX_ARCHIVE_UNCOMPRESSED_BYTES:
        raise ValueError(
            "the uploaded document is too large to process once decompressed"
        )
    if total_compressed > 0:
        ratio = total_uncompressed / total_compressed
        if ratio > _MAX_ARCHIVE_COMPRESSION_RATIO:
            raise ValueError(
                "the uploaded document has an unsafe compression ratio "
                "and was rejected"
            )


def _docx_text(data: bytes, filename: str) -> str:
    # SECURITY: Guard before touching a parser. The zip-bomb check is pure stdlib
    # and must reject hostile archives identically whether or not python-docx
    # is installed.
    _guard_zip_archive(data, filename)
    try:
        import docx
        from docx.opc.exceptions import PackageNotFoundError
    except ModuleNotFoundError as exc:  # pragma: no cover - dependency guard
        raise ValueError(
            "reading .docx files requires the 'python-docx' package "
            "(install the 'export' extra)"
        ) from exc
    try:
        document = docx.Document(io.BytesIO(data))
        return "\n".join(
            _INNER_BREAKS.sub(" ", paragraph.text) for paragraph in document.paragraphs
        )
    except (PackageNotFoundError, zipfile.BadZipFile, KeyError, OSError) as exc:
        raise ValueError("could not read the uploaded .docx file") from exc


def _xlsx_text(data: bytes, filename: str) -> str:
    _guard_zip_archive(data, filename)
    try:
        import openpyxl
        from openpyxl.utils.exceptions import InvalidFileException
    except ModuleNotFoundError as exc:  # pragma: no cover - dependency guard
        raise ValueError(
            "reading .xlsx files requires the 'openpyxl' package "
            "(install the 'export' extra)"
        ) from exc
    try:
        workbook = openpyxl.load_workbook(
            io.BytesIO(data), read_only=True, data_only=True
        )
    except (InvalidFileException, zipfile.BadZipFile, KeyError, OSError) as exc:
        raise ValueError("could not read the uploaded .xlsx file") from exc
    try:
        lines: list[str] = []
        for sheet_index, worksheet in enumerate(workbook.worksheets):
            if sheet_index > 0:
                lines.append("")
            for row in worksheet.iter_rows(values_only=True):
                cells = [
                    "" if cell is None else _INNER_BREAKS.sub(" ", str(cell))
                    for cell in row
                ]
                if any(cell.strip() for cell in cells):
                    lines.append("\t".join(cells))
        return "\n".join(lines)
    finally:
        workbook.close()
