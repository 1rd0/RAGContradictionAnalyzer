from __future__ import annotations

from io import BytesIO
from pathlib import Path

from fastapi import UploadFile


_TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".csv",
    ".json",
    ".yaml",
    ".yml",
    ".xml",
    ".html",
    ".log",
    ".rst",
}

_TEXT_ENCODINGS = (
    "utf-8-sig",
    "utf-8",
    "utf-16",
    "utf-16-le",
    "utf-16-be",
    "cp1251",
    "windows-1251",
    "koi8-r",
    "iso-8859-1",
    "latin-1",
)


def _decode_text(raw: bytes) -> str:
    for encoding in _TEXT_ENCODINGS:
        try:
            decoded = raw.decode(encoding)
            if "\x00" in decoded:
                continue
            return decoded
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _extract_pdf(raw: bytes) -> str:
    try:
        from pypdf import PdfReader
    except Exception:
        return ""

    try:
        reader = PdfReader(BytesIO(raw))
    except Exception:
        return ""

    pages: list[str] = []
    for page in reader.pages:
        try:
            text = (page.extract_text() or "").strip()
        except Exception:
            text = ""
        if text:
            pages.append(text)
    return "\n\n".join(pages)


def _extract_docx(raw: bytes) -> str:
    try:
        from docx import Document
    except Exception:
        return ""

    try:
        document = Document(BytesIO(raw))
    except Exception:
        return ""

    chunks: list[str] = []

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text:
            chunks.append(text)

    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                chunks.append(" | ".join(cells))

    return "\n".join(chunks)


def _detect_parser_by_name(name: str, content_type: str = "") -> str:
    ext = Path(name.strip()).suffix.lower()
    content_type = content_type.lower()

    if ext == ".pdf" or "pdf" in content_type:
        return "pdf"
    if ext == ".docx" or "wordprocessingml.document" in content_type:
        return "docx"
    if ext in _TEXT_EXTENSIONS:
        return "text"

    # Unknown extension: treat as text first, this gives better UX for plain files.
    return "text"


def _detect_parser(file: UploadFile) -> str:
    return _detect_parser_by_name(file.filename or "", file.content_type or "")


def _extract_from_raw(raw: bytes, parser: str) -> str:
    if not raw:
        return ""
    if parser == "pdf":
        return _extract_pdf(raw)
    if parser == "docx":
        return _extract_docx(raw)
    return _decode_text(raw)


async def extract_text_from_upload(file: UploadFile) -> str:
    """Extract text from uploaded file (TXT/MD/PDF/DOCX with encoding fallback)."""
    raw = await file.read()
    parser = _detect_parser(file)
    return _extract_from_raw(raw, parser)


def extract_text_from_path(path: str | Path) -> str:
    """Extract text from a local file path (TXT/MD/PDF/DOCX with encoding fallback)."""
    file_path = Path(path)
    if not file_path.exists() or not file_path.is_file():
        return ""

    try:
        raw = file_path.read_bytes()
    except Exception:
        return ""

    parser = _detect_parser_by_name(file_path.name)
    return _extract_from_raw(raw, parser)
