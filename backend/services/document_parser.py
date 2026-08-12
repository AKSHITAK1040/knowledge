"""Document extraction for PDF, DOCX, and TXT uploads."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ParsedPage:
    page_number: int
    text: str


def parse_document(filename: str, content: bytes) -> list[ParsedPage]:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        return _parse_pdf(content)
    if suffix == ".docx":
        return _parse_docx(content)
    if suffix in {".txt", ".md"}:
        return _parse_text(content)
    raise ValueError("Only PDF, DOCX, TXT, and MD files are supported.")


def _parse_pdf(content: bytes) -> list[ParsedPage]:
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise RuntimeError("PyMuPDF is required to parse PDF files.") from exc

    pages: list[ParsedPage] = []
    with fitz.open(stream=content, filetype="pdf") as document:
        for index, page in enumerate(document, start=1):
            pages.append(ParsedPage(page_number=index, text=page.get_text("text")))
    return pages


def _parse_text(content: bytes) -> list[ParsedPage]:
    text = content.decode("utf-8", errors="replace")
    return [ParsedPage(page_number=1, text=text)]


def _parse_docx(content: bytes) -> list[ParsedPage]:
    try:
        from docx import Document
    except ImportError as exc:
        raise RuntimeError("python-docx is required to parse DOCX files.") from exc

    from io import BytesIO

    document = Document(BytesIO(content))
    blocks = [paragraph.text.strip() for paragraph in document.paragraphs if paragraph.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                blocks.append(" | ".join(cells))
    return [ParsedPage(page_number=1, text="\n".join(blocks))]
