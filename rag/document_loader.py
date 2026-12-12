"""PDF validation and page-level text extraction using PyMuPDF.

Preserves exact source document names and 1-based page numbers, and guards
against empty, corrupt, encrypted, or oversized/malicious PDFs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pymupdf

MAX_PDF_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB safety cap


class PDFValidationError(ValueError):
    """Raised when an uploaded PDF fails validation or cannot be read."""


@dataclass(frozen=True)
class PageContent:
    """Extracted text for a single PDF page."""

    source_document: str
    page_number: int
    text: str
    total_pages: int


def validate_pdf_bytes(pdf_bytes: bytes, filename: str) -> None:
    """Validate that raw bytes represent a non-empty, readable PDF file."""
    if not filename or not filename.lower().endswith(".pdf"):
        raise PDFValidationError(
            f"Unsupported file '{filename}'. Only .pdf files are accepted."
        )
    if not pdf_bytes:
        raise PDFValidationError(f"Uploaded file '{filename}' is empty (0 bytes).")
    if len(pdf_bytes) > MAX_PDF_SIZE_BYTES:
        raise PDFValidationError(
            f"Uploaded file '{filename}' exceeds the 50 MB size limit."
        )
    if not pdf_bytes.lstrip().startswith(b"%PDF-"):
        raise PDFValidationError(
            f"File '{filename}' does not have a valid PDF header."
        )


def _extract_pages_from_doc(doc: pymupdf.Document, source_document: str) -> list[PageContent]:
    """Extract normalized page text from an opened PyMuPDF Document."""
    if doc.needs_pass:
        raise PDFValidationError(
            f"PDF '{source_document}' is password-protected and cannot be indexed."
        )
    total_pages = len(doc)
    if total_pages == 0:
        raise PDFValidationError(f"PDF '{source_document}' contains 0 pages.")

    pages: list[PageContent] = []
    for page_index in range(total_pages):
        page = doc.load_page(page_index)
        raw_text = page.get_text("text") or ""
        cleaned_text = "\n".join(
            line.rstrip() for line in raw_text.splitlines()
        ).strip()
        if cleaned_text:
            pages.append(
                PageContent(
                    source_document=source_document,
                    page_number=page_index + 1,
                    text=cleaned_text,
                    total_pages=total_pages,
                )
            )

    if not pages:
        raise PDFValidationError(
            f"PDF '{source_document}' contains no extractable text "
            "(it may be a scanned image-only PDF)."
        )
    return pages


def load_pdf_bytes(pdf_bytes: bytes, filename: str) -> list[PageContent]:
    """Validate and extract page-level text from PDF bytes."""
    safe_name = Path(filename).name
    validate_pdf_bytes(pdf_bytes, safe_name)
    try:
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
            return _extract_pages_from_doc(doc, safe_name)
    except PDFValidationError:
        raise
    except Exception as exc:
        raise PDFValidationError(
            f"Failed to read PDF '{safe_name}': {exc}"
        ) from exc


def load_pdf_file(file_path: str | Path) -> list[PageContent]:
    """Validate and extract page-level text from a PDF file on disk."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise PDFValidationError(f"PDF file not found: {path}")
    pdf_bytes = path.read_bytes()
    return load_pdf_bytes(pdf_bytes, path.name)
