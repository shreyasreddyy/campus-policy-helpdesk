"""Text splitting with metadata preservation for college policy documents."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone

from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.document_loader import PageContent


@dataclass(frozen=True)
class DocumentChunk:
    """A single text chunk with full citation and provenance metadata."""

    chunk_id: str
    text: str
    source_document: str
    page_number: int
    document_category: str
    upload_date: str

    def to_metadata(self) -> dict[str, str | int]:
        """Return ChromaDB-compatible metadata dictionary."""
        return {
            "source_document": self.source_document,
            "page_number": self.page_number,
            "chunk_id": self.chunk_id,
            "document_category": self.document_category,
            "upload_date": self.upload_date,
        }


def _slugify(name: str) -> str:
    """Convert filename into a deterministic ASCII identifier prefix."""
    return re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower() or "doc"


def infer_document_category(filename: str, sample_text: str = "") -> str:
    """Infer a policy category from filename and initial document text."""
    combined = f"{filename} {sample_text[:500]}".lower()
    if any(k in combined for k in ("attendance", "absent", "detention", "condonation")):
        return "attendance"
    if any(k in combined for k in ("exam", "examination", "assessment", "grading", "revaluation")):
        return "examination"
    if any(k in combined for k in ("library", "borrowing", "book", "overdue", "journal")):
        return "library"
    if any(k in combined for k in ("scholarship", "stipend", "merit", "financial aid", "fellowship")):
        return "scholarship"
    if any(k in combined for k in ("fee", "tuition", "refund", "hostel fee", "payment")):
        return "fees"
    return "general"


def split_pages_into_chunks(
    pages: list[PageContent],
    document_category: str | None = None,
    upload_date: str | None = None,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[DocumentChunk]:
    """Split extracted PDF pages into overlapping chunks while preserving page numbers."""
    if not pages:
        return []

    timestamp = upload_date or datetime.now(timezone.utc).isoformat()
    category = (
        document_category
        or infer_document_category(pages[0].source_document, pages[0].text)
    )
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    chunks: list[DocumentChunk] = []
    for page in pages:
        doc_slug = _slugify(page.source_document)
        split_texts = splitter.split_text(page.text)
        for idx, text in enumerate(split_texts):
            clean = text.strip()
            if not clean:
                continue
            chunk_id = f"{doc_slug}_p{page.page_number}_c{idx + 1}"
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    text=clean,
                    source_document=page.source_document,
                    page_number=page.page_number,
                    document_category=category,
                    upload_date=timestamp,
                )
            )
    return chunks
