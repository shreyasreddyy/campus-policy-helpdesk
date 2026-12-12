"""Document ingestion, deduplication, re-indexing, and deletion service."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from config import AppConfig
from database.db import DatabaseManager
from database.models import DocumentRecord
from rag.document_loader import PDFValidationError, load_pdf_bytes
from rag.embeddings import EmbeddingService
from rag.text_splitter import infer_document_category, split_pages_into_chunks
from rag.vector_store import PolicyVectorStore


class DuplicateDocumentError(ValueError):
    """Raised when attempting to upload an already-indexed document."""


@dataclass(frozen=True)
class IngestionResult:
    """Outcome summary of an ingestion or re-index operation."""

    filename: str
    status: str
    total_pages: int
    chunk_count: int
    document_category: str
    message: str


class DocumentService:
    """Coordinates PDF validation, chunking, embedding, ChromaDB, and SQLite."""

    def __init__(
        self,
        db: DatabaseManager,
        vector_store: PolicyVectorStore,
        embedding_service: EmbeddingService,
        config: AppConfig | None = None,
    ) -> None:
        self.db = db
        self.vector_store = vector_store
        self.embedding_service = embedding_service
        self.config = config or AppConfig()
        self.config.upload_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _sha256(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    def list_documents(self) -> list[DocumentRecord]:
        return self.db.list_documents()

    def ingest_pdf_bytes(
        self,
        pdf_bytes: bytes,
        filename: str,
        document_category: str | None = None,
        allow_reindex: bool = False,
    ) -> IngestionResult:
        """Validate, chunk, embed, and persist an uploaded PDF document."""
        safe_name = Path(filename).name
        file_hash = self._sha256(pdf_bytes)

        existing_by_name = self.db.get_document_by_filename(safe_name)
        if existing_by_name and not allow_reindex:
            raise DuplicateDocumentError(
                f"Document '{safe_name}' is already indexed. Use Re-index to update it."
            )

        existing_by_hash = self.db.get_document_by_hash(file_hash)
        if (
            existing_by_hash
            and existing_by_hash.filename != safe_name
            and not allow_reindex
        ):
            raise DuplicateDocumentError(
                f"Identical PDF content already exists under '{existing_by_hash.filename}'."
            )

        now = datetime.now(timezone.utc).isoformat()
        target_path = self.config.upload_dir / safe_name

        try:
            pages = load_pdf_bytes(pdf_bytes, safe_name)
        except PDFValidationError as exc:
            # Record failed attempt only if not already indexed
            if not existing_by_name:
                self.db.upsert_document(
                    DocumentRecord(
                        id=None,
                        filename=safe_name,
                        file_hash=file_hash,
                        file_path=str(target_path),
                        document_category=document_category or "general",
                        total_pages=0,
                        chunk_count=0,
                        processing_status="FAILED",
                        error_message=str(exc),
                        upload_date=now,
                        updated_at=now,
                    )
                )
            raise

        resolved_category = document_category or infer_document_category(
            safe_name, pages[0].text
        )

        # Save original PDF bytes for citation/page audit
        target_path.write_bytes(pdf_bytes)

        chunks = split_pages_into_chunks(
            pages=pages,
            document_category=resolved_category,
            upload_date=existing_by_name.upload_date if existing_by_name else now,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )

        # Remove previous vectors before indexing if re-indexing
        if existing_by_name or self.vector_store.has_document(safe_name):
            self.vector_store.delete_document(safe_name)

        embeddings = self.embedding_service.embed_texts([c.text for c in chunks])
        indexed_count = self.vector_store.add_chunks(chunks, embeddings)

        status = "REINDEXED" if existing_by_name else "INDEXED"
        self.db.upsert_document(
            DocumentRecord(
                id=existing_by_name.id if existing_by_name else None,
                filename=safe_name,
                file_hash=file_hash,
                file_path=str(target_path),
                document_category=resolved_category,
                total_pages=pages[0].total_pages,
                chunk_count=indexed_count,
                processing_status=status,
                error_message=None,
                upload_date=existing_by_name.upload_date if existing_by_name else now,
                updated_at=now,
            )
        )

        return IngestionResult(
            filename=safe_name,
            status=status,
            total_pages=pages[0].total_pages,
            chunk_count=indexed_count,
            document_category=resolved_category,
            message=f"{safe_name} ({pages[0].total_pages} pages, {indexed_count} chunks) {status.lower()}.",
        )

    def ingest_pdf_file(
        self,
        file_path: str | Path,
        document_category: str | None = None,
        allow_reindex: bool = False,
    ) -> IngestionResult:
        """Read a PDF file from disk and ingest it."""
        path = Path(file_path)
        if not path.exists():
            raise PDFValidationError(f"File not found: {path}")
        return self.ingest_pdf_bytes(
            pdf_bytes=path.read_bytes(),
            filename=path.name,
            document_category=document_category,
            allow_reindex=allow_reindex,
        )

    def reindex_document(self, filename: str) -> IngestionResult:
        """Re-index an existing uploaded document from disk."""
        doc = self.db.get_document_by_filename(filename)
        if not doc:
            raise FileNotFoundError(f"Document '{filename}' is not registered.")
        pdf_path = Path(doc.file_path)
        if not pdf_path.exists():
            raise FileNotFoundError(
                f"Stored PDF file for '{filename}' is missing at {pdf_path}."
            )
        return self.ingest_pdf_bytes(
            pdf_bytes=pdf_path.read_bytes(),
            filename=doc.filename,
            document_category=doc.document_category,
            allow_reindex=True,
        )

    def delete_document(self, filename: str) -> tuple[bool, int]:
        """Delete document from ChromaDB, SQLite, and local upload directory."""
        deleted_vectors = self.vector_store.delete_document(filename)
        doc = self.db.get_document_by_filename(filename)
        if doc:
            pdf_path = Path(doc.file_path)
            if pdf_path.exists():
                pdf_path.unlink()
        deleted_db = self.db.delete_document(filename)
        return deleted_db, deleted_vectors
