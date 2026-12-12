"""Tests for PDF ingestion, chunking metadata, ChromaDB persistence, and RAG retrieval."""

from __future__ import annotations

from pathlib import Path

import pytest

from config import AppConfig
from database.db import DatabaseManager
from rag.document_loader import PDFValidationError, load_pdf_bytes, load_pdf_file
from rag.embeddings import EmbeddingService
from rag.retriever import PolicyRetriever
from rag.text_splitter import split_pages_into_chunks
from rag.vector_store import PolicyVectorStore
from services.document_service import DocumentService, DuplicateDocumentError

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_documents"


@pytest.fixture
def rag_env(tmp_path: Path):
    cfg = AppConfig(
        chroma_persist_dir=tmp_path / "chroma",
        sqlite_db_path=tmp_path / "test.db",
        upload_dir=tmp_path / "uploads",
    )
    cfg.ensure_directories()
    db = DatabaseManager(cfg.sqlite_db_path)
    emb = EmbeddingService(cfg.embedding_model)
    vs = PolicyVectorStore(cfg.chroma_persist_dir)
    retriever = PolicyRetriever(vs, emb, top_k=6, min_similarity=0.25)
    doc_service = DocumentService(db, vs, emb, cfg)
    return cfg, db, vs, retriever, doc_service


def test_pdf_validation_rejects_empty_and_corrupt_files():
    with pytest.raises(PDFValidationError):
        load_pdf_bytes(b"", "empty.pdf")
    with pytest.raises(PDFValidationError):
        load_pdf_bytes(b"not a pdf", "corrupt.pdf")
    with pytest.raises(PDFValidationError):
        load_pdf_bytes(b"%PDF-1.4...", "notes.txt")


def test_chunk_metadata_preservation():
    pages = load_pdf_file(SAMPLE_DIR / "attendance_policy.pdf")
    assert len(pages) == 2
    chunks = split_pages_into_chunks(pages, chunk_size=800, chunk_overlap=150)
    assert len(chunks) >= 2
    for chunk in chunks:
        meta = chunk.to_metadata()
        assert meta["source_document"] == "attendance_policy.pdf"
        assert meta["page_number"] in (1, 2)
        assert meta["chunk_id"].startswith("attendance_policy_pdf_p")
        assert meta["document_category"] == "attendance"
        assert meta["upload_date"]


def test_ingestion_deduplication_and_deletion(rag_env):
    _, db, vs, retriever, doc_service = rag_env
    res = doc_service.ingest_pdf_file(SAMPLE_DIR / "attendance_policy.pdf")
    assert res.status == "INDEXED"
    assert res.chunk_count > 0
    assert vs.count() == res.chunk_count

    # Prevent duplicate indexing of the same document
    with pytest.raises(DuplicateDocumentError):
        doc_service.ingest_pdf_file(SAMPLE_DIR / "attendance_policy.pdf")

    # Retrieval returns attendance_policy.pdf with page citation
    hits = retriever.retrieve("What is the minimum attendance requirement?")
    assert hits
    assert hits[0].source_document == "attendance_policy.pdf"
    assert "[Source: attendance_policy.pdf, Page" in hits[0].citation

    # Delete removes both SQLite record and ChromaDB vectors
    deleted_db, deleted_vecs = doc_service.delete_document("attendance_policy.pdf")
    assert deleted_db is True
    assert deleted_vecs == res.chunk_count
    assert vs.count() == 0
    assert db.list_documents() == []


def test_missing_evidence_retrieval_returns_empty_for_unrelated_topic(rag_env):
    _, _, _, retriever, doc_service = rag_env
    doc_service.ingest_pdf_file(SAMPLE_DIR / "library_policy.pdf")

    # With a strict relevance threshold on an unrelated topic, no passage qualifies
    hits = retriever.retrieve(
        "What is the procedure for international student hostel refunds?",
        min_similarity=0.45,
    )
    assert hits == []
