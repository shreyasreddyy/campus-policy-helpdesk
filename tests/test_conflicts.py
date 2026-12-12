"""Tests for cross-document conflict detection (TEST 4)."""

from __future__ import annotations

from pathlib import Path

from agents.crew import enforce_compliance_gate
from agents.schemas import CitationEntry, PolicyResearchOutput, VerificationReviewOutput
from agents.verification import detect_policy_conflicts, verify_citations_and_grounding
from config import AppConfig
from database.db import DatabaseManager
from rag.embeddings import EmbeddingService
from rag.retriever import PolicyRetriever
from rag.vector_store import PolicyVectorStore
from services.document_service import DocumentService

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_documents"


def test_4_conflicting_attendance_circulars_detected_and_escalated(tmp_path: Path):
    """TEST 4: Retrieve both conflicting circulars (75% vs 85%), detect conflict, escalate."""
    cfg = AppConfig(
        chroma_persist_dir=tmp_path / "chroma",
        sqlite_db_path=tmp_path / "conflict.db",
        upload_dir=tmp_path / "uploads",
    )
    cfg.ensure_directories()
    db = DatabaseManager(cfg.sqlite_db_path)
    emb = EmbeddingService(cfg.embedding_model)
    vs = PolicyVectorStore(cfg.chroma_persist_dir)
    retriever = PolicyRetriever(vs, emb, top_k=8, min_similarity=0.25)
    doc_service = DocumentService(db, vs, emb, cfg)

    doc_service.ingest_pdf_file(SAMPLE_DIR / "circular_attendance_update_a.pdf")
    doc_service.ingest_pdf_file(SAMPLE_DIR / "circular_attendance_update_b.pdf")

    question = "What is the minimum attendance requirement when two circulars disagree?"
    passages = retriever.retrieve(question, keywords=["attendance", "minimum", "circular"])

    sources = {p.source_document for p in passages}
    assert "circular_attendance_update_a.pdf" in sources
    assert "circular_attendance_update_b.pdf" in sources

    passages_dicts = [
        {
            "source_document": p.source_document,
            "page_number": p.page_number,
            "text": p.text,
            "citation": p.citation,
        }
        for p in passages
    ]
    conflict_res = detect_policy_conflicts(passages_dicts, question=question)
    assert conflict_res.conflict_detected is True
    assert "75" in conflict_res.conflict_details
    assert "85" in conflict_res.conflict_details

    policy_output = PolicyResearchOutput(
        proposed_answer=(
            "Circular A states the minimum attendance requirement is 75% "
            "[Source: circular_attendance_update_a.pdf, Page 1], whereas Circular B "
            "states 85% [Source: circular_attendance_update_b.pdf, Page 1]."
        ),
        retrieved_evidence=passages_dicts,
        document_citations=[
            CitationEntry(
                source_document="circular_attendance_update_a.pdf",
                page_number=1,
                citation="[Source: circular_attendance_update_a.pdf, Page 1]",
            ),
            CitationEntry(
                source_document="circular_attendance_update_b.pdf",
                page_number=1,
                citation="[Source: circular_attendance_update_b.pdf, Page 1]",
            ),
        ],
        page_numbers=[1],
        confidence_assessment="medium",
        evidence_available=True,
        conflicting_information=conflict_res.conflict_details,
    )
    citation_check = verify_citations_and_grounding(
        policy_output.proposed_answer,
        passages_dicts,
        upload_dir=cfg.upload_dir,
    )
    llm_review = VerificationReviewOutput(
        status="APPROVED",
        verified_answer=policy_output.proposed_answer,
        reason="Cited both",
        citation_check_passed=True,
        requires_human_review=False,
    )
    final_review = enforce_compliance_gate(
        policy_output, llm_review, citation_check, conflict_res
    )
    assert final_review.status == "ESCALATED"
    assert final_review.conflict_detected is True
    assert final_review.requires_human_review is True
