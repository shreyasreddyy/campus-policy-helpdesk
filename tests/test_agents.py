"""End-to-end multi-agent pipeline tests (TESTS 1, 2, 3, 4) with real RAG + SQLite."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agents.crew import MissingAPIKeyError
from agents.schemas import (
    CitationEntry,
    PolicyResearchOutput,
    QueryClassificationOutput,
    VerificationReviewOutput,
)
from config import AppConfig
from database.db import DatabaseManager
from rag.embeddings import EmbeddingService
from rag.retriever import PolicyRetriever
from rag.vector_store import PolicyVectorStore
from services.analytics_service import AnalyticsService
from services.chat_service import ChatService
from services.document_service import DocumentService

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_documents"


def _build_env(tmp_path: Path, api_key: str | None = "test-key"):
    cfg = AppConfig(
        chroma_persist_dir=tmp_path / "chroma",
        sqlite_db_path=tmp_path / "helpdesk.db",
        upload_dir=tmp_path / "uploads",
    )
    cfg.ensure_directories()
    db = DatabaseManager(cfg.sqlite_db_path)
    emb = EmbeddingService(cfg.embedding_model)
    vs = PolicyVectorStore(cfg.chroma_persist_dir)
    retriever = PolicyRetriever(vs, emb, top_k=8, min_similarity=0.25)
    doc_service = DocumentService(db, vs, emb, cfg)
    chat_service = ChatService(db, retriever, cfg, api_key=api_key)
    analytics = AnalyticsService(db, vs)
    return cfg, db, vs, retriever, doc_service, chat_service, analytics


def test_missing_api_key_raises_clear_error(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    _, _, _, _, _, chat_service, _ = _build_env(tmp_path, api_key=None)
    with pytest.raises(MissingAPIKeyError):
        chat_service.ask_question("What is the minimum attendance requirement?")


def test_1_2_3_pipeline_handoffs_and_persistence(tmp_path: Path):
    """Covers TEST 1 (Attendance), TEST 2 (Examination), and TEST 3 (Missing Evidence)."""
    _, db, vs, _, doc_service, chat_service, analytics = _build_env(tmp_path, api_key="test-key")
    for fname in ("attendance_policy.pdf", "examination_rules.pdf", "library_policy.pdf"):
        doc_service.ingest_pdf_file(SAMPLE_DIR / fname)

    # Simulated Crew.kickoff boundary returning structured Pydantic outputs per stage
    def fake_kickoff(self):
        agent_role = self.agents[0].role
        task_desc = self.tasks[0].description

        if "Query Classifier" in agent_role:
            if "Student Question: What is the minimum attendance" in task_desc:
                return SimpleNamespace(
                    pydantic=QueryClassificationOutput(
                        original_question="What is the minimum attendance requirement?",
                        detected_category="attendance",
                        query_summary="Minimum aggregate attendance percentage required.",
                        search_keywords=["attendance", "minimum", "75%", "semester"],
                    )
                )
            if "Student Question: What happens if a student misses an internal assessment" in task_desc:
                return SimpleNamespace(
                    pydantic=QueryClassificationOutput(
                        original_question="What happens if a student misses an internal assessment?",
                        detected_category="examination",
                        query_summary="Rules and make-up procedure for missed internal assessment.",
                        search_keywords=["missed", "internal assessment", "make-up", "48 hours"],
                    )
                )
            return SimpleNamespace(
                pydantic=QueryClassificationOutput(
                    original_question="What is the procedure for international student hostel refunds?",
                    detected_category="fees",
                    query_summary="Refund rules for international student hostel fees.",
                    search_keywords=["international", "hostel", "refund", "withdrawal"],
                )
            )

        if "Policy Research Specialist" in agent_role:
            if '"detected_category": "examination"' in task_desc:
                return SimpleNamespace(
                    pydantic=PolicyResearchOutput(
                        proposed_answer=(
                            "If a student misses an internal assessment due to a verifiable medical "
                            "emergency or approved representation, they must submit a Re-Test Request "
                            "within 48 hours, and one Make-Up Internal Assessment is held within 10 "
                            "working days [Source: examination_rules.pdf, Page 1]."
                        ),
                        document_citations=[
                            CitationEntry(
                                source_document="examination_rules.pdf",
                                page_number=1,
                                citation="[Source: examination_rules.pdf, Page 1]",
                            )
                        ],
                        page_numbers=[1],
                        confidence_assessment="high",
                        evidence_available=True,
                    )
                )
            return SimpleNamespace(
                pydantic=PolicyResearchOutput(
                    proposed_answer=(
                        "Students must maintain a minimum attendance of 75% in aggregate "
                        "across lectures, tutorials, and laboratory sessions "
                        "[Source: attendance_policy.pdf, Page 1]."
                    ),
                    document_citations=[
                        CitationEntry(
                            source_document="attendance_policy.pdf",
                            page_number=1,
                            citation="[Source: attendance_policy.pdf, Page 1]",
                        )
                    ],
                    page_numbers=[1],
                    confidence_assessment="high",
                    evidence_available=True,
                )
            )

        # Review Agent
        return SimpleNamespace(
            pydantic=VerificationReviewOutput(
                status="APPROVED",
                verified_answer="",
                reason="All claims verified against retrieved PDF chunks.",
                citation_check_passed=True,
                requires_human_review=False,
            )
        )

    with patch("agents.crew.Crew.kickoff", new=fake_kickoff):
        # TEST 1: Normal attendance question
        res1 = chat_service.ask_question("What is the minimum attendance requirement?")
        assert res1["review_status"] == "APPROVED"
        assert res1["answer_source"] == "AI_APPROVED"
        assert "75%" in res1["final_answer"]
        assert any(c["source_document"] == "attendance_policy.pdf" for c in res1["citations"])

        # TEST 2: Missed internal assessment question
        res2 = chat_service.ask_question("What happens if a student misses an internal assessment?")
        assert res2["review_status"] == "APPROVED"
        assert any(
            c["source_document"] == "examination_rules.pdf" and c["page_number"] == 1
            for c in res2["citations"]
        )

        # TEST 3: Missing evidence (raise similarity threshold temporarily to simulate unindexed policy domain)
        chat_service.retriever.min_similarity = 0.65
        res3 = chat_service.ask_question(
            "What is the procedure for international student hostel refunds?"
        )
        assert res3["evidence_available"] is False
        assert res3["review_status"] == "ESCALATED"
        assert res3["review_case_id"] is not None

    # Analytics reflects actual SQLite & ChromaDB state
    metrics = analytics.get_dashboard_metrics()
    assert metrics["total_questions"] == 3
    assert metrics["approved_answers"] == 2
    assert metrics["escalated_questions"] == 1
    assert metrics["total_uploaded_documents"] == 3
    assert metrics["total_indexed_chunks"] == vs.count()
    assert len(db.list_review_cases(status="PENDING")) == 1
