"""Chat orchestration service connecting Student UI, CrewAI pipeline, and SQLite."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from agents.crew import MissingAPIKeyError, PolicyHelpdeskCrew
from config import AppConfig
from database.db import DatabaseManager
from database.models import QueryLogRecord, ReviewCaseRecord
from rag.retriever import PolicyRetriever


class ChatService:
    """Processes student questions through the 3-agent RAG pipeline and persists results."""

    def __init__(
        self,
        db: DatabaseManager,
        retriever: PolicyRetriever,
        config: AppConfig | None = None,
        api_key: str | None = None,
    ) -> None:
        self.db = db
        self.retriever = retriever
        self.config = config or AppConfig()
        self.crew = PolicyHelpdeskCrew(
            retriever=retriever,
            config=self.config,
            api_key=api_key,
            upload_dir=self.config.upload_dir,
        )

    def ask_question(self, question: str) -> dict[str, Any]:
        """Run the full multi-agent pipeline and persist logs + review escalations."""
        clean_q = (question or "").strip()
        if not clean_q:
            raise ValueError("Please enter a non-empty policy question.")

        if not AppConfig.has_gemini_api_key() and not self.crew._explicit_api_key:
            raise MissingAPIKeyError(
                "Google Gemini API key is not configured. Add GEMINI_API_KEY in your .env file."
            )

        result = self.crew.run(clean_q)
        q_out = result.query_output
        p_out = result.policy_output
        r_out = result.review_output

        citations_dicts = [c.model_dump() for c in p_out.document_citations]
        now = datetime.now(timezone.utc).isoformat()

        if r_out.status == "APPROVED":
            final_answer = r_out.verified_answer or p_out.proposed_answer
            answer_source = "AI_APPROVED"
            escalation_reason = ""
        else:
            final_answer = (
                "This question could not be automatically approved and has been "
                "escalated for Human Policy Review.\n\n"
                f"**Reason:** {r_out.reason}"
            )
            answer_source = "PENDING_REVIEW"
            escalation_reason = r_out.reason

        query_log_id = self.db.create_query_log(
            QueryLogRecord(
                id=None,
                question=clean_q,
                detected_category=q_out.detected_category,
                query_summary=q_out.query_summary,
                search_keywords=q_out.search_keywords,
                proposed_answer=p_out.proposed_answer,
                final_answer=final_answer,
                answer_source=answer_source,
                review_status=r_out.status,
                citations=citations_dicts,
                retrieved_evidence=p_out.retrieved_evidence,
                agent_logs=result.agent_logs,
                conflict_detected=r_out.conflict_detected,
                conflict_details=r_out.conflict_details,
                evidence_available=p_out.evidence_available,
                escalation_reason=escalation_reason,
                processing_time_ms=result.processing_time_ms,
                created_at=now,
            )
        )

        review_case_id: int | None = None
        if r_out.requires_human_review or r_out.status != "APPROVED":
            review_case_id = self.db.create_review_case(
                ReviewCaseRecord(
                    id=None,
                    query_log_id=query_log_id,
                    original_question=clean_q,
                    proposed_answer=p_out.proposed_answer,
                    corrected_answer=None,
                    retrieved_evidence=p_out.retrieved_evidence,
                    citations=citations_dicts,
                    escalation_reason=escalation_reason or r_out.reason,
                    conflict_details=r_out.conflict_details,
                    status="PENDING",
                    reviewer_comments=None,
                    reviewed_by=None,
                    created_at=now,
                    reviewed_at=None,
                )
            )

        return {
            "query_log_id": query_log_id,
            "review_case_id": review_case_id,
            "question": clean_q,
            "detected_category": q_out.detected_category,
            "query_summary": q_out.query_summary,
            "search_keywords": q_out.search_keywords,
            "proposed_answer": p_out.proposed_answer,
            "final_answer": final_answer,
            "answer_source": answer_source,
            "review_status": r_out.status,
            "reason": r_out.reason,
            "citations": citations_dicts,
            "page_numbers": p_out.page_numbers,
            "retrieved_evidence": p_out.retrieved_evidence,
            "evidence_available": p_out.evidence_available,
            "conflict_detected": r_out.conflict_detected,
            "conflict_details": r_out.conflict_details,
            "agent_logs": result.agent_logs,
            "processing_time_ms": result.processing_time_ms,
        }

    def get_history(self, limit: int = 50) -> list[QueryLogRecord]:
        """Return recent persisted student query logs."""
        return self.db.list_query_logs(limit=limit)
