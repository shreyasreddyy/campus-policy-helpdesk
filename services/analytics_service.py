"""Analytics aggregation service computed strictly from SQLite & ChromaDB."""

from __future__ import annotations

from collections import Counter
from typing import Any

from database.db import DatabaseManager
from rag.vector_store import PolicyVectorStore


class AnalyticsService:
    """Aggregates live operational metrics from persistent SQLite and ChromaDB state."""

    def __init__(
        self,
        db: DatabaseManager,
        vector_store: PolicyVectorStore,
    ) -> None:
        self.db = db
        self.vector_store = vector_store

    def get_dashboard_metrics(self) -> dict[str, Any]:
        """Compute live metrics across queries, reviews, documents, and agents."""
        logs = self.db.list_query_logs(limit=1000)
        docs = self.db.list_documents()
        review_cases = self.db.list_review_cases()

        total_questions = len(logs)
        approved_answers = sum(1 for q in logs if q.review_status == "APPROVED")
        ai_approved_answers = sum(1 for q in logs if q.answer_source == "AI_APPROVED")
        human_verified_answers = sum(
            1
            for q in logs
            if q.answer_source in ("HUMAN_APPROVED", "HUMAN_CORRECTED")
        )
        escalated_questions = sum(
            1 for c in review_cases if c.status == "PENDING"
        )
        total_escalated_ever = len(review_cases)
        rejected_answers = sum(
            1 for q in logs if q.review_status == "REJECTED"
        )
        conflicts_detected = sum(1 for q in logs if q.conflict_detected)

        indexed_docs = [d for d in docs if d.processing_status in ("INDEXED", "REINDEXED")]
        total_uploaded_documents = len(indexed_docs)
        total_indexed_chunks = self.vector_store.count()

        category_counts = Counter(q.detected_category for q in logs)
        status_counts = Counter(q.review_status for q in logs)

        # Aggregate per-agent execution stats from persisted agent_logs
        agent_durations: dict[str, list[int]] = {}
        agent_runs: Counter[str] = Counter()
        for q in logs:
            for entry in q.agent_logs:
                name = str(entry.get("agent", "Unknown Agent"))
                dur = int(entry.get("duration_ms", 0))
                agent_runs[name] += 1
                agent_durations.setdefault(name, []).append(dur)

        agent_stats = []
        for name, count in agent_runs.items():
            durs = agent_durations.get(name, [0])
            avg_ms = round(sum(durs) / max(1, len(durs)), 1)
            agent_stats.append(
                {
                    "agent": name,
                    "executions": count,
                    "avg_duration_ms": avg_ms,
                    "total_duration_ms": sum(durs),
                }
            )

        avg_pipeline_ms = (
            round(sum(q.processing_time_ms for q in logs) / total_questions, 1)
            if total_questions
            else 0.0
        )

        return {
            "total_questions": total_questions,
            "approved_answers": approved_answers,
            "ai_approved_answers": ai_approved_answers,
            "human_verified_answers": human_verified_answers,
            "escalated_questions": escalated_questions,
            "total_escalated_ever": total_escalated_ever,
            "rejected_answers": rejected_answers,
            "conflicts_detected": conflicts_detected,
            "total_uploaded_documents": total_uploaded_documents,
            "total_indexed_chunks": total_indexed_chunks,
            "avg_pipeline_ms": avg_pipeline_ms,
            "category_breakdown": dict(category_counts),
            "status_breakdown": dict(status_counts),
            "agent_stats": agent_stats,
        }
