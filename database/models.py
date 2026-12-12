"""Typed dataclass models representing SQLite records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class DocumentRecord:
    """Metadata record for an uploaded college policy PDF."""

    id: int | None
    filename: str
    file_hash: str
    file_path: str
    document_category: str
    total_pages: int
    chunk_count: int
    processing_status: str
    error_message: str | None
    upload_date: str
    updated_at: str


@dataclass
class QueryLogRecord:
    """Persisted record of a student query and multi-agent pipeline output."""

    id: int | None
    question: str
    detected_category: str
    query_summary: str
    search_keywords: list[str]
    proposed_answer: str
    final_answer: str
    answer_source: str
    review_status: str
    citations: list[dict[str, Any]]
    retrieved_evidence: list[dict[str, Any]]
    agent_logs: list[dict[str, Any]]
    conflict_detected: bool
    conflict_details: str
    evidence_available: bool
    escalation_reason: str
    processing_time_ms: int
    created_at: str


@dataclass
class ReviewCaseRecord:
    """Human-in-the-loop review queue item."""

    id: int | None
    query_log_id: int
    original_question: str
    proposed_answer: str
    corrected_answer: str | None
    retrieved_evidence: list[dict[str, Any]]
    citations: list[dict[str, Any]]
    escalation_reason: str
    conflict_details: str
    status: str
    reviewer_comments: str | None
    reviewed_by: str | None
    created_at: str
    reviewed_at: str | None


@dataclass
class ReviewAuditEntry:
    """Immutable audit log entry for reviewer actions."""

    id: int | None
    review_case_id: int
    action: str
    previous_answer: str | None
    new_answer: str | None
    reviewer_comments: str | None
    acted_by: str | None
    acted_at: str
