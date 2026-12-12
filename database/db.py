"""SQLite persistence layer for documents, query logs, and human reviews."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from database.models import (
    DocumentRecord,
    QueryLogRecord,
    ReviewAuditEntry,
    ReviewCaseRecord,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class DatabaseManager:
    """Thread-safe SQLite manager with schema initialization and CRUD helpers."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT UNIQUE NOT NULL,
                    file_hash TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    document_category TEXT NOT NULL,
                    total_pages INTEGER NOT NULL DEFAULT 0,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    processing_status TEXT NOT NULL,
                    error_message TEXT,
                    upload_date TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS query_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    question TEXT NOT NULL,
                    detected_category TEXT NOT NULL,
                    query_summary TEXT,
                    search_keywords TEXT NOT NULL DEFAULT '[]',
                    proposed_answer TEXT,
                    final_answer TEXT,
                    answer_source TEXT NOT NULL,
                    review_status TEXT NOT NULL,
                    citations_json TEXT NOT NULL DEFAULT '[]',
                    retrieved_evidence_json TEXT NOT NULL DEFAULT '[]',
                    agent_logs_json TEXT NOT NULL DEFAULT '[]',
                    conflict_detected INTEGER NOT NULL DEFAULT 0,
                    conflict_details TEXT DEFAULT '',
                    evidence_available INTEGER NOT NULL DEFAULT 1,
                    escalation_reason TEXT DEFAULT '',
                    processing_time_ms INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS review_cases (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_log_id INTEGER NOT NULL,
                    original_question TEXT NOT NULL,
                    proposed_answer TEXT NOT NULL,
                    corrected_answer TEXT,
                    retrieved_evidence_json TEXT NOT NULL DEFAULT '[]',
                    citations_json TEXT NOT NULL DEFAULT '[]',
                    escalation_reason TEXT NOT NULL,
                    conflict_details TEXT DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    reviewer_comments TEXT,
                    reviewed_by TEXT,
                    created_at TEXT NOT NULL,
                    reviewed_at TEXT,
                    FOREIGN KEY (query_log_id) REFERENCES query_logs(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS review_audit_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    review_case_id INTEGER NOT NULL,
                    action TEXT NOT NULL,
                    previous_answer TEXT,
                    new_answer TEXT,
                    reviewer_comments TEXT,
                    acted_by TEXT,
                    acted_at TEXT NOT NULL,
                    FOREIGN KEY (review_case_id) REFERENCES review_cases(id) ON DELETE CASCADE
                );
                """
            )

    # ------------------------------------------------------------------
    # Document Operations
    # ------------------------------------------------------------------
    def get_document_by_filename(self, filename: str) -> DocumentRecord | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE filename = ?", (filename,)
            ).fetchone()
            return self._row_to_document(row) if row else None

    def get_document_by_hash(self, file_hash: str) -> DocumentRecord | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE file_hash = ?", (file_hash,)
            ).fetchone()
            return self._row_to_document(row) if row else None

    def list_documents(self) -> list[DocumentRecord]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM documents ORDER BY upload_date DESC, id DESC"
            ).fetchall()
            return [self._row_to_document(r) for r in rows]

    def upsert_document(self, doc: DocumentRecord) -> int:
        now = _utc_now()
        with self._connection() as conn:
            existing = conn.execute(
                "SELECT id FROM documents WHERE filename = ?", (doc.filename,)
            ).fetchone()
            if existing:
                conn.execute(
                    """
                    UPDATE documents
                    SET file_hash = ?, file_path = ?, document_category = ?,
                        total_pages = ?, chunk_count = ?, processing_status = ?,
                        error_message = ?, updated_at = ?
                    WHERE filename = ?
                    """,
                    (
                        doc.file_hash,
                        doc.file_path,
                        doc.document_category,
                        doc.total_pages,
                        doc.chunk_count,
                        doc.processing_status,
                        doc.error_message,
                        now,
                        doc.filename,
                    ),
                )
                return int(existing["id"])
            cur = conn.execute(
                """
                INSERT INTO documents (
                    filename, file_hash, file_path, document_category,
                    total_pages, chunk_count, processing_status, error_message,
                    upload_date, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc.filename,
                    doc.file_hash,
                    doc.file_path,
                    doc.document_category,
                    doc.total_pages,
                    doc.chunk_count,
                    doc.processing_status,
                    doc.error_message,
                    doc.upload_date or now,
                    now,
                ),
            )
            return int(cur.lastrowid)

    def delete_document(self, filename: str) -> bool:
        with self._connection() as conn:
            cur = conn.execute(
                "DELETE FROM documents WHERE filename = ?", (filename,)
            )
            return cur.rowcount > 0

    @staticmethod
    def _row_to_document(row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(
            id=int(row["id"]),
            filename=str(row["filename"]),
            file_hash=str(row["file_hash"]),
            file_path=str(row["file_path"]),
            document_category=str(row["document_category"]),
            total_pages=int(row["total_pages"]),
            chunk_count=int(row["chunk_count"]),
            processing_status=str(row["processing_status"]),
            error_message=row["error_message"],
            upload_date=str(row["upload_date"]),
            updated_at=str(row["updated_at"]),
        )

    # ------------------------------------------------------------------
    # Query Log Operations
    # ------------------------------------------------------------------
    def create_query_log(self, log: QueryLogRecord) -> int:
        now = log.created_at or _utc_now()
        with self._connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO query_logs (
                    question, detected_category, query_summary, search_keywords,
                    proposed_answer, final_answer, answer_source, review_status,
                    citations_json, retrieved_evidence_json, agent_logs_json,
                    conflict_detected, conflict_details, evidence_available,
                    escalation_reason, processing_time_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    log.question,
                    log.detected_category,
                    log.query_summary,
                    json.dumps(log.search_keywords),
                    log.proposed_answer,
                    log.final_answer,
                    log.answer_source,
                    log.review_status,
                    json.dumps(log.citations),
                    json.dumps(log.retrieved_evidence),
                    json.dumps(log.agent_logs),
                    1 if log.conflict_detected else 0,
                    log.conflict_details,
                    1 if log.evidence_available else 0,
                    log.escalation_reason,
                    log.processing_time_ms,
                    now,
                ),
            )
            return int(cur.lastrowid)

    def update_query_log_resolution(
        self,
        query_log_id: int,
        final_answer: str,
        answer_source: str,
        review_status: str,
    ) -> None:
        with self._connection() as conn:
            conn.execute(
                """
                UPDATE query_logs
                SET final_answer = ?, answer_source = ?, review_status = ?
                WHERE id = ?
                """,
                (final_answer, answer_source, review_status, query_log_id),
            )

    def list_query_logs(self, limit: int = 100) -> list[QueryLogRecord]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM query_logs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [self._row_to_query_log(r) for r in rows]

    def get_query_log(self, query_log_id: int) -> QueryLogRecord | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM query_logs WHERE id = ?", (query_log_id,)
            ).fetchone()
            return self._row_to_query_log(row) if row else None

    @staticmethod
    def _row_to_query_log(row: sqlite3.Row) -> QueryLogRecord:
        return QueryLogRecord(
            id=int(row["id"]),
            question=str(row["question"]),
            detected_category=str(row["detected_category"]),
            query_summary=str(row["query_summary"] or ""),
            search_keywords=json.loads(row["search_keywords"] or "[]"),
            proposed_answer=str(row["proposed_answer"] or ""),
            final_answer=str(row["final_answer"] or ""),
            answer_source=str(row["answer_source"]),
            review_status=str(row["review_status"]),
            citations=json.loads(row["citations_json"] or "[]"),
            retrieved_evidence=json.loads(row["retrieved_evidence_json"] or "[]"),
            agent_logs=json.loads(row["agent_logs_json"] or "[]"),
            conflict_detected=bool(row["conflict_detected"]),
            conflict_details=str(row["conflict_details"] or ""),
            evidence_available=bool(row["evidence_available"]),
            escalation_reason=str(row["escalation_reason"] or ""),
            processing_time_ms=int(row["processing_time_ms"]),
            created_at=str(row["created_at"]),
        )

    # ------------------------------------------------------------------
    # Review Case & Audit Operations
    # ------------------------------------------------------------------
    def create_review_case(self, case: ReviewCaseRecord) -> int:
        now = case.created_at or _utc_now()
        with self._connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO review_cases (
                    query_log_id, original_question, proposed_answer,
                    corrected_answer, retrieved_evidence_json, citations_json,
                    escalation_reason, conflict_details, status,
                    reviewer_comments, reviewed_by, created_at, reviewed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    case.query_log_id,
                    case.original_question,
                    case.proposed_answer,
                    case.corrected_answer,
                    json.dumps(case.retrieved_evidence),
                    json.dumps(case.citations),
                    case.escalation_reason,
                    case.conflict_details,
                    case.status,
                    case.reviewer_comments,
                    case.reviewed_by,
                    now,
                    case.reviewed_at,
                ),
            )
            case_id = int(cur.lastrowid)
            conn.execute(
                """
                INSERT INTO review_audit_history (
                    review_case_id, action, previous_answer, new_answer,
                    reviewer_comments, acted_by, acted_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    case_id,
                    "CREATED",
                    None,
                    case.proposed_answer,
                    case.escalation_reason,
                    "ReviewAgent",
                    now,
                ),
            )
            return case_id

    def resolve_review_case(
        self,
        case_id: int,
        action: str,
        corrected_answer: str | None = None,
        reviewer_comments: str = "",
        reviewed_by: str = "Campus Policy Reviewer",
    ) -> ReviewCaseRecord:
        """Apply a human reviewer decision (APPROVED, CORRECTED, REJECTED)."""
        valid_actions = {"APPROVED", "CORRECTED", "REJECTED"}
        if action not in valid_actions:
            raise ValueError(f"Invalid review action '{action}'.")

        now = _utc_now()
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM review_cases WHERE id = ?", (case_id,)
            ).fetchone()
            if not row:
                raise ValueError(f"Review case #{case_id} not found.")

            prev_answer = row["corrected_answer"] or row["proposed_answer"]
            if action == "APPROVED":
                new_answer = row["proposed_answer"]
                ql_answer = new_answer
                ql_source = "HUMAN_APPROVED"
                ql_status = "APPROVED"
            elif action == "CORRECTED":
                if not corrected_answer or not corrected_answer.strip():
                    raise ValueError(
                        "A corrected answer is required when choosing CORRECTED."
                    )
                new_answer = corrected_answer.strip()
                ql_answer = new_answer
                ql_source = "HUMAN_CORRECTED"
                ql_status = "APPROVED"
            else:  # REJECTED
                new_answer = ""
                ql_answer = (
                    "This response was rejected by a human policy reviewer. "
                    + (f"Reviewer note: {reviewer_comments}" if reviewer_comments else "")
                ).strip()
                ql_source = "REJECTED"
                ql_status = "REJECTED"

            conn.execute(
                """
                UPDATE review_cases
                SET status = ?, corrected_answer = ?, reviewer_comments = ?,
                    reviewed_by = ?, reviewed_at = ?
                WHERE id = ?
                """,
                (
                    action,
                    new_answer if action == "CORRECTED" else row["corrected_answer"],
                    reviewer_comments,
                    reviewed_by,
                    now,
                    case_id,
                ),
            )

            conn.execute(
                """
                UPDATE query_logs
                SET final_answer = ?, answer_source = ?, review_status = ?
                WHERE id = ?
                """,
                (ql_answer, ql_source, ql_status, int(row["query_log_id"])),
            )

            conn.execute(
                """
                INSERT INTO review_audit_history (
                    review_case_id, action, previous_answer, new_answer,
                    reviewer_comments, acted_by, acted_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    case_id,
                    action,
                    prev_answer,
                    new_answer,
                    reviewer_comments,
                    reviewed_by,
                    now,
                ),
            )

            updated = conn.execute(
                "SELECT * FROM review_cases WHERE id = ?", (case_id,)
            ).fetchone()
            return self._row_to_review_case(updated)

    def list_review_cases(
        self, status: str | None = None
    ) -> list[ReviewCaseRecord]:
        with self._connection() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM review_cases WHERE status = ? ORDER BY id DESC",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM review_cases ORDER BY id DESC"
                ).fetchall()
            return [self._row_to_review_case(r) for r in rows]

    def get_review_case(self, case_id: int) -> ReviewCaseRecord | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM review_cases WHERE id = ?", (case_id,)
            ).fetchone()
            return self._row_to_review_case(row) if row else None

    def get_audit_history(self, case_id: int) -> list[ReviewAuditEntry]:
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM review_audit_history
                WHERE review_case_id = ?
                ORDER BY id ASC
                """,
                (case_id,),
            ).fetchall()
            return [
                ReviewAuditEntry(
                    id=int(r["id"]),
                    review_case_id=int(r["review_case_id"]),
                    action=str(r["action"]),
                    previous_answer=r["previous_answer"],
                    new_answer=r["new_answer"],
                    reviewer_comments=r["reviewer_comments"],
                    acted_by=r["acted_by"],
                    acted_at=str(r["acted_at"]),
                )
                for r in rows
            ]

    @staticmethod
    def _row_to_review_case(row: sqlite3.Row) -> ReviewCaseRecord:
        return ReviewCaseRecord(
            id=int(row["id"]),
            query_log_id=int(row["query_log_id"]),
            original_question=str(row["original_question"]),
            proposed_answer=str(row["proposed_answer"]),
            corrected_answer=row["corrected_answer"],
            retrieved_evidence=json.loads(row["retrieved_evidence_json"] or "[]"),
            citations=json.loads(row["citations_json"] or "[]"),
            escalation_reason=str(row["escalation_reason"]),
            conflict_details=str(row["conflict_details"] or ""),
            status=str(row["status"]),
            reviewer_comments=row["reviewer_comments"],
            reviewed_by=row["reviewed_by"],
            created_at=str(row["created_at"]),
            reviewed_at=row["reviewed_at"],
        )
