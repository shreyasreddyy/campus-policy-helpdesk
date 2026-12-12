"""Human-in-the-loop review workflow service."""

from __future__ import annotations

from database.db import DatabaseManager
from database.models import ReviewAuditEntry, ReviewCaseRecord


class ReviewService:
    """Manages pending escalations, reviewer decisions, and audit trails."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def list_pending_cases(self) -> list[ReviewCaseRecord]:
        return self.db.list_review_cases(status="PENDING")

    def list_reviewed_cases(self) -> list[ReviewCaseRecord]:
        all_cases = self.db.list_review_cases()
        return [c for c in all_cases if c.status != "PENDING"]

    def get_case(self, case_id: int) -> ReviewCaseRecord | None:
        return self.db.get_review_case(case_id)

    def get_audit_history(self, case_id: int) -> list[ReviewAuditEntry]:
        return self.db.get_audit_history(case_id)

    def approve_case(
        self,
        case_id: int,
        reviewer_comments: str = "",
        reviewed_by: str = "Campus Policy Reviewer",
    ) -> ReviewCaseRecord:
        return self.db.resolve_review_case(
            case_id=case_id,
            action="APPROVED",
            reviewer_comments=reviewer_comments,
            reviewed_by=reviewed_by,
        )

    def correct_case(
        self,
        case_id: int,
        corrected_answer: str,
        reviewer_comments: str = "",
        reviewed_by: str = "Campus Policy Reviewer",
    ) -> ReviewCaseRecord:
        return self.db.resolve_review_case(
            case_id=case_id,
            action="CORRECTED",
            corrected_answer=corrected_answer,
            reviewer_comments=reviewer_comments,
            reviewed_by=reviewed_by,
        )

    def reject_case(
        self,
        case_id: int,
        reviewer_comments: str = "",
        reviewed_by: str = "Campus Policy Reviewer",
    ) -> ReviewCaseRecord:
        return self.db.resolve_review_case(
            case_id=case_id,
            action="REJECTED",
            reviewer_comments=reviewer_comments,
            reviewed_by=reviewed_by,
        )
