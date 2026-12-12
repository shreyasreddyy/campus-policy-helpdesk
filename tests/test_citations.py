"""Tests for citation verification, unsupported rule rejection (TEST 5), and human review (TEST 6)."""

from __future__ import annotations

from pathlib import Path

from agents.crew import enforce_compliance_gate
from agents.schemas import CitationEntry, PolicyResearchOutput, VerificationReviewOutput
from agents.verification import detect_policy_conflicts, verify_citations_and_grounding
from database.db import DatabaseManager
from database.models import QueryLogRecord, ReviewCaseRecord
from services.review_service import ReviewService

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_documents"


def test_valid_citation_passes_against_pdf_and_passages():
    passages = [
        {
            "source_document": "attendance_policy.pdf",
            "page_number": 1,
            "text": (
                "All full-time undergraduate and postgraduate students are required "
                "to maintain a minimum attendance of 75% in aggregate."
            ),
        }
    ]
    proposed = (
        "Students must maintain at least 75% aggregate attendance "
        "[Source: attendance_policy.pdf, Page 1]."
    )
    res = verify_citations_and_grounding(
        proposed_answer=proposed,
        retrieved_passages=passages,
        upload_dir=SAMPLE_DIR,
    )
    assert res.passed is True
    assert res.invalid_citations == []
    assert res.unsupported_claims == []


def test_fabricated_page_number_is_rejected():
    passages = [
        {
            "source_document": "examination_rules.pdf",
            "page_number": 1,
            "text": "One Make-Up Internal Assessment is conducted within 10 working days.",
        }
    ]
    proposed = (
        "A make-up assessment is scheduled within 10 working days "
        "[Source: examination_rules.pdf, Page 99]."
    )
    res = verify_citations_and_grounding(
        proposed_answer=proposed,
        retrieved_passages=passages,
        upload_dir=SAMPLE_DIR,
    )
    assert res.passed is False
    assert "[Source: examination_rules.pdf, Page 99]" in res.invalid_citations


def test_5_unsupported_replacement_rule_is_rejected_or_escalated():
    """TEST 5: Simulate Policy Agent proposing an unsupported replacement rule."""
    retrieved = [
        {
            "source_document": "examination_rules.pdf",
            "page_number": 1,
            "text": (
                "If a student misses a scheduled Internal Assessment due to a verifiable "
                "medical emergency, the student must submit a written Re-Test Request within "
                "48 hours. One Make-Up Internal Assessment is conducted within 10 working days."
            ),
        }
    ]
    # Policy Agent fabricates an unsupported 50% penalty and fake 30-day rule
    simulated_policy_output = PolicyResearchOutput(
        proposed_answer=(
            "Students who miss an internal assessment may take a replacement assignment "
            "within 30 days with a 50% grade cap [Source: examination_rules.pdf, Page 1]."
        ),
        retrieved_evidence=retrieved,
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

    # Even if an LLM reviewer optimistically said APPROVED, compliance gate rejects/escalates
    optimistic_llm_review = VerificationReviewOutput(
        status="APPROVED",
        verified_answer=simulated_policy_output.proposed_answer,
        reason="Looks fine.",
        citation_check_passed=True,
        requires_human_review=False,
    )

    citation_check = verify_citations_and_grounding(
        proposed_answer=simulated_policy_output.proposed_answer,
        retrieved_passages=retrieved,
        upload_dir=SAMPLE_DIR,
    )
    conflict_check = detect_policy_conflicts(retrieved, "missed internal assessment")

    final_decision = enforce_compliance_gate(
        policy_output=simulated_policy_output,
        review_output=optimistic_llm_review,
        citation_check=citation_check,
        conflict_check=conflict_check,
    )
    assert final_decision.status in ("NEEDS_REVISION", "ESCALATED")
    assert final_decision.requires_human_review is True
    assert final_decision.citation_check_passed is False
    assert any("50%" in c or "30 day" in c for c in final_decision.unsupported_claims)


def test_6_human_reviewer_correction_and_audit_history(tmp_path: Path):
    """TEST 6: Edit an escalated answer in reviewer dashboard and verify audit trail."""
    db = DatabaseManager(tmp_path / "review_test.db")
    review_service = ReviewService(db)

    query_log_id = db.create_query_log(
        QueryLogRecord(
            id=None,
            question="What is the minimum attendance requirement?",
            detected_category="attendance",
            query_summary="Minimum attendance requirement query",
            search_keywords=["attendance", "minimum"],
            proposed_answer="Circular A says 75% while Circular B says 85%.",
            final_answer="Escalated for review.",
            answer_source="PENDING_REVIEW",
            review_status="ESCALATED",
            citations=[],
            retrieved_evidence=[],
            agent_logs=[],
            conflict_detected=True,
            conflict_details="75% vs 85%",
            evidence_available=True,
            escalation_reason="Conflicting circulars AC/2026/104 and AC/2026/109.",
            processing_time_ms=420,
            created_at="",
        )
    )

    case_id = db.create_review_case(
        ReviewCaseRecord(
            id=None,
            query_log_id=query_log_id,
            original_question="What is the minimum attendance requirement?",
            proposed_answer="Circular A says 75% while Circular B says 85%.",
            corrected_answer=None,
            retrieved_evidence=[],
            citations=[],
            escalation_reason="Conflicting circulars AC/2026/104 and AC/2026/109.",
            conflict_details="75% vs 85%",
            status="PENDING",
            reviewer_comments=None,
            reviewed_by=None,
            created_at="",
            reviewed_at=None,
        )
    )

    corrected = review_service.correct_case(
        case_id=case_id,
        corrected_answer=(
            "Per Registrar confirmation, 75% attendance applies to general programs "
            "while 85% applies only to newly notified professional cohorts."
        ),
        reviewer_comments="Verified with Office of Academic Affairs on 2026-12-11.",
        reviewed_by="Dean of Academics",
    )

    assert corrected.status == "CORRECTED"
    assert "75% attendance" in (corrected.corrected_answer or "")
    assert corrected.reviewer_comments == "Verified with Office of Academic Affairs on 2026-12-11."

    updated_log = db.get_query_log(query_log_id)
    assert updated_log is not None
    assert updated_log.answer_source == "HUMAN_CORRECTED"
    assert updated_log.review_status == "APPROVED"
    assert "Registrar confirmation" in updated_log.final_answer

    audit = review_service.get_audit_history(case_id)
    assert [a.action for a in audit] == ["CREATED", "CORRECTED"]
    assert audit[1].acted_by == "Dean of Academics"
