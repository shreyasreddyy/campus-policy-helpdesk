"""Agent 3: Policy Verification and Compliance Reviewer."""

from __future__ import annotations

import json
from typing import Any

from crewai import Agent, LLM, Task

from agents.schemas import PolicyResearchOutput, VerificationReviewOutput
from agents.verification import (
    CitationVerificationResult,
    ConflictDetectionResult,
)


def create_review_agent(llm: LLM) -> Agent:
    """Create the Policy Verification and Compliance Reviewer CrewAI agent."""
    return Agent(
        role="Policy Verification and Compliance Reviewer",
        goal=(
            "Audit the Policy Agent's proposed answer against retrieved evidence, "
            "verify all citations and numerical claims, detect policy conflicts or "
            "unsupported assumptions, and decide whether the answer is APPROVED, "
            "NEEDS_REVISION, or ESCALATED for human review."
        ),
        backstory=(
            "You are the university's senior policy compliance auditor. You never trust "
            "self-reported confidence scores. You reject or escalate any answer containing "
            "unverified claims, fabricated citations, missing evidence, or unresolved "
            "conflicts between circulars."
        ),
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )


def create_review_task(
    agent: Agent,
    student_question: str,
    context_tasks: list[Task],
    citation_check: CitationVerificationResult | None = None,
    conflict_check: ConflictDetectionResult | None = None,
) -> Task:
    """Create the CrewAI Task for verifying Policy Agent output."""
    audit_hints = ""
    if citation_check is not None:
        audit_hints += (
            "\nProgrammatic Citation Pre-Check:\n"
            f"- Passed: {citation_check.passed}\n"
            f"- Invalid Citations: {citation_check.invalid_citations}\n"
            f"- Unsupported Claims: {citation_check.unsupported_claims}\n"
            f"- Reason: {citation_check.reason}\n"
        )
    if conflict_check is not None:
        audit_hints += (
            "\nProgrammatic Conflict Pre-Check:\n"
            f"- Conflict Detected: {conflict_check.conflict_detected}\n"
            f"- Details: {conflict_check.conflict_details}\n"
            f"- Conflicting Sources: {conflict_check.conflicting_sources}\n"
        )

    return Task(
        description=(
            f"Verify the Policy Agent's proposed answer for this student question:\n"
            f"Question: {student_question}\n"
            f"{audit_hints}\n"
            "Compliance Audit Rules:\n"
            "1. Check that every factual claim in `proposed_answer` is supported by "
            "the retrieved passages.\n"
            "2. Check that every `[Source: ..., Page ...]` citation matches an actual "
            "retrieved passage.\n"
            "3. If `evidence_available` is false or evidence is missing for the core "
            "question, set `status` to `ESCALATED` and `requires_human_review` to true.\n"
            "4. If conflicting circulars/policies exist (unless explicitly superseded), "
            "set `status` to `ESCALATED`, `conflict_detected` to true, and explain both "
            "sides in `conflict_details`.\n"
            "5. If the Policy Agent introduced unsupported claims, replacement rules, "
            "or fabricated citations, set `status` to `NEEDS_REVISION` or `ESCALATED` "
            "(NEVER `APPROVED`) and list the unsupported claims.\n"
            "6. Only set `status` to `APPROVED` when all claims are supported, all "
            "citations are valid, and no unresolved conflicts exist."
        ),
        expected_output=(
            "A structured JSON object matching VerificationReviewOutput with "
            "status, verified_answer, reason, citation_check_passed, invalid_citations, "
            "unsupported_claims, conflict_detected, conflict_details, and requires_human_review."
        ),
        agent=agent,
        context=context_tasks,
        output_pydantic=VerificationReviewOutput,
    )


def create_standalone_review_task(
    agent: Agent,
    student_question: str,
    proposed_output: PolicyResearchOutput,
    citation_check: CitationVerificationResult,
    conflict_check: ConflictDetectionResult,
) -> Task:
    """Create a Review Agent Task directly from a PolicyResearchOutput (used for verification & testing)."""
    payload = json.dumps(proposed_output.model_dump(), indent=2)
    return Task(
        description=(
            f"Audit the following Policy Agent output for the student question:\n"
            f"Question: {student_question}\n\n"
            f"Policy Agent Output:\n{payload}\n\n"
            f"Programmatic Citation Audit:\n"
            f"- Passed: {citation_check.passed}\n"
            f"- Invalid Citations: {citation_check.invalid_citations}\n"
            f"- Unsupported Claims: {citation_check.unsupported_claims}\n"
            f"- Reason: {citation_check.reason}\n\n"
            f"Programmatic Conflict Audit:\n"
            f"- Conflict Detected: {conflict_check.conflict_detected}\n"
            f"- Details: {conflict_check.conflict_details}\n\n"
            "Decide `APPROVED`, `NEEDS_REVISION`, or `ESCALATED`. NEVER approve "
            "answers with unsupported rules, missing evidence, invalid citations, "
            "or unresolved policy conflicts."
        ),
        expected_output=(
            "A structured JSON object matching VerificationReviewOutput."
        ),
        agent=agent,
        output_pydantic=VerificationReviewOutput,
    )
