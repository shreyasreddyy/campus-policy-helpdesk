"""Structured Pydantic schemas for handoffs across the three CrewAI agents."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

PolicyCategory = Literal[
    "attendance",
    "examination",
    "library",
    "scholarship",
    "fees",
    "general",
]

ReviewStatus = Literal["APPROVED", "NEEDS_REVISION", "ESCALATED"]


class QueryClassificationOutput(BaseModel):
    """Structured output produced by Agent 1 (Query Agent)."""

    original_question: str = Field(..., description="Exact student question.")
    detected_category: PolicyCategory = Field(
        ...,
        description="Classified policy domain.",
    )
    query_summary: str = Field(
        ...,
        description="Concise normalized summary of what the student is asking.",
    )
    search_keywords: list[str] = Field(
        default_factory=list,
        description="Important keywords for vector retrieval.",
    )


class CitationEntry(BaseModel):
    """Structured citation tied to a retrieved policy chunk."""

    source_document: str
    page_number: int
    citation: str
    snippet: str = ""


class PolicyResearchOutput(BaseModel):
    """Structured output produced by Agent 2 (Policy Agent)."""

    proposed_answer: str = Field(
        ...,
        description="Answer grounded strictly in retrieved evidence with inline [Source: X, Page Y] citations.",
    )
    retrieved_evidence: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Passages retrieved from ChromaDB.",
    )
    document_citations: list[CitationEntry] = Field(
        default_factory=list,
        description="Verified document citations used in the answer.",
    )
    page_numbers: list[int] = Field(
        default_factory=list,
        description="Distinct page numbers cited.",
    )
    confidence_assessment: str = Field(
        default="low",
        description="Qualitative assessment of evidence coverage (high/medium/low).",
    )
    evidence_available: bool = Field(
        default=False,
        description="Whether sufficient retrieved evidence exists to answer.",
    )
    missing_information: str = Field(
        default="",
        description="Explicit description of any gaps in retrieved evidence.",
    )
    conflicting_information: str = Field(
        default="",
        description="Description of any contradictory policy statements detected.",
    )


class VerificationReviewOutput(BaseModel):
    """Structured output produced by Agent 3 (Review Agent)."""

    status: ReviewStatus = Field(
        ...,
        description="APPROVED, NEEDS_REVISION, or ESCALATED.",
    )
    verified_answer: str = Field(
        default="",
        description="Final verified answer if APPROVED; empty or limitation summary if not approved.",
    )
    reason: str = Field(
        ...,
        description="Detailed explanation of verification decision or escalation reason.",
    )
    citation_check_passed: bool = Field(
        default=False,
        description="True only if all citations match retrieved evidence and original PDF pages.",
    )
    invalid_citations: list[str] = Field(
        default_factory=list,
        description="Any citations found in the proposed answer that do not match retrieved evidence.",
    )
    unsupported_claims: list[str] = Field(
        default_factory=list,
        description="Claims or numeric rules lacking support in retrieved passages.",
    )
    conflict_detected: bool = Field(
        default=False,
        description="True if conflicting circulars or policy rules were found.",
    )
    conflict_details: str = Field(
        default="",
        description="Human-readable summary of conflicting policy documents.",
    )
    requires_human_review: bool = Field(
        default=True,
        description="True when escalated or revision-needed.",
    )


class HelpdeskPipelineResult(BaseModel):
    """End-to-end multi-agent pipeline result returned to services and UI."""

    query_output: QueryClassificationOutput
    policy_output: PolicyResearchOutput
    review_output: VerificationReviewOutput
    agent_logs: list[dict[str, Any]] = Field(default_factory=list)
    processing_time_ms: int = 0
