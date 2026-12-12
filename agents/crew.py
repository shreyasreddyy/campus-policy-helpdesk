"""Multi-agent CrewAI orchestrator for Campus Policy Helpdesk.

Executes the three sequential agents with structured Pydantic handoffs:
1. Query Agent (Student Query Classifier)
2. Policy Agent (College Policy Research Specialist + ChromaDB RAG)
3. Review Agent (Policy Verification and Compliance Reviewer + Safety Gate)
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, TypeVar

import config  # noqa: F401 - must precede crewai import
from crewai import Crew, LLM, Process
from pydantic import BaseModel

from agents.policy_agent import (
    ChromaPolicySearchTool,
    RetrievalCollector,
    create_policy_agent,
    create_policy_task,
)
from agents.query_agent import create_query_agent, create_query_task
from agents.review_agent import (
    create_review_agent,
    create_standalone_review_task,
)
from agents.schemas import (
    CitationEntry,
    HelpdeskPipelineResult,
    PolicyResearchOutput,
    QueryClassificationOutput,
    VerificationReviewOutput,
)
from agents.verification import (
    CitationVerificationResult,
    ConflictDetectionResult,
    detect_policy_conflicts,
    parse_citations,
    verify_citations_and_grounding,
)
from config import AppConfig
from rag.retriever import PolicyRetriever

T = TypeVar("T", bound=BaseModel)


class MissingAPIKeyError(RuntimeError):
    """Raised when GEMINI_API_KEY is missing or unset."""


def _extract_pydantic_output(crew_result: Any, model_cls: type[T]) -> T:
    """Safely extract a Pydantic model from CrewAI CrewOutput."""
    pyd = getattr(crew_result, "pydantic", None)
    if isinstance(pyd, model_cls):
        return pyd
    if isinstance(pyd, BaseModel):
        return model_cls.model_validate(pyd.model_dump())

    json_dict = getattr(crew_result, "json_dict", None)
    if isinstance(json_dict, dict):
        return model_cls.model_validate(json_dict)

    raw_text = str(getattr(crew_result, "raw", "") or "").strip()
    if raw_text:
        # Strip markdown code fences if present
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text, flags=re.DOTALL).strip()
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            parsed = json.loads(match.group(0))
            return model_cls.model_validate(parsed)

    raise ValueError(f"Could not parse {model_cls.__name__} from CrewAI output: {raw_text[:300]}")


def enforce_compliance_gate(
    policy_output: PolicyResearchOutput,
    review_output: VerificationReviewOutput,
    citation_check: CitationVerificationResult,
    conflict_check: ConflictDetectionResult,
) -> VerificationReviewOutput:
    """Apply deterministic compliance checks so unsupported or conflicting answers are never auto-approved."""
    conflict_detected = (
        review_output.conflict_detected
        or conflict_check.conflict_detected
        or bool(policy_output.conflicting_information.strip())
    )
    conflict_details = (
        conflict_check.conflict_details
        or review_output.conflict_details
        or policy_output.conflicting_information
    ).strip()

    invalid_citations = list(
        dict.fromkeys(review_output.invalid_citations + citation_check.invalid_citations)
    )
    unsupported_claims = list(
        dict.fromkeys(review_output.unsupported_claims + citation_check.unsupported_claims)
    )
    citation_passed = review_output.citation_check_passed and citation_check.passed

    # Hard Escalation / Rejection Rules
    if not policy_output.evidence_available or not policy_output.retrieved_evidence:
        reason = (
            "No sufficiently relevant policy evidence was found in the uploaded documents. "
            + (policy_output.missing_information or review_output.reason)
        ).strip()
        return VerificationReviewOutput(
            status="ESCALATED",
            verified_answer="",
            reason=reason,
            citation_check_passed=False,
            invalid_citations=invalid_citations,
            unsupported_claims=unsupported_claims or ["No supporting policy passages retrieved."],
            conflict_detected=False,
            conflict_details="",
            requires_human_review=True,
        )

    if conflict_detected:
        reason = (
            f"Conflicting policy statements detected across documents: {conflict_details}. "
            "Escalated for human reviewer resolution rather than choosing one circular arbitrarily."
        )
        return VerificationReviewOutput(
            status="ESCALATED",
            verified_answer="",
            reason=reason,
            citation_check_passed=citation_passed,
            invalid_citations=invalid_citations,
            unsupported_claims=unsupported_claims,
            conflict_detected=True,
            conflict_details=conflict_details,
            requires_human_review=True,
        )

    if not citation_passed or invalid_citations or unsupported_claims:
        issues = []
        if invalid_citations:
            issues.append(f"Invalid citations: {', '.join(invalid_citations)}")
        if unsupported_claims:
            issues.append(f"Unsupported claims: {'; '.join(unsupported_claims)}")
        if not issues:
            issues.append(review_output.reason)
        final_status = (
            "NEEDS_REVISION"
            if review_output.status == "NEEDS_REVISION"
            else "ESCALATED"
        )
        return VerificationReviewOutput(
            status=final_status,
            verified_answer="",
            reason="Compliance verification failed: " + " | ".join(issues),
            citation_check_passed=False,
            invalid_citations=invalid_citations,
            unsupported_claims=unsupported_claims,
            conflict_detected=False,
            conflict_details="",
            requires_human_review=True,
        )

    if review_output.status != "APPROVED":
        return VerificationReviewOutput(
            status=review_output.status,
            verified_answer="",
            reason=review_output.reason,
            citation_check_passed=citation_passed,
            invalid_citations=invalid_citations,
            unsupported_claims=unsupported_claims,
            conflict_detected=conflict_detected,
            conflict_details=conflict_details,
            requires_human_review=True,
        )

    # Approved!
    verified_text = (review_output.verified_answer or policy_output.proposed_answer).strip()
    return VerificationReviewOutput(
        status="APPROVED",
        verified_answer=verified_text,
        reason=review_output.reason or "All claims are grounded in verified document citations.",
        citation_check_passed=True,
        invalid_citations=[],
        unsupported_claims=[],
        conflict_detected=False,
        conflict_details="",
        requires_human_review=False,
    )


class PolicyHelpdeskCrew:
    """Orchestrates the 3 CrewAI agents (Query, Policy, Review) sequentially."""

    def __init__(
        self,
        retriever: PolicyRetriever,
        config: AppConfig | None = None,
        api_key: str | None = None,
        upload_dir: Path | None = None,
    ) -> None:
        self.retriever = retriever
        self.config = config or AppConfig()
        self.upload_dir = upload_dir or self.config.upload_dir
        self._explicit_api_key = api_key

    def _build_llm(self) -> LLM:
        key = self._explicit_api_key or AppConfig.get_gemini_api_key()
        if not key:
            raise MissingAPIKeyError(
                "GEMINI_API_KEY is not configured. Please add GEMINI_API_KEY to your "
                ".env file or environment variables before submitting questions."
            )
        return LLM(
            model=self.config.gemini_model,
            api_key=key,
            temperature=0.1,
        )

    def run(self, student_question: str) -> HelpdeskPipelineResult:
        """Execute Query Agent -> RAG + Policy Agent -> Review Agent pipeline."""
        start_total = time.perf_counter()
        llm = self._build_llm()
        agent_logs: list[dict[str, Any]] = []

        # ------------------------------------------------------------------
        # STAGE 1: AGENT 1 — QUERY AGENT
        # ------------------------------------------------------------------
        t1 = time.perf_counter()
        query_agent = create_query_agent(llm)
        query_task = create_query_task(query_agent, student_question)
        query_crew = Crew(
            agents=[query_agent],
            tasks=[query_task],
            process=Process.sequential,
            verbose=False,
        )
        query_raw = query_crew.kickoff()
        query_output = _extract_pydantic_output(query_raw, QueryClassificationOutput)
        # Ensure original_question stays exact
        query_output = query_output.model_copy(
            update={"original_question": student_question}
        )
        t1_ms = int((time.perf_counter() - t1) * 1000)
        agent_logs.append(
            {
                "step": 1,
                "agent": "Query Agent (Student Query Classifier)",
                "duration_ms": t1_ms,
                "status": "COMPLETED",
                "output_summary": (
                    f"Category: {query_output.detected_category} | "
                    f"Keywords: {', '.join(query_output.search_keywords)}"
                ),
                "payload": query_output.model_dump(),
            }
        )

        # ------------------------------------------------------------------
        # STAGE 2: CHROMADB RAG RETRIEVAL + AGENT 2 — POLICY AGENT
        # ------------------------------------------------------------------
        t2 = time.perf_counter()
        collector = RetrievalCollector()
        initial_passages = self.retriever.retrieve(
            query=query_output.query_summary or student_question,
            keywords=query_output.search_keywords,
        )
        collector.add_passages(initial_passages)

        if not collector.passages:
            # No evidence above similarity threshold — do NOT let LLM fabricate
            t2_ms = int((time.perf_counter() - t2) * 1000)
            policy_output = PolicyResearchOutput(
                proposed_answer=(
                    "No sufficiently relevant policy evidence was found in the uploaded "
                    "college documents to answer this question reliably. This query has "
                    "been escalated for human policy review."
                ),
                retrieved_evidence=[],
                document_citations=[],
                page_numbers=[],
                confidence_assessment="low (no passages above similarity threshold)",
                evidence_available=False,
                missing_information=(
                    f"No matching policy passages found for category "
                    f"'{query_output.detected_category}' and keywords {query_output.search_keywords}."
                ),
                conflicting_information="",
            )
            agent_logs.append(
                {
                    "step": 2,
                    "agent": "Policy Agent (College Policy Research Specialist)",
                    "duration_ms": t2_ms,
                    "status": "NO_EVIDENCE",
                    "output_summary": "0 passages exceeded similarity threshold in ChromaDB.",
                    "payload": policy_output.model_dump(),
                }
            )
        else:
            search_tool = ChromaPolicySearchTool(
                retriever=self.retriever,
                collector=collector,
            )
            policy_agent = create_policy_agent(llm, search_tool)
            policy_task = create_policy_task(
                agent=policy_agent,
                context_tasks=[query_task],
                pre_retrieved_passages=collector.passages,
            )
            # Re-bind context via task description including Query Agent JSON so single-task crew has full context
            policy_task.description = (
                f"Structured Query from Query Agent:\n"
                f"{json.dumps(query_output.model_dump(), indent=2)}\n\n"
                + policy_task.description
            )
            policy_task.context = []

            policy_crew = Crew(
                agents=[policy_agent],
                tasks=[policy_task],
                process=Process.sequential,
                verbose=False,
            )
            policy_raw = policy_crew.kickoff()
            policy_output = _extract_pydantic_output(policy_raw, PolicyResearchOutput)

            # Attach exact retrieved evidence dicts from ChromaDB collector
            evidence_dicts = collector.as_dicts()
            # Normalize citations from inline text + tool output
            inline_pairs = parse_citations(policy_output.proposed_answer)
            normalized_citations: list[CitationEntry] = list(policy_output.document_citations)
            known_pairs = {(c.source_document.lower(), c.page_number) for c in normalized_citations}
            passage_lookup = {
                (p["source_document"].lower(), int(p["page_number"])): p["text"]
                for p in evidence_dicts
            }
            for doc, page in inline_pairs:
                if (doc.lower(), page) not in known_pairs:
                    normalized_citations.append(
                        CitationEntry(
                            source_document=doc,
                            page_number=page,
                            citation=f"[Source: {doc}, Page {page}]",
                            snippet=passage_lookup.get((doc.lower(), page), "")[:240],
                        )
                    )
                    known_pairs.add((doc.lower(), page))

            distinct_pages = sorted({c.page_number for c in normalized_citations if c.page_number > 0})
            policy_output = policy_output.model_copy(
                update={
                    "retrieved_evidence": evidence_dicts,
                    "document_citations": normalized_citations,
                    "page_numbers": distinct_pages,
                    "evidence_available": bool(policy_output.evidence_available and evidence_dicts),
                }
            )
            t2_ms = int((time.perf_counter() - t2) * 1000)
            agent_logs.append(
                {
                    "step": 2,
                    "agent": "Policy Agent (College Policy Research Specialist)",
                    "duration_ms": t2_ms,
                    "status": "COMPLETED",
                    "output_summary": (
                        f"Retrieved {len(evidence_dicts)} passages | "
                        f"Citations: {len(normalized_citations)} | "
                        f"Evidence available: {policy_output.evidence_available}"
                    ),
                    "payload": {
                        "proposed_answer": policy_output.proposed_answer,
                        "document_citations": [c.model_dump() for c in normalized_citations],
                        "confidence_assessment": policy_output.confidence_assessment,
                        "missing_information": policy_output.missing_information,
                        "conflicting_information": policy_output.conflicting_information,
                    },
                }
            )

        # ------------------------------------------------------------------
        # STAGE 3: DETERMINISTIC AUDIT + AGENT 3 — REVIEW AGENT
        # ------------------------------------------------------------------
        t3 = time.perf_counter()
        review_output = self.audit_policy_output(
            student_question=student_question,
            policy_output=policy_output,
            llm=llm,
        )
        t3_ms = int((time.perf_counter() - t3) * 1000)
        agent_logs.append(
            {
                "step": 3,
                "agent": "Review Agent (Policy Verification & Compliance Reviewer)",
                "duration_ms": t3_ms,
                "status": review_output.status,
                "output_summary": (
                    f"Decision: {review_output.status} | "
                    f"Citations valid: {review_output.citation_check_passed} | "
                    f"Conflict: {review_output.conflict_detected}"
                ),
                "payload": review_output.model_dump(),
            }
        )

        total_ms = int((time.perf_counter() - start_total) * 1000)
        return HelpdeskPipelineResult(
            query_output=query_output,
            policy_output=policy_output,
            review_output=review_output,
            agent_logs=agent_logs,
            processing_time_ms=total_ms,
        )

    def audit_policy_output(
        self,
        student_question: str,
        policy_output: PolicyResearchOutput,
        llm: LLM | None = None,
    ) -> VerificationReviewOutput:
        """Run deterministic checks + Review Agent verification on a PolicyResearchOutput."""
        declared = [c.model_dump() for c in policy_output.document_citations]
        citation_check = verify_citations_and_grounding(
            proposed_answer=policy_output.proposed_answer,
            retrieved_passages=policy_output.retrieved_evidence,
            declared_citations=declared,
            upload_dir=self.upload_dir,
        )
        conflict_check = detect_policy_conflicts(
            retrieved_passages=policy_output.retrieved_evidence,
            question=student_question,
        )

        # If no evidence was retrieved at all, return immediate escalation without risking hallucination
        if not policy_output.evidence_available or not policy_output.retrieved_evidence:
            base_review = VerificationReviewOutput(
                status="ESCALATED",
                verified_answer="",
                reason=(
                    policy_output.missing_information
                    or "No relevant evidence found in uploaded documents."
                ),
                citation_check_passed=False,
                invalid_citations=[],
                unsupported_claims=["Insufficient evidence in knowledge base."],
                conflict_detected=False,
                conflict_details="",
                requires_human_review=True,
            )
            return enforce_compliance_gate(
                policy_output, base_review, citation_check, conflict_check
            )

        active_llm = llm or self._build_llm()
        review_agent = create_review_agent(active_llm)
        review_task = create_standalone_review_task(
            agent=review_agent,
            student_question=student_question,
            proposed_output=policy_output,
            citation_check=citation_check,
            conflict_check=conflict_check,
        )
        review_crew = Crew(
            agents=[review_agent],
            tasks=[review_task],
            process=Process.sequential,
            verbose=False,
        )
        review_raw = review_crew.kickoff()
        llm_review = _extract_pydantic_output(review_raw, VerificationReviewOutput)

        return enforce_compliance_gate(
            policy_output=policy_output,
            review_output=llm_review,
            citation_check=citation_check,
            conflict_check=conflict_check,
        )
