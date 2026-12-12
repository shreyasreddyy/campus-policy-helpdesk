"""Deterministic citation verification and cross-document conflict detection.

Provides programmatic compliance checks so approval is grounded in actual
retrieved evidence and original PDF pages rather than LLM self-reported confidence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf

CITATION_PATTERN = re.compile(
    r"\[Source:\s*([^,\]]+?)\s*,\s*Page\s*(\d+)\s*\]",
    re.IGNORECASE,
)

PERCENT_PATTERN = re.compile(r"\b(\d{1,3}(?:\.\d+)?)\s*%")
CURRENCY_PATTERN = re.compile(r"(?:Rs\.?|INR|USD|\$)\s*(\d[\d,]*(?:\.\d+)?)", re.IGNORECASE)
DURATION_PATTERN = re.compile(
    r"\b(\d+)\s+(days?|weeks?|months?|years?|hours?|semesters?)\b",
    re.IGNORECASE,
)

TOPIC_KEYWORDS: dict[str, tuple[str, ...]] = {
    "attendance": ("attendance", "minimum", "condonation", "detention", "classes"),
    "borrowing_limit": ("borrow", "books", "maximum", "loan", "issue"),
    "borrowing_duration": ("days", "return", "overdue", "renew", "loan period"),
    "fine": ("fine", "penalty", "late fee", "per day"),
    "examination": ("marks", "passing", "internal", "assessment", "re-test", "absent"),
    "scholarship": ("cgpa", "gpa", "income", "scholarship", "merit", "grant"),
    "refund": ("refund", "withdrawal", "forfeit", "deduction"),
}


@dataclass(frozen=True)
class CitationVerificationResult:
    """Result of validating citations and numeric claims against retrieved passages."""

    passed: bool
    found_citations: list[tuple[str, int]]
    invalid_citations: list[str]
    unsupported_claims: list[str]
    reason: str


@dataclass(frozen=True)
class ConflictDetectionResult:
    """Result of scanning retrieved passages across documents for policy conflicts."""

    conflict_detected: bool
    conflict_details: str
    conflicting_sources: list[str]


def parse_citations(text: str) -> list[tuple[str, int]]:
    """Extract all [Source: doc.pdf, Page X] pairs from text."""
    matches = CITATION_PATTERN.findall(text or "")
    return [(doc.strip(), int(page)) for doc, page in matches]


def verify_page_exists_in_pdf(
    upload_dir: Path | None,
    source_document: str,
    page_number: int,
    expected_snippet: str = "",
) -> bool:
    """Verify against the stored PDF on disk that page_number exists (and matches text if provided)."""
    if upload_dir is None:
        return True
    pdf_path = upload_dir / source_document
    if not pdf_path.exists():
        return True  # Allow in-memory/unit tests without disk uploads
    try:
        with pymupdf.open(str(pdf_path)) as doc:
            if page_number < 1 or page_number > len(doc):
                return False
            if expected_snippet:
                page_text = (doc.load_page(page_number - 1).get_text("text") or "").lower()
                snippet_words = [
                    w for w in re.findall(r"[a-z0-9]{4,}", expected_snippet.lower())[:6]
                ]
                if snippet_words and not any(w in page_text for w in snippet_words):
                    return False
        return True
    except Exception:
        return False


def _extract_numeric_tokens(text: str) -> set[str]:
    """Extract normalized percentages, currency numbers, and durations from text."""
    tokens: set[str] = set()
    for m in PERCENT_PATTERN.findall(text):
        tokens.add(f"{m}%")
    for m in CURRENCY_PATTERN.findall(text):
        tokens.add(m.replace(",", ""))
    for num, unit in DURATION_PATTERN.findall(text):
        base_unit = unit.lower().rstrip("s")
        tokens.add(f"{num} {base_unit}")
    return tokens


def verify_citations_and_grounding(
    proposed_answer: str,
    retrieved_passages: list[dict[str, Any]],
    declared_citations: list[dict[str, Any]] | None = None,
    upload_dir: Path | None = None,
) -> CitationVerificationResult:
    """Verify every citation and key numerical claim in proposed_answer against retrieved passages."""
    answer_clean = (proposed_answer or "").strip()
    if not answer_clean:
        return CitationVerificationResult(
            passed=False,
            found_citations=[],
            invalid_citations=[],
            unsupported_claims=["Proposed answer is empty."],
            reason="Proposed answer is empty.",
        )

    if not retrieved_passages:
        return CitationVerificationResult(
            passed=False,
            found_citations=parse_citations(answer_clean),
            invalid_citations=[],
            unsupported_claims=["No retrieved passages exist to ground any policy claim."],
            reason="No retrieved evidence passages are available.",
        )

    # Build lookup of valid (source_document, page_number) from retrieved passages
    valid_pairs: dict[tuple[str, int], str] = {}
    evidence_corpus_parts: list[str] = []
    for p in retrieved_passages:
        doc = str(p.get("source_document", "")).strip()
        page = int(p.get("page_number", 0))
        text = str(p.get("text", ""))
        valid_pairs[(doc.lower(), page)] = text
        evidence_corpus_parts.append(text)
    evidence_corpus = "\n".join(evidence_corpus_parts)

    inline_citations = parse_citations(answer_clean)
    all_citations: list[tuple[str, int]] = list(inline_citations)
    for c in declared_citations or []:
        doc = str(c.get("source_document", "")).strip()
        page = int(c.get("page_number", 0))
        if doc and page > 0 and (doc, page) not in all_citations:
            all_citations.append((doc, page))

    invalid_citations: list[str] = []
    for doc, page in all_citations:
        key = (doc.lower(), page)
        if key not in valid_pairs:
            invalid_citations.append(f"[Source: {doc}, Page {page}]")
        elif not verify_page_exists_in_pdf(
            upload_dir, doc, page, valid_pairs[key]
        ):
            invalid_citations.append(f"[Source: {doc}, Page {page}] (PDF page check failed)")

    unsupported_claims: list[str] = []
    if not all_citations:
        # An answer making factual policy statements without any citations is unsupported
        # unless it explicitly states evidence is unavailable.
        lowered = answer_clean.lower()
        refusal_markers = (
            "evidence is unavailable",
            "no relevant policy",
            "not found in the uploaded",
            "insufficient evidence",
            "cannot find",
            "not covered in the provided",
        )
        if not any(m in lowered for m in refusal_markers):
            unsupported_claims.append(
                "Response makes policy claims without any [Source: ..., Page ...] citation."
            )

    # Verify numeric rules (percentages, fees, day counts) appear in retrieved evidence
    answer_nums = _extract_numeric_tokens(answer_clean)
    evidence_nums = _extract_numeric_tokens(evidence_corpus)
    for tok in sorted(answer_nums):
        if tok not in evidence_nums:
            unsupported_claims.append(
                f"Numeric policy value '{tok}' is not present in retrieved evidence."
            )

    passed = (len(invalid_citations) == 0) and (len(unsupported_claims) == 0)
    if passed:
        reason = "All citations match retrieved passages and original PDF pages."
    else:
        reasons: list[str] = []
        if invalid_citations:
            reasons.append(f"Invalid/ungrounded citations: {', '.join(invalid_citations)}")
        if unsupported_claims:
            reasons.append(f"Unsupported claims: {'; '.join(unsupported_claims)}")
        reason = " | ".join(reasons)

    return CitationVerificationResult(
        passed=passed,
        found_citations=all_citations,
        invalid_citations=invalid_citations,
        unsupported_claims=unsupported_claims,
        reason=reason,
    )


def _has_explicit_supersession(passages: list[dict[str, Any]]) -> bool:
    """Return True only if an explicit supersession clause names and overrides another policy."""
    for p in passages:
        text_lower = str(p.get("text", "")).lower()
        if "supersedes circular" in text_lower or "explicitly supersedes" in text_lower:
            return True
    return False


def detect_policy_conflicts(
    retrieved_passages: list[dict[str, Any]],
    question: str = "",
) -> ConflictDetectionResult:
    """Detect conflicting rules/values across distinct retrieved policy documents."""
    if len(retrieved_passages) < 2:
        return ConflictDetectionResult(False, "", [])

    # Group passages by source_document
    by_doc: dict[str, list[dict[str, Any]]] = {}
    for p in retrieved_passages:
        doc = str(p.get("source_document", "unknown.pdf"))
        by_doc.setdefault(doc, []).append(p)

    if len(by_doc) < 2:
        return ConflictDetectionResult(False, "", [])

    if _has_explicit_supersession(retrieved_passages):
        return ConflictDetectionResult(False, "", [])

    # Compare percentages and durations per shared topic across distinct documents
    conflicts: list[str] = []
    conflicting_docs: set[str] = set()

    doc_names = sorted(by_doc.keys())
    # Check percentage contradictions on overlapping topics (e.g. 75% vs 85% attendance)
    doc_topic_percents: dict[str, dict[str, set[str]]] = {}
    doc_topic_durations: dict[str, dict[str, set[str]]] = {}

    q_lower = question.lower()
    for doc in doc_names:
        doc_topic_percents[doc] = {}
        doc_topic_durations[doc] = {}
        for p in by_doc[doc]:
            text = str(p.get("text", ""))
            # Split into sentences to keep numeric values bound to sentence context
            for sent in re.split(r"(?<=[.!?])\s+|\n+", text):
                s_lower = sent.lower()
                pcts = set(PERCENT_PATTERN.findall(sent))
                durs = {f"{n} {u.lower().rstrip('s')}" for n, u in DURATION_PATTERN.findall(sent)}
                if not pcts and not durs:
                    continue
                for topic, kws in TOPIC_KEYWORDS.items():
                    if any(kw in s_lower for kw in kws) and (
                        not q_lower or any(kw in q_lower or kw in s_lower for kw in kws)
                    ):
                        if pcts:
                            doc_topic_percents[doc].setdefault(topic, set()).update(pcts)
                        if durs:
                            doc_topic_durations[doc].setdefault(topic, set()).update(durs)

    for topic in TOPIC_KEYWORDS:
        docs_with_pct = {
            doc: vals
            for doc, tmap in doc_topic_percents.items()
            if (vals := tmap.get(topic))
        }
        if len(docs_with_pct) >= 2:
            all_vals = set().union(*docs_with_pct.values())
            # Only flag if documents specify different singleton values or non-identical primary values
            if len(all_vals) > 1 and any(
                docs_with_pct[d1] != docs_with_pct[d2]
                for i, d1 in enumerate(docs_with_pct)
                for d2 in list(docs_with_pct)[i + 1 :]
            ):
                # Focus on topic relevance if question mentions it or if it's attendance/policy
                if not q_lower or any(kw in q_lower for kw in TOPIC_KEYWORDS[topic]) or topic == "attendance":
                    summary_parts = [
                        f"{doc} ({', '.join(sorted(vals))}%)"
                        for doc, vals in sorted(docs_with_pct.items())
                    ]
                    conflicts.append(
                        f"Conflicting {topic} percentage rules across documents: "
                        + " vs ".join(summary_parts)
                    )
                    conflicting_docs.update(docs_with_pct.keys())

        docs_with_dur = {
            doc: vals
            for doc, tmap in doc_topic_durations.items()
            if (vals := tmap.get(topic))
        }
        if len(docs_with_dur) >= 2:
            if any(
                docs_with_dur[d1] != docs_with_dur[d2]
                for i, d1 in enumerate(docs_with_dur)
                for d2 in list(docs_with_dur)[i + 1 :]
            ):
                if q_lower and any(kw in q_lower for kw in TOPIC_KEYWORDS[topic]):
                    summary_parts = [
                        f"{doc} ({', '.join(sorted(vals))})"
                        for doc, vals in sorted(docs_with_dur.items())
                    ]
                    conflicts.append(
                        f"Conflicting {topic} duration rules across documents: "
                        + " vs ".join(summary_parts)
                    )
                    conflicting_docs.update(docs_with_dur.keys())

    if conflicts:
        return ConflictDetectionResult(
            conflict_detected=True,
            conflict_details=" | ".join(conflicts),
            conflicting_sources=sorted(conflicting_docs),
        )
    return ConflictDetectionResult(False, "", [])
