"""Page 5: Project Overview, Architecture, and Multi-Agent Workflow."""

from __future__ import annotations

import streamlit as st

from ui_context import AppServices


def render(services: AppServices) -> None:
    """Render the About Project page."""
    st.subheader("About Campus Policy Helpdesk")

    st.markdown(
        """
        **Campus Policy Helpdesk** is an end-to-end multi-agent Retrieval-Augmented Generation (RAG)
        application designed to answer student inquiries accurately using uploaded university policy PDFs.
        Every answer is strictly grounded in retrieved document chunks with verifiable page citations,
        automated conflict detection across circulars, and Human-in-the-Loop compliance review.
        """
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Project Objectives")
        st.markdown(
            """
            - Answer student policy questions across attendance, exams, library, scholarships, and fees.
            - Ground every factual claim in uploaded PDFs using `[Source: document.pdf, Page X]` citations.
            - Prevent hallucinations: never invent percentages, dates, fees, or rules.
            - Detect contradictions across circulars and escalate to human reviewers rather than guessing.
            - Maintain full SQLite audit trails and live operational analytics.
            """
        )

    with c2:
        st.markdown("#### Technology Stack")
        st.markdown(
            """
            - **Frontend:** Streamlit + Custom SaaS Styling + Plotly Analytics
            - **Multi-Agent Orchestration:** CrewAI (Sequential Structured Handoffs)
            - **Language Model:** Google Gemini API (`gemini-3.5-flash-lite`)
            - **PDF Processing & Splitting:** PyMuPDF + LangChain `RecursiveCharacterTextSplitter`
            - **Embeddings & Vector Store:** Sentence Transformers (`all-MiniLM-L6-v2`) + ChromaDB
            - **Persistence:** SQLite (`documents`, `query_logs`, `review_cases`, `review_audit_history`)
            - **Deployment:** Docker & Docker Compose
            """
        )

    st.markdown("---")
    st.markdown("#### Three CrewAI Agent Responsibilities")
    a1, a2, a3 = st.columns(3)
    with a1:
        with st.container(border=True):
            st.markdown("##### 1. Query Agent")
            st.caption("Role: Student Query Classifier")
            st.markdown(
                "Classifies the student's question into `attendance`, `examination`, `library`, "
                "`scholarship`, `fees`, or `general`, summarizes intent, and extracts search keywords."
            )
    with a2:
        with st.container(border=True):
            st.markdown("##### 2. Policy Agent")
            st.caption("Role: College Policy Research Specialist")
            st.markdown(
                "Queries ChromaDB via `search_campus_policies`, retrieves top-k passages with "
                "document/page metadata, drafts a strictly grounded answer, and flags gaps or conflicts."
            )
    with a3:
        with st.container(border=True):
            st.markdown("##### 3. Review Agent")
            st.caption("Role: Policy Verification & Compliance Reviewer")
            st.markdown(
                "Audits citations against retrieved chunks and PDF pages, detects unsupported numeric "
                "claims or conflicting circulars, and outputs `APPROVED`, `NEEDS_REVISION`, or `ESCALATED`."
            )

    st.markdown("---")
    st.markdown("#### RAG & Multi-Agent Architecture Diagram")
    st.code(
        """Student Question
      |
      v
   Query Agent  (Intent, Category, Search Keywords)
      |
      v
   Policy Agent <---> ChromaDB RAG (PyMuPDF + 800/150 Chunks + MiniLM Embeddings)
      |
      v
   Review Agent (Citation Audit + Conflict Detection + Compliance Gate)
      |
      v
   Decision
   /       \\
Approved   Escalated / Needs Revision
  |           |
Student     Human Reviewer Dashboard (SQLite Audit Trail)
Answer        |
          Correction / Approval / Rejection""",
        language="text",
    )

    st.markdown("#### Human-in-the-Loop Review Workflow")
    st.markdown(
        """
        1. When evidence is missing, citations fail verification, or two circulars contradict each other,
           the Review Agent marks the case `ESCALATED` and persists it to SQLite.
        2. The Human Reviewer inspects the original question, proposed AI response, retrieved passages,
           and escalation reason in the **Human Review** dashboard.
        3. The reviewer can **Approve**, **Edit & Correct**, or **Reject** the response with comments.
        4. All decisions are recorded in an immutable audit table and reflected in the Student Chat history.
        """
    )
