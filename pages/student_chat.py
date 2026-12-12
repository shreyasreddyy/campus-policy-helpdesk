"""Page 1: Student Chat interface with citations, evidence, and agent logs."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from agents.crew import MissingAPIKeyError
from config import AppConfig
from ui_context import AppServices
from ui_styles import status_badge_html

SUGGESTED_QUESTIONS = [
    "What is the minimum attendance requirement?",
    "What are the library borrowing rules?",
    "How can I apply for a scholarship?",
    "What happens if I miss an internal examination?",
]


def _render_response_card(item: dict[str, Any]) -> None:
    """Render a persisted or freshly generated helpdesk response card."""
    status = item["review_status"]
    answer_source = item["answer_source"]
    badges = status_badge_html(status, answer_source)

    conflict_badge = (
        '<span class="cph-badge badge-conflict">POLICY CONFLICT DETECTED</span>'
        if item.get("conflict_detected")
        else ""
    )
    cat_badge = (
        f'<span class="cph-badge badge-agent">'
        f'Category: {html.escape(str(item.get("detected_category", "general")).title())}</span>'
    )

    st.markdown(f"{badges} {conflict_badge} {cat_badge}", unsafe_allow_html=True)

    # Answer body: never show unverified proposed answers as official answers
    if status == "APPROVED":
        st.markdown(item["final_answer"])
    elif status == "REJECTED":
        st.error(item["final_answer"])
    else:
        st.warning(
            "**Escalated for Human Policy Review** — This response has not been "
            "auto-approved as an official college policy answer.\n\n"
            f"**Reason:** {item.get('escalation_reason') or item.get('reason', 'Requires reviewer verification.')}"
        )
        if item.get("conflict_detected") and item.get("conflict_details"):
            st.info(f"**Conflict Summary:** {item['conflict_details']}")
        if item.get("proposed_answer"):
            with st.expander("View Unverified AI Draft (Pending Human Review)", expanded=False):
                st.markdown(item["proposed_answer"])

    # Participating Agents
    agent_logs = item.get("agent_logs") or []
    if agent_logs:
        agents_html = " ".join(
            f'<span class="cph-badge badge-agent">✓ {html.escape(str(log.get("agent", "")))}</span>'
            for log in agent_logs
        )
        st.markdown(
            f"<div style='margin-top:0.4rem;'><strong>Participating Agents:</strong> {agents_html}</div>",
            unsafe_allow_html=True,
        )

    # Citations & Page Numbers
    citations = item.get("citations") or []
    if citations:
        pills = []
        pages = set()
        for c in citations:
            cit_text = html.escape(str(c.get("citation") or f"[Source: {c.get('source_document')}, Page {c.get('page_number')}]"))
            pills.append(f'<span class="cph-citation">{cit_text}</span>')
            if c.get("page_number"):
                pages.add(str(c["page_number"]))
        st.markdown(
            f"<div style='margin-top:0.5rem;'><strong>Citations:</strong> {''.join(pills)}</div>",
            unsafe_allow_html=True,
        )
        if pages:
            st.caption(f"Referenced page numbers: {', '.join(sorted(pages, key=lambda x: int(x) if x.isdigit() else 0))}")

    # Evidence Passages
    evidence = item.get("retrieved_evidence") or []
    if evidence:
        with st.expander(f"Relevant Evidence Passages ({len(evidence)} retrieved)", expanded=False):
            for idx, ev in enumerate(evidence, start=1):
                cit = ev.get("citation") or f"[Source: {ev.get('source_document')}, Page {ev.get('page_number')}]"
                sim = ev.get("similarity", 0.0)
                st.markdown(f"**Passage {idx}** — `{cit}` (Similarity: `{sim:.3f}`)")
                st.text(str(ev.get("text", "")))
                if idx < len(evidence):
                    st.divider()

    # Agent Execution Logs
    if agent_logs:
        with st.expander("Agent Execution & Handoff Logs", expanded=False):
            for log in agent_logs:
                st.markdown(
                    f"**Step {log.get('step')}: {log.get('agent')}** "
                    f"(`{log.get('status')}`, `{log.get('duration_ms', 0)} ms`)"
                )
                st.caption(str(log.get("output_summary", "")))
                if log.get("payload"):
                    st.json(log["payload"], expanded=False)


def render(services: AppServices) -> None:
    """Render the Student Chat page."""
    st.subheader("Ask a Campus Policy Question")

    if not AppConfig.has_gemini_api_key():
        st.warning(
            "**Gemini API Key Not Configured:** Add `GEMINI_API_KEY=your_key` to your `.env` "
            "file (see `.env.example`) and restart the app to enable the three CrewAI agents. "
            "Document indexing, human review, and analytics remain accessible."
        )

    docs_count = services.vector_store.count()
    if docs_count == 0:
        st.info(
            "No policy documents are currently indexed in ChromaDB. Go to "
            "**Document Management** in the sidebar to upload PDFs or load the fictional sample policies."
        )

    st.markdown("**Suggested Questions:**")
    cols = st.columns(2)
    selected_prompt: str | None = None
    for idx, q in enumerate(SUGGESTED_QUESTIONS):
        with cols[idx % 2]:
            if st.button(q, key=f"suggested_q_{idx}", use_container_width=True):
                selected_prompt = q

    user_input = st.chat_input("Type your college policy question here...")
    active_question = selected_prompt or user_input

    if active_question:
        with st.chat_message("user"):
            st.markdown(active_question)

        with st.chat_message("assistant"):
            with st.spinner("Running Query Agent → Policy Agent (ChromaDB) → Review Agent..."):
                try:
                    response = services.chat_service.ask_question(active_question)
                    _render_response_card(response)
                except MissingAPIKeyError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"Agent pipeline encountered an error: {exc}")

    # Persistent Conversation History from SQLite
    history = services.chat_service.get_history(limit=25)
    if history:
        st.markdown("---")
        st.markdown("### Conversation History")
        st.caption(
            "Persisted in SQLite. Responses updated by a Human Reviewer automatically reflect here."
        )
        for record in history:
            with st.container(border=True):
                st.markdown(f"**Q #{record.id}:** {record.question}")
                _render_response_card(
                    {
                        "review_status": record.review_status,
                        "answer_source": record.answer_source,
                        "conflict_detected": record.conflict_detected,
                        "conflict_details": record.conflict_details,
                        "detected_category": record.detected_category,
                        "final_answer": record.final_answer,
                        "proposed_answer": record.proposed_answer,
                        "escalation_reason": record.escalation_reason,
                        "citations": record.citations,
                        "retrieved_evidence": record.retrieved_evidence,
                        "agent_logs": record.agent_logs,
                    }
                )
