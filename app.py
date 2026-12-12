"""Main Streamlit entrypoint for Campus Policy Helpdesk."""

from __future__ import annotations

import streamlit as st

import config  # noqa: F401 - ensures CrewAI/runtime env vars are configured before imports
from config import AppConfig
from pages import about, analytics, document_management, review_dashboard, student_chat
from ui_context import get_app_services
from ui_styles import inject_saas_styles, render_page_header

st.set_page_config(
    page_title="Campus Policy Helpdesk",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    inject_saas_styles()
    services = get_app_services()

    pending_count = len(services.review_service.list_pending_cases())
    doc_count = len(services.document_service.list_documents())
    chunk_count = services.vector_store.count()

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-brand-title">🎓 CAMPUS POLICY HELPDESK</div>
                <div class="sidebar-brand-sub">Multi-Agent RAG & Compliance System</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        nav_options = [
            "Student Chat",
            "Document Management",
            f"Human Review ({pending_count})" if pending_count else "Human Review",
            "Analytics Dashboard",
            "About Project",
        ]
        selected = st.radio(
            "Navigation",
            options=nav_options,
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown("**System Status**")
        if AppConfig.has_gemini_api_key():
            st.success("Gemini API: Configured")
        else:
            st.error("Gemini API: Missing Key")
        st.caption(f"Indexed PDFs: {doc_count} | Chunks: {chunk_count}")
        st.caption(f"Pending Reviews: {pending_count}")

    render_page_header(
        title="CAMPUS POLICY HELPDESK",
        subtitle="Your AI-powered college policy assistant.",
    )

    if selected == "Student Chat":
        student_chat.render(services)
    elif selected == "Document Management":
        document_management.render(services)
    elif selected.startswith("Human Review"):
        review_dashboard.render(services)
    elif selected == "Analytics Dashboard":
        analytics.render(services)
    else:
        about.render(services)


if __name__ == "__main__":
    main()
