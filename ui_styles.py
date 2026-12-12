"""Custom SaaS CSS styling and shared UI components for Campus Policy Helpdesk."""

from __future__ import annotations

import streamlit as st

SAAS_CSS = """
<style>
    /* Global layout & typography */
    .stApp {
        background-color: #F8FAFC;
        color: #0F172A;
    }
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    .block-container {
        padding-top: 1.75rem;
        padding-bottom: 3rem;
        max-width: 1180px;
    }

    /* Header banner */
    .cph-header {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
        color: #FFFFFF;
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        box-shadow: 0 6px 20px rgba(15, 23, 42, 0.12);
        margin-bottom: 1.4rem;
    }
    .cph-header h1 {
        color: #FFFFFF;
        font-size: 1.75rem;
        font-weight: 700;
        letter-spacing: 0.02em;
        margin: 0;
    }
    .cph-header p {
        color: #CBD5E1;
        font-size: 0.98rem;
        margin: 0.35rem 0 0 0;
    }

    /* SaaS Card */
    .cph-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.15rem 1.35rem;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.05);
        margin-bottom: 1rem;
    }
    .cph-kpi-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 4px solid #1E3A8A;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.05);
    }
    .cph-kpi-label {
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
        margin-bottom: 0.25rem;
    }
    .cph-kpi-value {
        font-size: 1.75rem;
        font-weight: 700;
        color: #0F172A;
    }

    /* Status Badges */
    .cph-badge {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        letter-spacing: 0.02em;
        margin-right: 0.35rem;
        margin-bottom: 0.25rem;
    }
    .badge-approved { background: #DCFCE7; color: #166534; border: 1px solid #BBF7D0; }
    .badge-escalated { background: #FEF3C7; color: #92400E; border: 1px solid #FDE68A; }
    .badge-rejected { background: #FEE2E2; color: #991B1B; border: 1px solid #FECACA; }
    .badge-human { background: #DBEAFE; color: #1E40AF; border: 1px solid #BFDBFE; }
    .badge-agent { background: #F1F5F9; color: #334155; border: 1px solid #CBD5E1; }
    .badge-conflict { background: #FFEDD5; color: #9A3412; border: 1px solid #FED7AA; }

    /* Citation pill */
    .cph-citation {
        display: inline-block;
        background: #EFF6FF;
        color: #1E3A8A;
        border: 1px solid #BFDBFE;
        border-radius: 6px;
        padding: 0.2rem 0.55rem;
        font-size: 0.82rem;
        font-weight: 600;
        margin: 0.2rem 0.35rem 0.2rem 0;
    }

    /* Sidebar brand */
    .sidebar-brand {
        padding: 0.4rem 0 0.8rem 0;
        border-bottom: 1px solid #E2E8F0;
        margin-bottom: 0.8rem;
    }
    .sidebar-brand-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #1E3A8A;
        margin: 0;
    }
    .sidebar-brand-sub {
        font-size: 0.78rem;
        color: #64748B;
        margin: 0.15rem 0 0 0;
    }
</style>
"""


def inject_saas_styles() -> None:
    """Inject global SaaS CSS theme into the Streamlit page."""
    st.markdown(SAAS_CSS, unsafe_allow_html=True)


def render_page_header(title: str = "CAMPUS POLICY HELPDESK", subtitle: str = "Your AI-powered college policy assistant.") -> None:
    """Render the consistent navy-blue SaaS header banner."""
    st.markdown(
        f"""
        <div class="cph-header">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_badge_html(status: str, answer_source: str = "") -> str:
    """Return HTML badge string for approval, escalation, or human verification status."""
    badges: list[str] = []
    if status == "APPROVED":
        badges.append('<span class="cph-badge badge-approved">APPROVED</span>')
    elif status in ("ESCALATED", "NEEDS_REVISION", "PENDING"):
        badges.append(f'<span class="cph-badge badge-escalated">{status}</span>')
    elif status == "REJECTED":
        badges.append('<span class="cph-badge badge-rejected">REJECTED</span>')
    else:
        badges.append(f'<span class="cph-badge badge-agent">{status}</span>')

    if answer_source == "AI_APPROVED":
        badges.append('<span class="cph-badge badge-agent">AI-Generated (Verified)</span>')
    elif answer_source == "HUMAN_APPROVED":
        badges.append('<span class="cph-badge badge-human">Human-Approved</span>')
    elif answer_source == "HUMAN_CORRECTED":
        badges.append('<span class="cph-badge badge-human">Human-Corrected</span>')
    elif answer_source == "PENDING_REVIEW":
        badges.append('<span class="cph-badge badge-escalated">Awaiting Human Review</span>')
    elif answer_source == "REJECTED":
        badges.append('<span class="cph-badge badge-rejected">Rejected by Reviewer</span>')

    return "".join(badges)
