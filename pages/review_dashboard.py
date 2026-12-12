"""Page 3: Human-in-the-Loop Policy Review Dashboard."""

from __future__ import annotations

import streamlit as st

from ui_context import AppServices
from ui_styles import status_badge_html


def render(services: AppServices) -> None:
    """Render the Human Review Dashboard page."""
    st.subheader("Human Policy Review Dashboard")
    st.caption(
        "Review escalated or conflicting responses. Only human-approved or corrected "
        "answers are marked as verified."
    )

    reviewer_name = st.text_input(
        "Reviewer Name / Role",
        value="Academic Compliance Officer",
        key="reviewer_identity",
    )

    pending_cases = services.review_service.list_pending_cases()
    reviewed_cases = services.review_service.list_reviewed_cases()

    tab_pending, tab_history = st.tabs(
        [f"Pending Review ({len(pending_cases)})", f"Reviewed History ({len(reviewed_cases)})"]
    )

    with tab_pending:
        if not pending_cases:
            st.success("No pending escalation cases. All queries are resolved.")
        for case in pending_cases:
            with st.container(border=True):
                st.markdown(
                    f"**Case #{case.id}** (Query Log #{case.query_log_id}) — "
                    + status_badge_html(case.status),
                    unsafe_allow_html=True,
                )
                st.markdown(f"**Student Question:** {case.original_question}")
                st.warning(f"**Escalation Reason:** {case.escalation_reason}")
                if case.conflict_details:
                    st.info(f"**Conflict Details:** {case.conflict_details}")

                with st.expander("Original AI-Generated Proposed Response", expanded=True):
                    st.markdown(case.proposed_answer or "_No proposed answer generated._")

                if case.citations:
                    st.markdown("**Supporting Citations:**")
                    for c in case.citations:
                        st.write(f"- {c.get('citation', c)}")

                if case.retrieved_evidence:
                    with st.expander(f"Retrieved Evidence ({len(case.retrieved_evidence)} passages)"):
                        for idx, ev in enumerate(case.retrieved_evidence, start=1):
                            st.markdown(
                                f"**{idx}. {ev.get('citation', '')}** (sim={ev.get('similarity', 0):.3f})"
                            )
                            st.text(str(ev.get("text", "")))

                corrected_text = st.text_area(
                    "Corrected / Official Answer (required if clicking 'Edit & Approve Correction')",
                    value=case.proposed_answer or "",
                    key=f"corr_text_{case.id}",
                    height=130,
                )
                comments = st.text_input(
                    "Reviewer Comments",
                    placeholder="Explain verification rationale, circular resolution, or rejection note...",
                    key=f"rev_comments_{case.id}",
                )

                b1, b2, b3 = st.columns(3)
                with b1:
                    if st.button("Approve AI Answer", key=f"approve_{case.id}", type="primary", use_container_width=True):
                        services.review_service.approve_case(
                            case_id=case.id,
                            reviewer_comments=comments,
                            reviewed_by=reviewer_name,
                        )
                        st.success(f"Case #{case.id} approved.")
                        st.rerun()
                with b2:
                    if st.button("Edit & Approve Correction", key=f"correct_{case.id}", use_container_width=True):
                        try:
                            services.review_service.correct_case(
                                case_id=case.id,
                                corrected_answer=corrected_text,
                                reviewer_comments=comments,
                                reviewed_by=reviewer_name,
                            )
                            st.success(f"Case #{case.id} corrected and verified.")
                            st.rerun()
                        except ValueError as exc:
                            st.error(str(exc))
                with b3:
                    if st.button("Reject Answer", key=f"reject_{case.id}", use_container_width=True):
                        services.review_service.reject_case(
                            case_id=case.id,
                            reviewer_comments=comments,
                            reviewed_by=reviewer_name,
                        )
                        st.warning(f"Case #{case.id} rejected.")
                        st.rerun()

    with tab_history:
        if not reviewed_cases:
            st.info("No reviewed cases recorded yet.")
        for case in reviewed_cases:
            with st.container(border=True):
                source_tag = (
                    "HUMAN_CORRECTED"
                    if case.status == "CORRECTED"
                    else ("HUMAN_APPROVED" if case.status == "APPROVED" else "REJECTED")
                )
                st.markdown(
                    f"**Case #{case.id}** — "
                    + status_badge_html(
                        "APPROVED" if case.status in ("APPROVED", "CORRECTED") else "REJECTED",
                        source_tag,
                    ),
                    unsafe_allow_html=True,
                )
                st.markdown(f"**Question:** {case.original_question}")
                st.caption(
                    f"Reviewed by: {case.reviewed_by or 'Reviewer'} | "
                    f"At: {(case.reviewed_at or '')[:19].replace('T', ' ')} UTC"
                )
                if case.corrected_answer:
                    st.markdown("**Verified Corrected Answer:**")
                    st.markdown(case.corrected_answer)
                else:
                    st.markdown("**Original Proposed Answer:**")
                    st.markdown(case.proposed_answer)
                if case.reviewer_comments:
                    st.info(f"**Reviewer Comment:** {case.reviewer_comments}")

                audit_entries = services.review_service.get_audit_history(case.id)
                if audit_entries:
                    with st.expander("Audit Trail"):
                        for entry in audit_entries:
                            st.write(
                                f"- `{entry.acted_at[:19]}` | **{entry.action}** by `{entry.acted_by}`"
                                + (f" — {entry.reviewer_comments}" if entry.reviewer_comments else "")
                            )
