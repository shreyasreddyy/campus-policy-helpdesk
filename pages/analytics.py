"""Page 4: Live Analytics Dashboard built from SQLite and ChromaDB data."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from ui_context import AppServices


def render(services: AppServices) -> None:
    """Render the Analytics Dashboard page."""
    st.subheader("System Analytics & Agent Telemetry")
    st.caption("All charts and KPIs are computed directly from live SQLite and ChromaDB records.")

    metrics = services.analytics_service.get_dashboard_metrics()

    # Row 1 KPIs
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Questions Asked", metrics["total_questions"])
    k2.metric("Approved Answers", metrics["approved_answers"])
    k3.metric("Pending Escalations", metrics["escalated_questions"])
    k4.metric("Rejected Answers", metrics["rejected_answers"])

    # Row 2 KPIs
    k5, k6, k7, k8 = st.columns(4)
    k5.metric("Uploaded Documents", metrics["total_uploaded_documents"])
    k6.metric("Indexed Chunks (ChromaDB)", metrics["total_indexed_chunks"])
    k7.metric("Conflicts Detected", metrics["conflicts_detected"])
    k8.metric("Avg Pipeline Latency (ms)", metrics["avg_pipeline_ms"])

    st.markdown("---")
    c_left, c_right = st.columns(2)

    with c_left:
        st.markdown("#### Most Frequently Asked Categories")
        cat_data = metrics["category_breakdown"]
        if cat_data:
            df_cat = pd.DataFrame(
                [{"Category": k.title(), "Questions": v} for k, v in cat_data.items()]
            ).sort_values("Questions", ascending=False)
            fig_cat = px.bar(
                df_cat,
                x="Category",
                y="Questions",
                color="Category",
                color_discrete_sequence=["#1E3A8A", "#2563EB", "#3B82F6", "#0EA5E9", "#6366F1", "#64748B"],
            )
            fig_cat.update_layout(showlegend=False, margin=dict(t=20, b=20, l=10, r=10))
            st.plotly_chart(fig_cat, use_container_width=True)
        else:
            st.info("No questions asked yet to chart category breakdown.")

    with c_right:
        st.markdown("#### Verification & Review Status Breakdown")
        status_data = metrics["status_breakdown"]
        if status_data:
            df_status = pd.DataFrame(
                [{"Status": k, "Count": v} for k, v in status_data.items()]
            )
            fig_status = px.pie(
                df_status,
                names="Status",
                values="Count",
                hole=0.45,
                color="Status",
                color_discrete_map={
                    "APPROVED": "#16A34A",
                    "ESCALATED": "#D97706",
                    "NEEDS_REVISION": "#EA580C",
                    "REJECTED": "#DC2626",
                },
            )
            fig_status.update_layout(margin=dict(t=20, b=20, l=10, r=10))
            st.plotly_chart(fig_status, use_container_width=True)
        else:
            st.info("No verification outcomes recorded yet.")

    st.markdown("#### Agent Processing Statistics")
    agent_stats = metrics["agent_stats"]
    if agent_stats:
        df_agents = pd.DataFrame(agent_stats)
        fig_agents = px.bar(
            df_agents,
            x="agent",
            y="avg_duration_ms",
            text="executions",
            labels={"agent": "Agent", "avg_duration_ms": "Avg Processing Time (ms)"},
            color_discrete_sequence=["#1E3A8A"],
        )
        fig_agents.update_traces(texttemplate="Runs: %{text}", textposition="outside")
        fig_agents.update_layout(margin=dict(t=20, b=20, l=10, r=10))
        st.plotly_chart(fig_agents, use_container_width=True)
        st.dataframe(df_agents, use_container_width=True, hide_index=True)
    else:
        st.info("Agent execution statistics will appear after the first student query.")
