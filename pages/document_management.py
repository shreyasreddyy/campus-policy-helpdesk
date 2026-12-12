"""Page 2: Admin Document Management for PDF upload, indexing, and ChromaDB sync."""

from __future__ import annotations

import streamlit as st

from rag.document_loader import PDFValidationError
from services.document_service import DuplicateDocumentError
from ui_context import AppServices

CATEGORY_OPTIONS = [
    "auto-detect",
    "attendance",
    "examination",
    "library",
    "scholarship",
    "fees",
    "general",
]


def render(services: AppServices) -> None:
    """Render the Admin Document Management page."""
    st.subheader("Admin Document Management")
    st.caption(
        "Upload college policy PDFs, monitor ChromaDB indexing status, prevent duplicate uploads, "
        "and manage vector synchronization."
    )

    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.markdown("#### Upload Policy PDFs")
        selected_cat = st.selectbox(
            "Document Category",
            options=CATEGORY_OPTIONS,
            help="Choose 'auto-detect' to infer category from filename and document text.",
        )
        uploaded_files = st.file_uploader(
            "Select one or more PDF files",
            type=["pdf"],
            accept_multiple_files=True,
        )
        if st.button("Upload & Index Selected PDFs", type="primary", disabled=not uploaded_files):
            cat_arg = None if selected_cat == "auto-detect" else selected_cat
            for uf in uploaded_files or []:
                try:
                    res = services.document_service.ingest_pdf_bytes(
                        pdf_bytes=uf.getvalue(),
                        filename=uf.name,
                        document_category=cat_arg,
                    )
                    st.success(res.message)
                except DuplicateDocumentError as exc:
                    st.warning(str(exc))
                except PDFValidationError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"Unexpected error indexing '{uf.name}': {exc}")

    with col_right:
        st.markdown("#### Quick Load Sample Policies")
        st.caption(
            "Load fictional demonstration PDFs from `sample_documents/` for immediate testing."
        )
        if st.button("Load 4 Core Sample Policies", use_container_width=True):
            core_files = [
                "attendance_policy.pdf",
                "examination_rules.pdf",
                "library_policy.pdf",
                "scholarship_guidelines.pdf",
            ]
            for name in core_files:
                path = services.config.sample_docs_dir / name
                try:
                    res = services.document_service.ingest_pdf_file(path)
                    st.success(res.message)
                except DuplicateDocumentError:
                    st.info(f"Already indexed: {name}")
                except Exception as exc:
                    st.error(f"{name}: {exc}")

        if st.button("Load Conflicting Attendance Circulars (Demo)", use_container_width=True):
            conflict_files = [
                "circular_attendance_update_a.pdf",
                "circular_attendance_update_b.pdf",
            ]
            for name in conflict_files:
                path = services.config.sample_docs_dir / name
                try:
                    res = services.document_service.ingest_pdf_file(path)
                    st.success(res.message)
                except DuplicateDocumentError:
                    st.info(f"Already indexed: {name}")
                except Exception as exc:
                    st.error(f"{name}: {exc}")

    st.markdown("---")
    total_chunks = services.vector_store.count()
    docs = services.document_service.list_documents()

    m1, m2 = st.columns(2)
    m1.metric("Uploaded Documents", len(docs))
    m2.metric("Total Indexed Vectors (ChromaDB)", total_chunks)

    st.markdown("#### Indexed Policy Documents")
    if not docs:
        st.info("No documents uploaded yet.")
        return

    for doc in docs:
        with st.container(border=True):
            c1, c2, c3, c4, c5 = st.columns([3, 1.5, 1.5, 1, 1.5])
            with c1:
                st.markdown(f"**{doc.filename}**")
                st.caption(f"Uploaded: {doc.upload_date[:19].replace('T', ' ')} UTC")
                if doc.error_message:
                    st.error(doc.error_message)
            with c2:
                st.write(f"Category: `{doc.document_category}`")
                st.caption(f"Pages: {doc.total_pages}")
            with c3:
                st.write(f"Status: **{doc.processing_status}**")
                st.caption(f"Chunks: {doc.chunk_count}")
            with c4:
                if st.button("Re-index", key=f"reindex_{doc.filename}", use_container_width=True):
                    try:
                        res = services.document_service.reindex_document(doc.filename)
                        st.success(res.message)
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Re-index failed: {exc}")
            with c5:
                if st.button("Delete", key=f"delete_{doc.filename}", use_container_width=True):
                    _, removed_vecs = services.document_service.delete_document(doc.filename)
                    st.success(f"Deleted '{doc.filename}' and removed {removed_vecs} vectors from ChromaDB.")
                    st.rerun()
