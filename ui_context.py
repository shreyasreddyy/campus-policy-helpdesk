"""Shared dependency container cached across Streamlit reruns."""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from config import AppConfig, get_config
from database.db import DatabaseManager
from rag.embeddings import EmbeddingService
from rag.retriever import PolicyRetriever
from rag.vector_store import PolicyVectorStore
from services.analytics_service import AnalyticsService
from services.chat_service import ChatService
from services.document_service import DocumentService
from services.review_service import ReviewService


@dataclass
class AppServices:
    """Container holding initialized application services."""

    config: AppConfig
    db: DatabaseManager
    embedding_service: EmbeddingService
    vector_store: PolicyVectorStore
    retriever: PolicyRetriever
    document_service: DocumentService
    chat_service: ChatService
    review_service: ReviewService
    analytics_service: AnalyticsService


@st.cache_resource(show_spinner=False)
def get_app_services() -> AppServices:
    """Initialize and cache core singletons for the Streamlit session."""
    cfg = get_config()
    db = DatabaseManager(cfg.sqlite_db_path)
    embedding_service = EmbeddingService(model_name=cfg.embedding_model)
    vector_store = PolicyVectorStore(persist_directory=cfg.chroma_persist_dir)
    retriever = PolicyRetriever(
        vector_store=vector_store,
        embedding_service=embedding_service,
        top_k=cfg.retrieval_top_k,
        min_similarity=cfg.min_similarity_threshold,
    )
    document_service = DocumentService(
        db=db,
        vector_store=vector_store,
        embedding_service=embedding_service,
        config=cfg,
    )
    chat_service = ChatService(
        db=db,
        retriever=retriever,
        config=cfg,
    )
    review_service = ReviewService(db=db)
    analytics_service = AnalyticsService(db=db, vector_store=vector_store)

    return AppServices(
        config=cfg,
        db=db,
        embedding_service=embedding_service,
        vector_store=vector_store,
        retriever=retriever,
        document_service=document_service,
        chat_service=chat_service,
        review_service=review_service,
        analytics_service=analytics_service,
    )
