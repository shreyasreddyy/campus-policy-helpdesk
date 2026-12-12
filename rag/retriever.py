"""High-level RAG retriever with citation formatting and relevance gating."""

from __future__ import annotations

from dataclasses import dataclass

from rag.embeddings import EmbeddingService
from rag.vector_store import PolicyVectorStore


@dataclass(frozen=True)
class RetrievedPassage:
    """A retrieved policy passage with similarity score and formatted citation."""

    chunk_id: str
    source_document: str
    page_number: int
    document_category: str
    upload_date: str
    text: str
    similarity: float

    @property
    def citation(self) -> str:
        """Format citation in the required [Source: doc.pdf, Page X] format."""
        return f"[Source: {self.source_document}, Page {self.page_number}]"


class PolicyRetriever:
    """Retrieves relevant passages from ChromaDB for student queries."""

    def __init__(
        self,
        vector_store: PolicyVectorStore,
        embedding_service: EmbeddingService,
        top_k: int = 8,
        min_similarity: float = 0.25,
    ) -> None:
        self.vector_store = vector_store
        self.embedding_service = embedding_service
        self.top_k = top_k
        self.min_similarity = min_similarity

    def retrieve(
        self,
        query: str,
        keywords: list[str] | None = None,
        top_k: int | None = None,
        min_similarity: float | None = None,
    ) -> list[RetrievedPassage]:
        """Retrieve relevant passages ranked by semantic + keyword relevance.

        Queries across all indexed policy documents (not hard-filtered by
        category) so that cross-document circulars and conflicting notices
        are always surfaced together.
        """
        if not query or not query.strip():
            return []
        if self.vector_store.count() == 0:
            return []

        k = top_k or self.top_k
        threshold = (
            self.min_similarity if min_similarity is None else min_similarity
        )

        search_text = query.strip()
        if keywords:
            kw_str = " ".join(k.strip() for k in keywords if k.strip())
            if kw_str:
                search_text = f"{search_text} {kw_str}"

        query_vec = self.embedding_service.embed_query(search_text)
        # Fetch extra candidates so keyword-boosted reranking keeps multi-doc coverage
        fetch_k = min(max(k * 2, 12), self.vector_store.count())
        raw_hits = self.vector_store.query(query_vec, top_k=fetch_k)

        kw_tokens = {
            tok.lower()
            for tok in (keywords or []) + query.split()
            if len(tok.strip("?,.;:!()[]")) > 2
        }

        scored: list[tuple[float, RetrievedPassage]] = []
        for hit in raw_hits:
            meta = hit["metadata"]
            text = hit["text"]
            sim = hit["similarity"]
            if sim < threshold:
                continue

            text_lower = text.lower()
            kw_hits = sum(1 for tok in kw_tokens if tok in text_lower)
            combined_score = sim + min(0.12, kw_hits * 0.02)

            passage = RetrievedPassage(
                chunk_id=str(meta.get("chunk_id", hit["chunk_id"])),
                source_document=str(meta.get("source_document", "unknown.pdf")),
                page_number=int(meta.get("page_number", 1)),
                document_category=str(meta.get("document_category", "general")),
                upload_date=str(meta.get("upload_date", "")),
                text=text,
                similarity=round(sim, 4),
            )
            scored.append((combined_score, passage))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in scored[:k]]
