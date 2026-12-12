"""ChromaDB vector store wrapper for persistent policy chunk storage."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings

from rag.text_splitter import DocumentChunk


class PolicyVectorStore:
    """Manages ChromaDB collection operations for policy chunks."""

    COLLECTION_NAME = "campus_policies"

    def __init__(self, persist_directory: str | Path) -> None:
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> int:
        """Upsert document chunks and their embeddings into ChromaDB."""
        if not chunks:
            return 0
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings.")

        ids = [chunk.chunk_id for chunk in chunks]
        documents = [chunk.text for chunk in chunks]
        metadatas = [chunk.to_metadata() for chunk in chunks]

        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        return len(chunks)

    def delete_document(self, source_document: str) -> int:
        """Delete all vectors belonging to a specific source document."""
        existing = self._collection.get(
            where={"source_document": source_document},
            include=[],
        )
        ids = existing.get("ids", [])
        if ids:
            self._collection.delete(ids=ids)
        return len(ids)

    def count(self) -> int:
        """Return total number of indexed chunks in the collection."""
        return self._collection.count()

    def get_document_chunk_count(self, source_document: str) -> int:
        """Return number of chunks indexed for a specific document."""
        existing = self._collection.get(
            where={"source_document": source_document},
            include=[],
        )
        return len(existing.get("ids", []))

    def has_document(self, source_document: str) -> bool:
        """Return True if at least one chunk exists for source_document."""
        return self.get_document_chunk_count(source_document) > 0

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 8,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Query ChromaDB for top-k most similar policy chunks."""
        total = self.count()
        if total == 0:
            return []

        n_results = min(top_k, total)
        kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        raw = self._collection.query(**kwargs)
        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]

        results: list[dict[str, Any]] = []
        for chunk_id, text, meta, dist in zip(ids, docs, metas, dists):
            similarity = max(0.0, 1.0 - float(dist))
            results.append(
                {
                    "chunk_id": chunk_id,
                    "text": text,
                    "metadata": meta or {},
                    "distance": float(dist),
                    "similarity": similarity,
                }
            )
        return results
