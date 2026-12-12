"""Sentence Transformers embedding service with thread-safe model caching."""

from __future__ import annotations

import threading

from sentence_transformers import SentenceTransformer


class EmbeddingService:
    """Generates dense vector embeddings for documents and queries."""

    _instances: dict[str, SentenceTransformer] = {}
    _lock = threading.Lock()

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name

    def _get_model(self) -> SentenceTransformer:
        with self._lock:
            if self.model_name not in self._instances:
                try:
                    self._instances[self.model_name] = SentenceTransformer(
                        self.model_name,
                        local_files_only=True,
                    )
                except Exception:
                    self._instances[self.model_name] = SentenceTransformer(self.model_name)
            return self._instances[self.model_name]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document chunk strings."""
        if not texts:
            return []
        model = self._get_model()
        vectors = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vec.tolist() for vec in vectors]

    def embed_query(self, query: str) -> list[float]:
        """Embed a single student query string."""
        model = self._get_model()
        vector = model.encode(
            query,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vector.tolist()
