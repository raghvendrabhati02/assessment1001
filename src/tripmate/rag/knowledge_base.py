"""FAISS-backed destination knowledge base for semantic RAG retrieval."""

from __future__ import annotations

from pathlib import Path
import re

import faiss

from tripmate.models import DestinationChunk
from tripmate.rag.chunker import chunk_destinations_file
from tripmate.rag.embeddings import Embedder, LocalTfidfEmbedder


class DestinationKnowledgeBase:
    """Indexes destination guide chunks in FAISS and performs similarity search."""

    def __init__(
        self,
        data_path: Path,
        embedder: Embedder | None = None,
        max_chars: int = 550,
    ) -> None:
        self._data_path = data_path
        self._embedder: Embedder = embedder or LocalTfidfEmbedder()
        self._chunks: list[DestinationChunk] = chunk_destinations_file(
            data_path=data_path,
            max_chars=max_chars,
        )
        if not self._chunks:
            raise ValueError(f"No destination chunks produced from {data_path}")

        texts = [c.text for c in self._chunks]
        self._embedder.fit(texts)
        embeddings = self._embedder.embed_documents(texts)

        dim = embeddings.shape[1]
        self._index = faiss.IndexFlatIP(dim)
        self._index.add(embeddings)

    @property
    def chunks(self) -> list[DestinationChunk]:
        """Return all indexed chunks."""
        return list(self._chunks)

    def supported_destinations(self) -> list[str]:
        """Return unique supported destination names in ingestion order."""
        seen: dict[str, None] = {}
        for chunk in self._chunks:
            seen[f"{chunk.city}, {chunk.country}"] = None
        return list(seen.keys())

    def search(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.05,
    ) -> list[DestinationChunk]:
        """Retrieve top-k relevant destination chunks above min_score."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Search query must not be empty.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        k = min(len(self._chunks), max(top_k * 3, top_k))
        query_vec = self._embedder.embed_query(cleaned)
        scores, indices = self._index.search(query_vec, k)

        lowered_query = cleaned.lower()
        mentioned_cities = {
            chunk.city.lower()
            for chunk in self._chunks
            if re.search(rf"\b{re.escape(chunk.city.lower())}\b", lowered_query)
        }

        candidates: list[DestinationChunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            numeric_score = float(score)
            if numeric_score < min_score:
                continue
            chunk = self._chunks[int(idx)]
            boosted_score = numeric_score + (
                0.2 if chunk.city.lower() in mentioned_cities else 0.0
            )
            candidates.append(
                chunk.model_copy(update={"score": round(boosted_score, 4)})
            )

        candidates.sort(key=lambda c: c.score, reverse=True)
        return candidates[:top_k]
