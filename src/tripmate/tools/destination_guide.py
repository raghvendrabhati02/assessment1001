"""Module 2: Destination Knowledge Tool (RAG) wrapper."""

from __future__ import annotations

from tripmate.models import RAGSearchResult
from tripmate.rag.knowledge_base import DestinationKnowledgeBase


class DestinationGuideTool:
    """Callable wrapper exposing search_destination_guide(query: str) -> list[str]."""

    def __init__(
        self,
        knowledge_base: DestinationKnowledgeBase,
        top_k: int = 3,
        min_score: float = 0.08,
    ) -> None:
        self._kb = knowledge_base
        self._top_k = top_k
        self._min_score = min_score

    @property
    def supported_destinations(self) -> list[str]:
        """List destinations present in the ingested knowledge base."""
        return self._kb.supported_destinations()

    def search_detailed(self, query: str) -> RAGSearchResult:
        """Execute RAG search and return full chunks plus retrieval transparency metadata."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")

        return self._kb.search_detailed(
            query=query.strip(),
            top_k=self._top_k,
            min_score=self._min_score,
        )

    def search_with_scores(self, query: str) -> list[tuple[str, float]]:
        """Retrieve destination guide chunks paired with similarity scores."""
        result = self.search_detailed(query)
        return [(chunk.text, chunk.score) for chunk in result.chunks]

    def search_destination_guide(self, query: str) -> list[str]:
        """Search the destination knowledge base for relevant travel guide chunks.

        Args:
            query: A natural-language question or topic about a destination
                (e.g., visa requirements, packing tips, local customs, safety, best time).

        Returns:
            A list of the most relevant destination guide text chunks.
        """
        return [chunk.text for chunk in self.search_detailed(query).chunks]
