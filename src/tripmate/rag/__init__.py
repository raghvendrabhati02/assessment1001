"""RAG subsystem for destination knowledge ingestion and FAISS retrieval."""

from tripmate.rag.chunker import chunk_destinations_file
from tripmate.rag.embeddings import Embedder, create_embedder
from tripmate.rag.knowledge_base import DestinationKnowledgeBase

__all__ = [
    "DestinationKnowledgeBase",
    "Embedder",
    "chunk_destinations_file",
    "create_embedder",
]
