"""Embedding providers for FAISS vector similarity search."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Protocol, Sequence

import numpy as np

_WORD_RE = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    """Protocol for text embedding backends returning L2-normalized float32 vectors."""

    def fit(self, documents: Sequence[str]) -> None:
        """Optionally fit statistics on corpus documents."""

    def embed_documents(self, documents: Sequence[str]) -> np.ndarray:
        """Embed a sequence of documents into shape (N, D) float32 array."""

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query into shape (1, D) float32 array."""


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Normalize rows to unit L2 norm so inner product equals cosine similarity."""
    if vectors.size == 0:
        return vectors.astype(np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (vectors / norms).astype(np.float32)


class LocalTfidfEmbedder:
    """Deterministic offline TF-IDF embedder over word unigrams, bigrams, and char 4-grams."""

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._idf: np.ndarray = np.empty(0, dtype=np.float32)

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        words = _WORD_RE.findall(text.lower())
        features: list[str] = []
        for w in words:
            features.append(f"w:{w}")
            if len(w) >= 4:
                for i in range(len(w) - 3):
                    features.append(f"c:{w[i:i+4]}")
        for i in range(len(words) - 1):
            features.append(f"b:{words[i]}_{words[i+1]}")
        return features

    def fit(self, documents: Sequence[str]) -> None:
        doc_count = len(documents)
        if doc_count == 0:
            self._vocab = {}
            self._idf = np.empty(0, dtype=np.float32)
            return

        df: Counter[str] = Counter()
        for doc in documents:
            unique_tokens = set(self._tokenize(doc))
            for tok in unique_tokens:
                df[tok] += 1

        self._vocab = {tok: idx for idx, tok in enumerate(sorted(df.keys()))}
        idf = np.zeros(len(self._vocab), dtype=np.float32)
        for tok, idx in self._vocab.items():
            idf[idx] = math.log((1.0 + doc_count) / (1.0 + df[tok])) + 1.0
        self._idf = idf

    def _vectorize_one(self, text: str) -> np.ndarray:
        vec = np.zeros(len(self._vocab), dtype=np.float32)
        counts = Counter(self._tokenize(text))
        for tok, tf in counts.items():
            idx = self._vocab.get(tok)
            if idx is not None:
                # Weight whole words slightly higher than character n-grams.
                weight = 1.5 if tok.startswith("w:") else 0.75
                vec[idx] = (1.0 + math.log(tf)) * self._idf[idx] * weight
        return vec

    def embed_documents(self, documents: Sequence[str]) -> np.ndarray:
        if not self._vocab:
            self.fit(documents)
        if not self._vocab:
            return np.zeros((len(documents), 1), dtype=np.float32)
        matrix = np.vstack([self._vectorize_one(doc) for doc in documents])
        return _l2_normalize(matrix)

    def embed_query(self, query: str) -> np.ndarray:
        if not self._vocab:
            raise RuntimeError("LocalTfidfEmbedder must be fitted before embed_query.")
        vec = self._vectorize_one(query).reshape(1, -1)
        return _l2_normalize(vec)


class GeminiEmbedder:
    """Embedding backend powered by Google Gemini Embeddings API."""

    def __init__(self, api_key: str, model: str = "gemini-embedding-001") -> None:
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self._model = model

    def fit(self, documents: Sequence[str]) -> None:
        return None

    def embed_documents(self, documents: Sequence[str]) -> np.ndarray:
        response = self._client.models.embed_content(
            model=self._model,
            contents=list(documents),
        )
        vectors = np.array(
            [emb.values for emb in response.embeddings],
            dtype=np.float32,
        )
        return _l2_normalize(vectors)

    def embed_query(self, query: str) -> np.ndarray:
        response = self._client.models.embed_content(
            model=self._model,
            contents=[query],
        )
        vector = np.array([response.embeddings[0].values], dtype=np.float32)
        return _l2_normalize(vector)


class SentenceTransformerEmbedder:
    """Dense embedding backend using sentence-transformers."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)

    def fit(self, documents: Sequence[str]) -> None:
        return None

    def embed_documents(self, documents: Sequence[str]) -> np.ndarray:
        vectors = self._model.encode(list(documents), convert_to_numpy=True)
        return _l2_normalize(np.asarray(vectors, dtype=np.float32))

    def embed_query(self, query: str) -> np.ndarray:
        vector = self._model.encode([query], convert_to_numpy=True)
        return _l2_normalize(np.asarray(vector, dtype=np.float32))


def create_embedder(
    backend: str = "local_tfidf",
    api_key: str | None = None,
    model_name: str = "gemini-embedding-001",
) -> Embedder:
    """Factory for creating an embedding provider based on configuration."""
    if backend == "gemini":
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required when embedding_backend='gemini'.")
        return GeminiEmbedder(api_key=api_key, model=model_name)
    if backend == "sentence_transformer":
        return SentenceTransformerEmbedder(
            model_name=model_name if model_name != "gemini-embedding-001" else "all-MiniLM-L6-v2"
        )
    if backend == "local_tfidf":
        return LocalTfidfEmbedder()
    raise ValueError(f"Unsupported embedding backend: {backend}")
