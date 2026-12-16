"""FAISS-backed destination knowledge base with metadata and topic-aware RAG retrieval."""

from __future__ import annotations

from functools import lru_cache
import re
from pathlib import Path

import faiss

from tripmate.models import DestinationChunk, RAGSearchResult
from tripmate.rag.chunker import TOPIC_LABELS, chunk_destinations_file
from tripmate.rag.embeddings import Embedder, LocalTfidfEmbedder

_SAFETY_KEYWORDS: tuple[str, ...] = (
    "safe",
    "safety",
    "health",
    "crime",
    "scam",
    "scams",
    "pickpocket",
    "pickpocketing",
    "bag-snatching",
    "earthquake",
    "earthquakes",
    "typhoon",
    "storms",
    "icy",
    "roads",
    "cliffs",
    "glaciers",
    "hot springs",
    "water",
    "tap water",
    "bottled",
    "filtered",
    "emergency",
    "traffic",
    "pedestrian",
    "waves",
)

_TOPIC_KEYWORDS: dict[str, tuple[str, ...]] = {
    "visa_and_entry": (
        "visa",
        "visas",
        "entry",
        "passport",
        "immigration",
        "schengen",
        "etias",
        "onward",
        "return ticket",
        "visa-free",
        "visa-on-arrival",
        "declaration",
    ),
    "best_time_to_visit": (
        "best time",
        "when to visit",
        "season",
        "seasons",
        "cool season",
        "hot season",
        "rainy season",
        "monsoon",
        "shoulder",
        "cherry blossom",
        "midnight sun",
        "northern lights",
        "crowds",
        "crowded",
    ),
    "local_customs": (
        "custom",
        "customs",
        "etiquette",
        "tipping",
        "tip",
        "service charge",
        "baksheesh",
        "culture",
        "cultural",
        "bowing",
        "queuing",
        "informal",
        "punctuality",
        "siesta",
        "meal",
        "dinner",
        "monarchy",
        "buddhist",
        "temples",
        "head",
        "feet",
        "greeting",
        "greet",
        "hot tub",
        "pool",
        "pools",
        "shower",
        "shoes",
    ),
    "packing_tips": (
        "pack",
        "packing",
        "bring",
        "luggage",
        "plug",
        "adapter",
        "voltage",
        "shoes",
        "footwear",
        "umbrella",
        "rain jacket",
        "jacket",
        "layers",
        "clothes",
        "clothing",
        "attire",
        "cover-up",
        "modest",
        "trousers",
        "skirt",
        "hat",
        "gloves",
        "waterproof",
        "windproof",
        "cooling towel",
        "portable fan",
    ),
    "safety_and_health": _SAFETY_KEYWORDS,
    "safety_notes": _SAFETY_KEYWORDS,
}

_NON_DESTINATION_WORDS = {
    "a",
    "an",
    "the",
    "my",
    "our",
    "your",
    "their",
    "this",
    "that",
    "these",
    "those",
    "what",
    "when",
    "where",
    "which",
    "who",
    "how",
    "can",
    "should",
    "would",
    "could",
    "do",
    "does",
    "is",
    "are",
    "travel",
    "trip",
    "visit",
    "visiting",
    "tourist",
    "tourists",
    "short",
    "long",
    "local",
    "general",
    "best",
    "time",
    "season",
    "seasons",
    "spring",
    "summer",
    "autumn",
    "fall",
    "winter",
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
    "visa",
    "visas",
    "entry",
    "passport",
    "custom",
    "customs",
    "etiquette",
    "packing",
    "pack",
    "safety",
    "health",
    "weather",
    "requirements",
    "tips",
    "notes",
    "guide",
    "rainy",
    "monsoon",
    "typhoon",
    "siesta",
    "schengen",
    "destination",
    "destinations",
    "cities",
    "city",
    "country",
    "countries",
    "international",
    "foreign",
    "general",
    "all",
    "any",
    "some",
    "thermal",
    "geothermal",
    "pools",
    "shrines",
    "temples",
    "restaurants",
    "transit",
    "markets",
}

_PREP_PROPER_RE = re.compile(
    r"\b(?:in|for|to|visiting|visit|about|around|near)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)"
)
_LEADING_PROPER_TOPIC_RE = re.compile(
    r"\b([A-Z][a-z]{2,})\s+(?:visa|visas|entry|customs|etiquette|packing|safety|weather|guide|trip|travel)\b"
)
_LOWER_PREP_CITY_RE = re.compile(
    r"\b(?:in|for|to|visiting|visit|about)\s+([a-z]{3,})\b"
)
_LOWER_LEADING_CITY_RE = re.compile(
    r"^([a-z]{3,})\s+(?:visa|visas|entry|customs|etiquette|packing|safety)\b"
)


class DestinationKnowledgeBase:
    """Indexes destination guide chunks in FAISS and performs metadata + topic-aware search."""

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

        self._alias_to_city: dict[str, str] = {}
        for chunk in self._chunks:
            self._alias_to_city[chunk.city.lower()] = chunk.city
            if chunk.country:
                self._alias_to_city[chunk.country.lower()] = chunk.city

        texts = [c.text for c in self._chunks]
        self._embedder.fit(texts)
        embeddings = self._embedder.embed_documents(texts)

        dim = embeddings.shape[1]
        self._index = faiss.IndexFlatIP(dim)
        self._index.add(embeddings)

        # Bounded per-instance cache for repeated RAG lookups.
        @lru_cache(maxsize=256)
        def _cached_search(
            cleaned: str,
            top_k: int,
            min_score: float,
            destination_filter: str | None,
            topic_filter: str | None,
        ) -> RAGSearchResult:
            return self._execute_search(
                cleaned=cleaned,
                top_k=top_k,
                min_score=min_score,
                destination_filter=destination_filter,
                topic_filter=topic_filter,
            )

        self._cached_search = _cached_search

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

    def _detect_destinations(self, query: str) -> tuple[set[str], list[str]]:
        """Identify indexed cities and any unrecognized destination names in the query."""
        lowered = query.lower()
        matched_cities: set[str] = {
            city
            for alias, city in self._alias_to_city.items()
            if re.search(rf"\b{re.escape(alias)}\b", lowered)
        }

        unknown: list[str] = []
        if not matched_cities:
            candidates: list[str] = []
            for pattern in (_PREP_PROPER_RE, _LEADING_PROPER_TOPIC_RE):
                candidates.extend(pattern.findall(query))
            for pattern in (_LOWER_PREP_CITY_RE, _LOWER_LEADING_CITY_RE):
                candidates.extend(pattern.findall(lowered))

            seen_unknown: set[str] = set()
            for cand in candidates:
                norm = cand.strip()
                norm_low = norm.lower()
                if not norm_low or norm_low in self._alias_to_city:
                    continue
                if all(part in _NON_DESTINATION_WORDS for part in norm_low.split()):
                    continue
                if norm_low not in seen_unknown:
                    seen_unknown.add(norm_low)
                    unknown.append(norm.title() if norm.islower() else norm)

        return matched_cities, unknown

    @staticmethod
    def _detect_topics(query: str) -> set[str]:
        """Identify destination guide topic categories requested in the query."""
        lowered = query.lower()
        matched_topics: set[str] = set()
        for category, keywords in _TOPIC_KEYWORDS.items():
            for kw in keywords:
                if " " in kw:
                    if kw in lowered:
                        matched_topics.add(category)
                        break
                elif re.search(rf"\b{re.escape(kw)}\b", lowered):
                    matched_topics.add(category)
                    break

        # Avoid mapping "customs declaration" or "packing tips and customs" incorrectly:
        # "packing" implies packing_tips; "local customs" implies local_customs.
        if "customs declaration" in lowered and "local customs" not in lowered:
            matched_topics.discard("local_customs")

        return matched_topics

    def search_detailed(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.08,
        destination_filter: str | None = None,
        topic_filter: str | None = None,
    ) -> RAGSearchResult:
        """Run FAISS search with metadata & topic filtering and return transparency metrics."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Search query must not be empty.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        return self._cached_search(
            cleaned=cleaned,
            top_k=top_k,
            min_score=min_score,
            destination_filter=destination_filter,
            topic_filter=topic_filter,
        )

    def _execute_search(
        self,
        cleaned: str,
        top_k: int,
        min_score: float,
        destination_filter: str | None,
        topic_filter: str | None,
    ) -> RAGSearchResult:
        supported = self.supported_destinations()
        matched_cities, unknown_destinations = self._detect_destinations(cleaned)
        matched_topics = self._detect_topics(cleaned)

        if destination_filter:
            filt_city = self._alias_to_city.get(destination_filter.strip().lower())
            if filt_city:
                matched_cities = {filt_city}
                unknown_destinations = []
            else:
                unknown_destinations = [destination_filter.strip()]
                matched_cities = set()

        if topic_filter:
            matched_topics = {topic_filter.strip()}

        # If the user explicitly asked about an unknown destination, do not return unrelated cities.
        if unknown_destinations and not matched_cities:
            unknown_str = ", ".join(unknown_destinations)
            return RAGSearchResult(
                query=cleaned,
                chunks=[],
                unknown_destinations=unknown_destinations,
                count=0,
                top_score=0.0,
                relevance_status="unknown_destination",
                supported_destinations=supported,
                note=(
                    f"Destination '{unknown_str}' is not in the TripMate knowledge base. "
                    f"Supported destinations: {', '.join(supported)}."
                ),
            )

        query_vec = self._embedder.embed_query(cleaned)
        scores, indices = self._index.search(query_vec, len(self._chunks))

        # First pass: collect all chunks with genuine FAISS cosine similarity scores.
        scored_chunks: list[DestinationChunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            numeric_score = round(float(score), 4)
            chunk = self._chunks[int(idx)]
            topic_label = chunk.topic or TOPIC_LABELS.get(
                chunk.category, chunk.category.replace("_", " ").title()
            )
            scored_chunks.append(
                chunk.model_copy(update={"score": numeric_score, "topic": topic_label})
            )

        # Apply strict destination metadata filtering when a supported destination is identified.
        if matched_cities:
            scored_chunks = [c for c in scored_chunks if c.city in matched_cities]

        # Apply topic-aware filtering when matching topic chunks exist above threshold.
        if matched_topics:
            topic_candidates = [
                c
                for c in scored_chunks
                if c.category in matched_topics and c.score >= min_score
            ]
            if topic_candidates:
                scored_chunks = topic_candidates

        filtered = [c for c in scored_chunks if c.score >= min_score][:top_k]

        if not filtered:
            return RAGSearchResult(
                query=cleaned,
                chunks=[],
                unknown_destinations=unknown_destinations,
                count=0,
                top_score=0.0,
                relevance_status="no_relevant_match",
                supported_destinations=supported,
                note=(
                    "No destination guide chunks met the configured similarity threshold "
                    f"({min_score:.2f})."
                ),
            )

        top_score = filtered[0].score
        if top_score >= 0.16:
            relevance_status = "high"
        elif top_score >= 0.10:
            relevance_status = "medium"
        else:
            relevance_status = "low"

        retrieved_destinations = list(
            dict.fromkeys(f"{c.city}, {c.country}" for c in filtered)
        )
        retrieved_topics = list(dict.fromkeys(c.topic for c in filtered))

        note = (
            f"Retrieved {len(filtered)} relevant chunk(s) for "
            f"{', '.join(retrieved_destinations)} ({', '.join(retrieved_topics)})."
        )
        if relevance_status == "low":
            note += " Confidence is low; answer cautiously and verify destination alignment."

        return RAGSearchResult(
            query=cleaned,
            chunks=filtered,
            retrieved_destinations=retrieved_destinations,
            retrieved_topics=retrieved_topics,
            unknown_destinations=unknown_destinations,
            count=len(filtered),
            top_score=top_score,
            relevance_status=relevance_status,
            supported_destinations=supported,
            note=note,
        )

    def search(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.08,
    ) -> list[DestinationChunk]:
        """Retrieve top-k relevant destination chunks above min_score."""
        return self.search_detailed(
            query=query,
            top_k=top_k,
            min_score=min_score,
        ).chunks
