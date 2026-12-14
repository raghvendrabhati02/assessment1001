"""Unit tests for Module 2: Destination Knowledge Tool (RAG + FAISS)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tripmate.config import DEFAULT_DATA_PATH
from tripmate.rag.chunker import chunk_destinations_file
from tripmate.rag.knowledge_base import DestinationKnowledgeBase
from tripmate.tools.destination_guide import DestinationGuideTool


def test_chunk_destinations_preserves_context_and_splits_long_text(tmp_path: Path) -> None:
    sample = {
        "destinations": [
            {
                "city": "Kyoto",
                "country": "Japan",
                "sections": {
                    "local_customs": (
                        "First sentence about temple etiquette in Kyoto. "
                        "Second sentence explaining shoe removal at historic wooden halls. "
                        "Third sentence covering quiet voices and respectful photography."
                    )
                },
            }
        ]
    }
    data_file = tmp_path / "sample.json"
    data_file.write_text(json.dumps(sample), encoding="utf-8")

    chunks = chunk_destinations_file(data_file, max_chars=110)

    assert len(chunks) >= 2
    assert all(c.text.startswith("[Destination: Kyoto, Japan | Topic: Local Customs]") for c in chunks)


def test_chunk_destinations_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        chunk_destinations_file(tmp_path / "missing.json")


def test_rag_retrieves_relevant_chunks_for_all_four_cities() -> None:
    kb = DestinationKnowledgeBase(data_path=DEFAULT_DATA_PATH)
    tool = DestinationGuideTool(knowledge_base=kb, top_k=2, min_score=0.05)

    assert tool.supported_destinations == [
        "Tokyo, Japan",
        "Paris, France",
        "Cairo, Egypt",
        "Reykjavik, Iceland",
    ]

    tokyo_res = tool.search_destination_guide("Tokyo visa entry requirements")
    assert tokyo_res
    assert any("Tokyo, Japan" in chunk and "Visit Japan Web" in chunk for chunk in tokyo_res)

    paris_res = tool.search_destination_guide("Paris local customs Bonjour tipping")
    assert paris_res
    assert any("Paris, France" in chunk and "Bonjour" in chunk for chunk in paris_res)

    cairo_res = tool.search_destination_guide("Cairo safety bottled water guides")
    assert cairo_res
    assert any("Cairo, Egypt" in chunk and "bottled water" in chunk for chunk in cairo_res)

    reykjavik_res = tool.search_destination_guide("Reykjavik packing waterproof layers thermal pool")
    assert reykjavik_res
    assert any("Reykjavik, Iceland" in chunk for chunk in reykjavik_res)

    # Verify city-mentioned queries rank that city's chunks at the top
    tokyo_packing = tool.search_destination_guide("Tokyo packing tips local customs")
    assert tokyo_packing[0].startswith("[Destination: Tokyo, Japan")

    # Verify semantic search still works when no city name is mentioned
    no_city_res = tool.search_destination_guide("shower thoroughly without a swimsuit geothermal pools")
    assert no_city_res
    assert no_city_res[0].startswith("[Destination: Reykjavik, Iceland")


def test_rag_empty_query_raises_value_error() -> None:
    kb = DestinationKnowledgeBase(data_path=DEFAULT_DATA_PATH)
    tool = DestinationGuideTool(knowledge_base=kb)

    with pytest.raises(ValueError, match="non-empty"):
        tool.search_destination_guide("   ")


def test_rag_unrelated_query_returns_empty_list() -> None:
    kb = DestinationKnowledgeBase(data_path=DEFAULT_DATA_PATH)
    tool = DestinationGuideTool(knowledge_base=kb, top_k=3, min_score=0.08)

    res = tool.search_detailed("quantum entanglement superconductivity tensor")
    assert res.chunks == []
    assert res.count == 0
    assert res.relevance_status == "no_relevant_match"


def test_rag_search_with_scores_returns_descending_scores() -> None:
    kb = DestinationKnowledgeBase(data_path=DEFAULT_DATA_PATH)
    tool = DestinationGuideTool(knowledge_base=kb, top_k=3, min_score=0.08)

    scored = tool.search_with_scores("Tokyo visa requirements")
    assert scored
    assert scored[0][1] >= scored[-1][1]
    assert scored[0][1] > 0.20


def test_rag_destination_and_topic_isolation_for_visa_queries() -> None:
    kb = DestinationKnowledgeBase(data_path=DEFAULT_DATA_PATH)
    tool = DestinationGuideTool(knowledge_base=kb, top_k=3, min_score=0.08)

    tokyo = tool.search_detailed("What are the visa and entry requirements for Tokyo?")
    assert tokyo.count == 1
    assert tokyo.retrieved_destinations == ["Tokyo, Japan"]
    assert tokyo.retrieved_topics == ["Visa & Entry"]
    assert tokyo.relevance_status == "high"
    assert all(c.city == "Tokyo" for c in tokyo.chunks)

    paris = tool.search_detailed("Do I need a visa to visit Paris?")
    assert paris.count == 1
    assert paris.retrieved_destinations == ["Paris, France"]
    assert paris.retrieved_topics == ["Visa & Entry"]
    assert all(c.city == "Paris" for c in paris.chunks)

    cairo = tool.search_detailed("What are the visa rules for Cairo?")
    assert cairo.count == 1
    assert cairo.retrieved_destinations == ["Cairo, Egypt"]
    assert cairo.retrieved_topics == ["Visa & Entry"]
    assert all(c.city == "Cairo" for c in cairo.chunks)


def test_rag_unknown_destination_returns_empty_with_status() -> None:
    kb = DestinationKnowledgeBase(data_path=DEFAULT_DATA_PATH)
    tool = DestinationGuideTool(knowledge_base=kb, top_k=3, min_score=0.10)

    barcelona = tool.search_detailed("What are the visa requirements for Barcelona?")
    assert barcelona.count == 0
    assert barcelona.chunks == []
    assert barcelona.relevance_status == "unknown_destination"
    assert "Barcelona" in barcelona.unknown_destinations

    dubai = tool.search_detailed("dubai packing tips")
    assert dubai.count == 0
    assert dubai.relevance_status == "unknown_destination"


def test_rag_repeated_query_uses_cache() -> None:
    kb = DestinationKnowledgeBase(data_path=DEFAULT_DATA_PATH)
    first = kb.search_detailed("Cairo local customs", top_k=3, min_score=0.08)
    second = kb.search_detailed("Cairo local customs", top_k=3, min_score=0.08)

    assert first == second
    assert kb._cached_search.cache_info().hits >= 1
