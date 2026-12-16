"""Unit tests for Module 2: Destination Knowledge Tool (RAG + FAISS) on official data pack."""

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
        chunk_destinations_file(tmp_path / "missing_dir")


def test_rag_retrieves_all_four_official_cities() -> None:
    kb = DestinationKnowledgeBase(data_path=DEFAULT_DATA_PATH)
    tool = DestinationGuideTool(knowledge_base=kb, top_k=2, min_score=0.08)

    assert tool.supported_destinations == [
        "Bangkok, Thailand",
        "Barcelona, Spain",
        "Reykjavik, Iceland",
        "Tokyo, Japan",
    ]

    tokyo_res = tool.search_destination_guide("Tokyo visa and entry requirements")
    assert tokyo_res
    assert all("Tokyo, Japan" in chunk for chunk in tokyo_res)
    assert any("90 days" in chunk for chunk in tokyo_res)

    reykjavik_res = tool.search_destination_guide("What should I pack for Reykjavik?")
    assert reykjavik_res
    assert all("Reykjavik, Iceland" in chunk for chunk in reykjavik_res)
    assert any("waterproof and windproof" in chunk for chunk in reykjavik_res)

    bangkok_res = tool.search_destination_guide("Bangkok local customs monarchy Buddhist temples")
    assert bangkok_res
    assert all("Bangkok, Thailand" in chunk for chunk in bangkok_res)
    assert any("monarchy" in chunk for chunk in bangkok_res)

    barcelona_res = tool.search_destination_guide("Barcelona safety and health pickpocketing")
    assert barcelona_res
    assert all("Barcelona, Spain" in chunk for chunk in barcelona_res)
    assert any("pickpocketing" in chunk for chunk in barcelona_res)

    # Verify semantic search works even when no city name is mentioned
    no_city_res = tool.search_destination_guide("showering without swimwear before outdoor hot tub")
    assert no_city_res
    assert no_city_res[0].startswith("[Destination: Reykjavik, Iceland")


def test_rag_covers_all_five_topics_across_all_four_destinations() -> None:
    kb = DestinationKnowledgeBase(data_path=DEFAULT_DATA_PATH)
    tool = DestinationGuideTool(knowledge_base=kb, top_k=3, min_score=0.08)

    city_topics = [
        ("Bangkok", "Visa & Entry", "What are the visa and entry requirements for Bangkok?"),
        ("Bangkok", "Best Time to Visit", "What is the best time to visit Bangkok?"),
        ("Bangkok", "Local Customs", "What are the local customs in Bangkok?"),
        ("Bangkok", "Packing Tips", "What are packing tips for Bangkok?"),
        ("Bangkok", "Safety & Health", "What are safety and health notes for Bangkok?"),
        ("Barcelona", "Visa & Entry", "What are the visa and entry requirements for Barcelona?"),
        ("Barcelona", "Best Time to Visit", "When is the best time to visit Barcelona?"),
        ("Barcelona", "Local Customs", "What are the local customs in Barcelona?"),
        ("Barcelona", "Packing Tips", "What should I pack for Barcelona?"),
        ("Barcelona", "Safety & Health", "What are safety and health tips for Barcelona?"),
        ("Reykjavik", "Visa & Entry", "What are the visa and entry rules for Reykjavik?"),
        ("Reykjavik", "Best Time to Visit", "What is the best time to visit Reykjavik?"),
        ("Reykjavik", "Local Customs", "What are local customs in Reykjavik?"),
        ("Reykjavik", "Packing Tips", "What should I pack for Reykjavik?"),
        ("Reykjavik", "Safety & Health", "What are safety and health risks in Reykjavik?"),
        ("Tokyo", "Visa & Entry", "What are the visa and entry requirements for Tokyo?"),
        ("Tokyo", "Best Time to Visit", "What is the best time to visit Tokyo?"),
        ("Tokyo", "Local Customs", "What are local customs in Tokyo?"),
        ("Tokyo", "Packing Tips", "What are packing tips for Tokyo?"),
        ("Tokyo", "Safety & Health", "What are safety and health notes for Tokyo?"),
    ]

    for city, expected_topic, query in city_topics:
        res = tool.search_detailed(query)
        assert res.count >= 1, f"Missing result for {query}"
        assert all(c.city == city for c in res.chunks), f"Cross-city leak for {query}: {res.chunks}"
        assert expected_topic in res.retrieved_topics, f"Expected {expected_topic} for {query}, got {res.retrieved_topics}"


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
    assert scored[0][1] >= 0.08
    assert "Tokyo, Japan" in scored[0][0]


def test_rag_cross_destination_isolation() -> None:
    kb = DestinationKnowledgeBase(data_path=DEFAULT_DATA_PATH)
    tool = DestinationGuideTool(knowledge_base=kb, top_k=3, min_score=0.08)

    for city, query in [
        ("Tokyo", "What are the visa and entry requirements for Tokyo?"),
        ("Barcelona", "Do I need a visa to visit Barcelona?"),
        ("Bangkok", "What are the visa rules for Bangkok?"),
        ("Reykjavik", "What are the visa requirements for Reykjavik?"),
    ]:
        res = tool.search_detailed(query)
        assert res.count == 1
        assert all(c.city == city for c in res.chunks)
        assert res.retrieved_topics == ["Visa & Entry"]


def test_rag_unsupported_destinations_return_empty_with_status() -> None:
    kb = DestinationKnowledgeBase(data_path=DEFAULT_DATA_PATH)
    tool = DestinationGuideTool(knowledge_base=kb, top_k=3, min_score=0.08)

    for city_name, q in [
        ("Paris", "What are the visa requirements for Paris?"),
        ("Cairo", "What are the safety rules in Cairo?"),
        ("Dubai", "dubai packing tips"),
    ]:
        res = tool.search_detailed(q)
        assert res.count == 0
        assert res.chunks == []
        assert res.relevance_status == "unknown_destination"
        assert city_name in res.unknown_destinations


def test_rag_repeated_query_uses_cache() -> None:
    kb = DestinationKnowledgeBase(data_path=DEFAULT_DATA_PATH)
    first = kb.search_detailed("Bangkok local customs", top_k=3, min_score=0.08)
    second = kb.search_detailed("Bangkok local customs", top_k=3, min_score=0.08)

    assert first == second
    assert kb._cached_search.cache_info().hits >= 1
