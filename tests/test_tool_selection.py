"""Tests validating tool selection, error isolation, and scope handling in TripMateAgent."""

from __future__ import annotations

from datetime import date
from typing import Any

import httpx

from tripmate.agent.llm_client import LLMMessage, LLMResponse, LLMToolCall
from tripmate.agent.orchestrator import TripMateAgent
from tripmate.config import DEFAULT_DATA_PATH
from tripmate.rag.knowledge_base import DestinationKnowledgeBase
from tripmate.tools.destination_guide import DestinationGuideTool
from tripmate.tools.registry import ToolRegistry
from tripmate.tools.weather import WeatherTool


class ScriptedLLMClient:
    """Deterministic LLM stub returning scripted tool decisions and final answers."""

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[list[LLMMessage]] = []

    def generate(
        self,
        messages: list[LLMMessage],
        system_prompt: str,
        tool_declarations: list[dict[str, Any]],
    ) -> LLMResponse:
        self.calls.append(list(messages))
        if not self._responses:
            raise RuntimeError("ScriptedLLMClient ran out of scripted responses.")
        return self._responses.pop(0)


def _build_test_agent(llm_client: Any) -> TripMateAgent:
    kb = DestinationKnowledgeBase(data_path=DEFAULT_DATA_PATH)
    dest_tool = DestinationGuideTool(knowledge_base=kb, top_k=2, min_score=0.05)

    def weather_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "geocoding-api.open-meteo.com" in url:
            return httpx.Response(
                200,
                json={"results": [{"name": "Tokyo", "country": "Japan", "latitude": 35.69, "longitude": 139.69}]},
            )
        return httpx.Response(
            200,
            json={
                "daily": {
                    "temperature_2m_min": [8.5, 9.5],
                    "temperature_2m_max": [16.5, 17.5],
                    "precipitation_sum": [1.0, 2.0],
                    "weather_code": [1, 2],
                }
            },
        )

    weather_tool = WeatherTool(
        http_client=httpx.Client(transport=httpx.MockTransport(weather_handler)),
        today_fn=lambda: date(2026, 12, 14),
    )
    registry = ToolRegistry(destination_tool=dest_tool, weather_tool=weather_tool)
    return TripMateAgent(
        llm_client=llm_client,
        tool_registry=registry,
        supported_destinations=kb.supported_destinations(),
        max_steps=4,
    )


def test_single_tool_rag_selection() -> None:
    llm = ScriptedLLMClient(
        [
            LLMResponse(
                text="I need destination customs information for Bangkok.",
                tool_calls=[
                    LLMToolCall(
                        name="search_destination_guide",
                        arguments={
                            "query": "Bangkok local customs",
                            "reason": "Retrieve etiquette and temple customs for Bangkok.",
                        },
                    )
                ],
            ),
            LLMResponse(
                text="In Bangkok, dress modestly at temples and remove shoes before entering."
            ),
        ]
    )
    agent = _build_test_agent(llm)
    res = agent.run("What are the local customs in Bangkok?")

    assert res.status == "ok"
    assert [t.tool_name for t in res.tools_called] == ["search_destination_guide"]
    assert res.tools_called[0].success is True
    assert res.tools_called[0].result["retrieved_destinations"] == ["Bangkok, Thailand"]
    assert any(step.event_type == "llm_decision" for step in res.trace)
    assert any(step.event_type == "tool_call" for step in res.trace)


def test_direct_response_without_tools_and_unknown_destination() -> None:
    direct_llm = ScriptedLLMClient(
        [
            LLMResponse(
                text="TripMate covers Tokyo, Reykjavik, Bangkok, and Barcelona destination guides plus global weather."
            )
        ]
    )
    direct_agent = _build_test_agent(direct_llm)
    direct_res = direct_agent.run("What can TripMate help me with?")
    assert direct_res.status == "ok"
    assert direct_res.tools_called == []

    unknown_llm = ScriptedLLMClient(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        name="search_destination_guide",
                        arguments={
                            "query": "Paris visa requirements",
                            "reason": "Check whether Paris is in the destination knowledge base.",
                        },
                    )
                ]
            ),
            LLMResponse(
                text="TripMate does not have destination guide info for Paris. Supported guides: Bangkok, Barcelona, Reykjavik, Tokyo."
            ),
        ]
    )
    unknown_agent = _build_test_agent(unknown_llm)
    unknown_res = unknown_agent.run("What are the visa rules for Paris?")
    assert unknown_res.tools_called[0].result["relevance_status"] == "unknown_destination"
    assert unknown_res.tools_called[0].result["count"] == 0


def test_single_tool_weather_selection() -> None:
    llm = ScriptedLLMClient(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        name="get_weather_forecast",
                        arguments={"city": "Tokyo", "date_or_month": "November"},
                    )
                ]
            ),
            LLMResponse(text="Tokyo in November is typically chilly to mild (9–17°C)."),
        ]
    )
    agent = _build_test_agent(llm)
    res = agent.run("What is the weather in Tokyo in November?")

    assert res.status == "ok"
    assert [t.tool_name for t in res.tools_called] == ["get_weather_forecast"]
    assert res.tools_called[0].result["temp_range_c"] == [9.0, 17.0]


def test_multi_tool_selection_for_packing_query() -> None:
    llm = ScriptedLLMClient(
        [
            LLMResponse(
                text="Packing advice requires both the destination guide and seasonal weather.",
                tool_calls=[
                    LLMToolCall(
                        name="search_destination_guide",
                        arguments={"query": "Tokyo packing tips and customs"},
                    ),
                    LLMToolCall(
                        name="get_weather_forecast",
                        arguments={"city": "Tokyo", "date_or_month": "November"},
                    ),
                ],
            ),
            LLMResponse(
                text="Pack layered clothing for 9–17°C weather plus slip-on shoes and a coin pouch."
            ),
        ]
    )
    agent = _build_test_agent(llm)
    res = agent.run("What should I pack for Tokyo in November?")

    assert res.status == "ok"
    assert [t.tool_name for t in res.tools_called] == [
        "search_destination_guide",
        "get_weather_forecast",
    ]


def test_out_of_scope_query_invokes_no_tools() -> None:
    llm = ScriptedLLMClient(
        [
            LLMResponse(
                text="I cannot book flights or make reservations—that is outside my scope. "
                "I can help with destination guides and weather forecasts."
            )
        ]
    )
    agent = _build_test_agent(llm)
    res = agent.run("Can you book my flight to Tokyo?")

    assert res.status == "out_of_scope"
    assert res.tools_called == []
    assert "cannot book" in res.answer.lower()


def test_ambiguous_query_asks_clarification_without_tools() -> None:
    llm = ScriptedLLMClient(
        [
            LLMResponse(
                text="Which destination city and travel month are you packing for?"
            )
        ]
    )
    agent = _build_test_agent(llm)
    res = agent.run("What should I pack?")

    assert res.status == "clarification_needed"
    assert res.tools_called == []


def test_empty_and_oversized_inputs_are_rejected_cleanly() -> None:
    llm = ScriptedLLMClient([])
    agent = _build_test_agent(llm)

    empty_res = agent.run("   ")
    assert empty_res.status == "error"
    assert empty_res.tools_called == []

    long_res = agent.run("x" * 2005)
    assert long_res.status == "error"
    assert "maximum" in long_res.answer.lower()


def test_tool_argument_validation_error_is_isolated() -> None:
    llm = ScriptedLLMClient(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(name="get_weather_forecast", arguments={"city": ""})
                ]
            ),
            LLMResponse(text="Please let me know which city and month you want to check."),
        ]
    )
    agent = _build_test_agent(llm)
    res = agent.run("Check weather")

    assert len(res.tools_called) == 1
    assert res.tools_called[0].success is False
    assert any(step.event_type == "tool_error" for step in res.trace)


def test_max_steps_safeguard_returns_error_fallback() -> None:
    loop_response = LLMResponse(
        tool_calls=[
            LLMToolCall(
                name="search_destination_guide",
                arguments={"query": "Tokyo", "reason": "Look up Tokyo travel info."},
            )
        ]
    )
    llm = ScriptedLLMClient([loop_response, loop_response, loop_response, loop_response])
    agent = _build_test_agent(llm)
    res = agent.run("Tell me about Tokyo")

    assert res.status == "error"
    assert "maximum reasoning step limit" in res.answer.lower()
    assert res.trace[-1].event_type == "error_fallback"


def test_llm_provider_failure_returns_meaningful_error() -> None:
    class FailingLLM:
        def generate(self, messages, system_prompt, tool_declarations):
            raise ConnectionError("Gemini endpoint unreachable")

    agent = _build_test_agent(FailingLLM())
    res = agent.run("What are the visa rules for Tokyo?")

    assert res.status == "error"
    assert "language model" in res.answer.lower()
    assert res.trace[-1].event_type == "error_fallback"


def test_rag_retrieval_failure_is_isolated_in_trace() -> None:
    kb = DestinationKnowledgeBase(data_path=DEFAULT_DATA_PATH)
    dest_tool = DestinationGuideTool(knowledge_base=kb)

    def broken_search(query: str):
        raise RuntimeError("Corrupted FAISS index")

    dest_tool.search_detailed = broken_search  # type: ignore[method-assign]
    registry = ToolRegistry(destination_tool=dest_tool, weather_tool=WeatherTool())
    llm = ScriptedLLMClient(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        name="search_destination_guide",
                        arguments={
                            "query": "Tokyo visa",
                            "reason": "Check Tokyo visa requirements.",
                        },
                    )
                ]
            ),
            LLMResponse(text="I could not access the destination guide right now."),
        ]
    )
    agent = TripMateAgent(
        llm_client=llm,
        tool_registry=registry,
        supported_destinations=kb.supported_destinations(),
    )
    res = agent.run("What visa do I need for Tokyo?")

    assert len(res.tools_called) == 1
    assert res.tools_called[0].success is False
    assert "Corrupted FAISS index" in (res.tools_called[0].error or "")
    assert any(step.event_type == "tool_error" for step in res.trace)


def test_trace_contains_non_null_why_and_no_none_details() -> None:
    llm = ScriptedLLMClient(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        name="search_destination_guide",
                        arguments={
                            "query": "Tokyo visa requirements",
                            "reason": "Retrieve visa rules for Japan from the guide.",
                        },
                    )
                ]
            ),
            LLMResponse(text="Many nationalities enter Japan visa-free for up to 90 days."),
        ]
    )
    agent = _build_test_agent(llm)
    res = agent.run("Do I need a visa for Tokyo?")

    assert res.tools_called[0].reason == "Retrieve visa rules for Japan from the guide."
    for step in res.trace:
        for val in step.details.values():
            assert val is not None


def test_parallel_tool_execution_fanout_reduces_wall_clock_time() -> None:
    import time

    kb = DestinationKnowledgeBase(data_path=DEFAULT_DATA_PATH)
    dest_tool = DestinationGuideTool(knowledge_base=kb)
    orig_search = dest_tool.search_detailed

    def slow_rag(query: str):
        time.sleep(0.08)
        return orig_search(query)

    dest_tool.search_detailed = slow_rag  # type: ignore[method-assign]

    def slow_weather(request: httpx.Request) -> httpx.Response:
        time.sleep(0.04)
        url = str(request.url)
        if "geocoding-api.open-meteo.com" in url:
            return httpx.Response(
                200,
                json={"results": [{"name": "Tokyo", "country": "Japan", "latitude": 35.69, "longitude": 139.69}]},
            )
        return httpx.Response(
            200,
            json={"daily": {"temperature_2m_min": [8.0], "temperature_2m_max": [16.0], "precipitation_sum": [1.0], "weather_code": [1]}},
        )

    weather_tool = WeatherTool(
        http_client=httpx.Client(transport=httpx.MockTransport(slow_weather)),
        today_fn=lambda: date(2026, 12, 14),
    )
    registry = ToolRegistry(destination_tool=dest_tool, weather_tool=weather_tool)
    llm = ScriptedLLMClient(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        name="search_destination_guide",
                        arguments={"query": "Tokyo packing tips", "reason": "Get Tokyo packing tips."},
                    ),
                    LLMToolCall(
                        name="get_weather_forecast",
                        arguments={"city": "Tokyo", "date_or_month": "November", "reason": "Get November weather."},
                    ),
                ]
            ),
            LLMResponse(text="Pack layers and slip-on shoes."),
        ]
    )
    agent = TripMateAgent(
        llm_client=llm,
        tool_registry=registry,
        supported_destinations=kb.supported_destinations(),
    )
    res = agent.run("What should I pack for Tokyo in November?")

    assert len(res.tools_called) == 2
    sum_tool_ms = sum(t.duration_ms for t in res.tools_called)
    # Parallel fan-out runs both ~80ms tools concurrently, so total duration < sum of tool durations
    assert res.total_duration_ms < sum_tool_ms


def test_gemini_retry_recovers_from_transient_503(monkeypatch) -> None:
    from tripmate.agent.llm_client import GeminiLLMClient

    client = GeminiLLMClient.__new__(GeminiLLMClient)
    client._model_name = "gemini-3.5-flash-lite"
    client._temperature = 0.2
    client._max_retries = 2

    attempts = {"count": 0}

    class _FakeModels:
        def generate_content(self, **kwargs):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise RuntimeError("503 UNAVAILABLE")
            return "ok"

    class _FakeGenaiClient:
        models = _FakeModels()

    client._client = _FakeGenaiClient()
    monkeypatch.setattr("tripmate.agent.llm_client.time.sleep", lambda s: None)

    assert client._generate_with_retry(contents=[], config={}) == "ok"
    assert attempts["count"] == 2
