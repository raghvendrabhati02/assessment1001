"""End-to-end integration test for multi-tool reasoning, trace generation, and JSONL logging."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import httpx

from tripmate.agent.llm_client import LLMMessage, LLMResponse, LLMToolCall
from tripmate.agent.orchestrator import TripMateAgent
from tripmate.config import DEFAULT_DATA_PATH
from tripmate.logging_config import configure_logging
from tripmate.rag.knowledge_base import DestinationKnowledgeBase
from tripmate.tools.destination_guide import DestinationGuideTool
from tripmate.tools.registry import ToolRegistry
from tripmate.tools.weather import WeatherTool


class MultiToolSynthesizingLLM:
    """Simulates a two-turn ReAct LLM that reads actual tool outputs to synthesize its answer."""

    def generate(
        self,
        messages: list[LLMMessage],
        system_prompt: str,
        tool_declarations: list[dict[str, Any]],
    ) -> LLMResponse:
        assert "search_destination_guide" in {d["name"] for d in tool_declarations}
        assert "get_weather_forecast" in {d["name"] for d in tool_declarations}

        tool_messages = [m for m in messages if m.role == "tool"]
        if not tool_messages:
            return LLMResponse(
                text="Fetching both Tokyo packing/customs tips and November weather.",
                tool_calls=[
                    LLMToolCall(
                        name="search_destination_guide",
                        arguments={"query": "Tokyo packing tips customs"},
                        reason="Retrieve destination-specific packing rules and cultural context.",
                    ),
                    LLMToolCall(
                        name="get_weather_forecast",
                        arguments={"city": "Tokyo", "date_or_month": "November"},
                        reason="Check seasonal November temperatures and rainfall.",
                    ),
                ],
            )

        guide_payload = next(
            m.tool_result for m in tool_messages if m.tool_name == "search_destination_guide"
        )
        weather_payload = next(
            m.tool_result for m in tool_messages if m.tool_name == "get_weather_forecast"
        )
        assert guide_payload is not None and weather_payload is not None

        chunks = guide_payload["chunks"]
        t_min, t_max = weather_payload["temp_range_c"]
        conditions = weather_payload["conditions"]

        synthesized = (
            f"For Tokyo in November, expect {conditions} (historical seasonal climatology) "
            f"with temperatures around {t_min}°C to {t_max}°C. Pack layered clothing and "
            "comfortable walking shoes for travel on foot and via train stations. "
            f"Based on the Tokyo destination guide ({len(chunks)} retrieved section(s)), "
            "also remember bowing, quiet train etiquette, and removing shoes at homes/traditional inns."
        )
        return LLMResponse(text=synthesized)


def test_end_to_end_multi_tool_packing_flow_with_trace_and_logs(tmp_path: Path) -> None:
    log_file = tmp_path / "traces.jsonl"
    logger = configure_logging(level="INFO", trace_log_file=log_file)

    kb = DestinationKnowledgeBase(data_path=DEFAULT_DATA_PATH)
    dest_tool = DestinationGuideTool(knowledge_base=kb, top_k=2, min_score=0.05)

    def open_meteo_mock(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "geocoding-api.open-meteo.com" in url:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"name": "Tokyo", "country": "Japan", "latitude": 35.69, "longitude": 139.69}
                    ]
                },
            )
        if "archive-api.open-meteo.com/v1/archive" in url:
            return httpx.Response(
                200,
                json={
                    "daily": {
                        "temperature_2m_min": [8.0, 9.0, 10.0],
                        "temperature_2m_max": [16.0, 17.0, 18.0],
                        "precipitation_sum": [2.0, 0.0, 4.0],
                        "weather_code": [1, 1, 2],
                    }
                },
            )
        raise AssertionError(f"Unexpected URL: {url}")

    weather_tool = WeatherTool(
        timeout_sec=5.0,
        http_client=httpx.Client(transport=httpx.MockTransport(open_meteo_mock)),
        today_fn=lambda: date(2026, 12, 14),
    )
    registry = ToolRegistry(destination_tool=dest_tool, weather_tool=weather_tool)
    agent = TripMateAgent(
        llm_client=MultiToolSynthesizingLLM(),
        tool_registry=registry,
        supported_destinations=kb.supported_destinations(),
        max_steps=6,
        logger=logger,
    )

    response = agent.run("What should I pack for Tokyo in November?")

    assert response.status == "ok"
    assert len(response.tools_called) == 2
    assert response.tools_called[0].tool_name == "search_destination_guide"
    assert any("train stations" in chunk for chunk in response.tools_called[0].result["chunks"])
    assert response.tools_called[1].tool_name == "get_weather_forecast"
    assert response.tools_called[1].result["temp_range_c"] == [9.0, 17.0]

    assert "walking shoes" in response.answer.lower()
    assert "9.0°c to 17.0°c" in response.answer.lower()

    formatted_trace = response.format_trace()
    assert "search_destination_guide" in formatted_trace
    assert "get_weather_forecast" in formatted_trace

    # Verify structured JSONL logs were written including start/end tool events
    log_lines = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    messages = [entry["message"] for entry in log_lines]
    assert "query_received" in messages
    assert "llm_tool_selection" in messages
    assert "tool_started" in messages
    assert "tool_executed" in messages
    assert "agent_completed" in messages

    tool_exec_events = [entry for entry in log_lines if entry["message"] == "tool_executed"]
    assert len(tool_exec_events) == 2
    assert all(e["data"]["started_at"] and e["data"]["ended_at"] for e in tool_exec_events)
