"""Tests for the FastAPI web UI and /api/chat endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from tripmate.agent.llm_client import LLMResponse
from tripmate.agent.orchestrator import TripMateAgent
from tripmate.config import DEFAULT_DATA_PATH
from tripmate.rag.knowledge_base import DestinationKnowledgeBase
from tripmate.tools.destination_guide import DestinationGuideTool
from tripmate.tools.registry import ToolRegistry
from tripmate.tools.weather import WeatherTool
from tripmate.web import create_app


class _StubLLM:
    def generate(self, messages, system_prompt, tool_declarations):
        return LLMResponse(
            text="I cannot book flights—I can only answer destination and weather questions."
        )


def test_web_routes_health_home_and_chat() -> None:
    kb = DestinationKnowledgeBase(data_path=DEFAULT_DATA_PATH)
    registry = ToolRegistry(
        destination_tool=DestinationGuideTool(kb),
        weather_tool=WeatherTool(),
    )
    agent = TripMateAgent(
        llm_client=_StubLLM(),
        tool_registry=registry,
        supported_destinations=kb.supported_destinations(),
    )
    client = TestClient(create_app(agent=agent))

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok", "service": "tripmate"}

    home = client.get("/")
    assert home.status_code == 200
    assert "TripMate AI" in home.text
    assert "renderMarkdown" in home.text
    assert "renderToolPills" in home.text
    assert "decodeHtmlEntities" in home.text
    assert "createCollapsibleJson" in home.text
    assert r'.replace(/\r\n/g, "\n")' in home.text

    chat = client.post("/api/chat", json={"query": "Can you book my flight?"})
    assert chat.status_code == 200
    body = chat.json()
    assert body["status"] == "out_of_scope"
    assert body["tools_called"] == []

    empty_chat = client.post("/api/chat", json={"query": "   "})
    assert empty_chat.status_code == 200
    assert empty_chat.json()["status"] == "error"
