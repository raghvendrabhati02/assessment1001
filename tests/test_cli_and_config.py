"""Unit tests for configuration loading, tool schema generation, and CLI handling."""

from __future__ import annotations

from pathlib import Path

from tripmate import cli
from tripmate.config import DEFAULT_DATA_PATH, Settings
from tripmate.models import AgentResponse
from tripmate.rag.knowledge_base import DestinationKnowledgeBase
from tripmate.tools.destination_guide import DestinationGuideTool
from tripmate.tools.registry import ToolRegistry
from tripmate.tools.weather import WeatherTool


def test_settings_from_env_overrides(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-123")
    monkeypatch.setenv("TRIPMATE_MODEL", "gemini-2.5-pro")
    monkeypatch.setenv("TRIPMATE_MAX_AGENT_STEPS", "8")
    monkeypatch.setenv("TRIPMATE_TRACE_LOG_FILE", str(tmp_path / "custom.jsonl"))

    cfg = Settings.from_env(env_file=tmp_path / "nonexistent.env")

    assert cfg.gemini_api_key == "test-key-123"
    assert cfg.model_name == "gemini-2.5-pro"
    assert cfg.max_agent_steps == 8
    assert cfg.trace_log_file == tmp_path / "custom.jsonl"


def test_registry_emits_valid_gemini_function_declarations() -> None:
    kb = DestinationKnowledgeBase(data_path=DEFAULT_DATA_PATH)
    registry = ToolRegistry(
        destination_tool=DestinationGuideTool(kb),
        weather_tool=WeatherTool(),
    )

    decls = registry.gemini_function_declarations()
    names = {d["name"] for d in decls}

    assert names == {"search_destination_guide", "get_weather_forecast"}
    for decl in decls:
        assert decl["parameters"]["type"] == "object"
        assert "reason" in decl["parameters"]["properties"]
        assert "reason" in decl["parameters"]["required"]


def test_cli_missing_api_key_exits_cleanly(monkeypatch, capsys, tmp_path: Path) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(
        Settings,
        "from_env",
        classmethod(lambda cls, env_file=None: cls(gemini_api_key=None, trace_log_file=None)),
    )

    exit_code = cli.main(["What should I pack for Paris?"])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "Configuration error" in captured.err


def test_cli_single_query_verbose(monkeypatch, capsys) -> None:
    class StubAgent:
        def run(self, query: str) -> AgentResponse:
            return AgentResponse(
                query=query,
                answer="Pack layers for Paris.",
                status="ok",
                total_duration_ms=12.5,
            )

    monkeypatch.setattr(cli, "create_agent", lambda settings=None: StubAgent())
    exit_code = cli.main(["--verbose", "What should I pack for Paris?"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Pack layers for Paris." in captured.out
    assert "Reasoning & Tool Trace:" in captured.out
