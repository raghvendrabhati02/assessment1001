"""Shared Pydantic data models for TripMate tools, traces, and responses."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field


class DestinationChunk(BaseModel):
    """A single indexed chunk from the destination knowledge base."""

    chunk_id: str
    city: str
    country: str
    category: str
    topic: str = ""
    text: str
    score: float = 0.0


class RAGSearchResult(BaseModel):
    """Structured retrieval outcome with transparency metadata."""

    query: str
    chunks: list[DestinationChunk] = Field(default_factory=list)
    retrieved_destinations: list[str] = Field(default_factory=list)
    retrieved_topics: list[str] = Field(default_factory=list)
    unknown_destinations: list[str] = Field(default_factory=list)
    count: int = 0
    top_score: float = 0.0
    relevance_status: Literal[
        "high",
        "medium",
        "low",
        "unknown_destination",
        "no_relevant_match",
    ] = "no_relevant_match"
    supported_destinations: list[str] = Field(default_factory=list)
    note: str = ""


class WeatherForecast(BaseModel):
    """Consistent structured schema returned by get_weather_forecast."""

    city: str
    date_or_month: str
    status: Literal["ok", "error"] = "ok"
    data_type: Literal["forecast", "historical_climatology", "mock_seasonal", "error"] = "forecast"
    source: str = "open-meteo"
    cached: bool = False
    conditions: str | None = None
    temp_range_c: list[float] | None = None
    precipitation_mm: float | None = None
    notes: str | None = None
    error: str | None = None


class ToolCallRecord(BaseModel):
    """Audit record for a single tool invocation."""

    step: int
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    reason: str = ""
    result: Any = None
    success: bool = True
    error: str | None = None
    started_at: str = ""
    ended_at: str = ""
    duration_ms: float = 0.0


class ReasoningStep(BaseModel):
    """A single step in the agent's decision/reasoning trace."""

    step: int
    event_type: Literal[
        "query_received",
        "llm_decision",
        "tool_call",
        "tool_error",
        "final_answer",
        "error_fallback",
    ]
    summary: str
    details: dict[str, Any] = Field(default_factory=dict)
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class AgentResponse(BaseModel):
    """Full response returned by TripMateAgent.run()."""

    query: str
    answer: str
    tools_called: list[ToolCallRecord] = Field(default_factory=list)
    trace: list[ReasoningStep] = Field(default_factory=list)
    status: Literal["ok", "out_of_scope", "clarification_needed", "error"] = "ok"
    total_duration_ms: float = 0.0

    def format_trace(self) -> str:
        """Return a human-readable multi-line representation of the trace."""
        lines = [
            f"Query: {self.query}",
            f"Status: {self.status} ({self.total_duration_ms:.1f} ms)",
            "Reasoning & Tool Trace:",
        ]
        for item in self.trace:
            lines.append(f"  [Step {item.step}] ({item.event_type}) {item.summary}")
            if item.details:
                for k, v in item.details.items():
                    if v is not None:
                        lines.append(f"      {k}: {v}")
        return "\n".join(lines)
