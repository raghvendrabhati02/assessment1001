"""Tool schemas, declarations, and safe execution registry."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

from pydantic import BaseModel, Field, ValidationError

from tripmate.models import ToolCallRecord
from tripmate.tools.destination_guide import DestinationGuideTool
from tripmate.tools.weather import WeatherTool

LOW_CONFIDENCE_RAG_THRESHOLD = 0.10


class SearchDestinationGuideArgs(BaseModel):
    """Validated input schema for search_destination_guide."""

    query: str = Field(
        ...,
        min_length=1,
        description=(
            "Natural-language question or topic to look up in the destination guide "
            "(e.g., 'Tokyo packing tips and customs', 'Bangkok visa requirements')."
        ),
    )
    reason: str = Field(
        default="",
        description=(
            "Concise 1-sentence explanation of why search_destination_guide is needed "
            "for this query."
        ),
    )


class GetWeatherForecastArgs(BaseModel):
    """Validated input schema for get_weather_forecast."""

    city: str = Field(
        ...,
        min_length=1,
        description="Destination city name, e.g. 'Tokyo', 'Reykjavik', 'Bangkok', 'Barcelona'.",
    )
    date_or_month: str = Field(
        ...,
        min_length=1,
        description="Target travel month (e.g. 'November') or ISO date (e.g. '2026-12-20').",
    )
    reason: str = Field(
        default="",
        description=(
            "Concise 1-sentence explanation of why get_weather_forecast is needed "
            "for this query."
        ),
    )


@dataclass(frozen=True)
class RegisteredTool:
    """Metadata, validation model, and callable for a TripMate tool."""

    name: str
    description: str
    args_schema: type[BaseModel]
    handler: Callable[..., Any]


class ToolRegistry:
    """Central registry providing tool declarations to the LLM and safe execution."""

    def __init__(
        self,
        destination_tool: DestinationGuideTool,
        weather_tool: WeatherTool,
    ) -> None:
        self._destination_tool = destination_tool
        self._weather_tool = weather_tool

        supported = ", ".join(destination_tool.supported_destinations)
        self._tools: dict[str, RegisteredTool] = {
            "search_destination_guide": RegisteredTool(
                name="search_destination_guide",
                description=(
                    "Search TripMate's destination knowledge base for visa/entry requirements, "
                    "best time to visit, local customs, destination-specific packing tips, and "
                    f"safety notes. Currently indexed destinations: {supported}."
                ),
                args_schema=SearchDestinationGuideArgs,
                handler=self._run_destination_guide,
            ),
            "get_weather_forecast": RegisteredTool(
                name="get_weather_forecast",
                description=(
                    "Retrieve weather conditions, temperature range in Celsius, and precipitation "
                    "for a city and a specific date or month. Use this whenever weather, climate, "
                    "temperature, or seasonal packing advice is requested."
                ),
                args_schema=GetWeatherForecastArgs,
                handler=self._run_weather_forecast,
            ),
        }

    def _run_destination_guide(self, args: SearchDestinationGuideArgs) -> dict[str, Any]:
        rag_res = self._destination_tool.search_detailed(args.query)
        low_confidence = rag_res.relevance_status in {
            "low",
            "unknown_destination",
            "no_relevant_match",
        }
        retrieved_sources = [
            {
                "chunk_id": chunk.chunk_id,
                "destination": f"{chunk.city}, {chunk.country}",
                "topic": chunk.topic,
                "similarity_score": chunk.score,
                "excerpt": chunk.text,
            }
            for chunk in rag_res.chunks
        ]
        payload: dict[str, Any] = {
            "chunks": [chunk.text for chunk in rag_res.chunks],
            "retrieved_sources": retrieved_sources,
            "retrieved_destinations": rag_res.retrieved_destinations,
            "retrieved_topics": rag_res.retrieved_topics,
            "count": rag_res.count,
            "top_score": rag_res.top_score,
            "relevance_status": rag_res.relevance_status,
            "low_confidence": low_confidence,
            "supported_destinations": rag_res.supported_destinations,
            "provenance_disclaimer": (
                "Simplified reference dataset for assessment purposes; not authoritative "
                "or up-to-date travel or visa advice."
            ),
            "note": rag_res.note,
        }
        if rag_res.unknown_destinations:
            payload["unknown_destinations"] = rag_res.unknown_destinations
        return payload

    def _run_weather_forecast(self, args: GetWeatherForecastArgs) -> dict[str, Any]:
        return self._weather_tool.get_weather_forecast(
            city=args.city,
            date_or_month=args.date_or_month,
        )

    @property
    def tools(self) -> dict[str, RegisteredTool]:
        """Return registered tool definitions keyed by tool name."""
        return dict(self._tools)

    def gemini_function_declarations(self) -> list[dict[str, Any]]:
        """Build JSON-schema declarations compatible with google-genai (requiring reason)."""
        declarations: list[dict[str, Any]] = []
        for tool in self._tools.values():
            schema = tool.args_schema.model_json_schema()
            props_schema = schema.get("properties", {})
            properties = {
                prop_name: {
                    "type": prop_info.get("type", "string"),
                    "description": prop_info.get("description", ""),
                }
                for prop_name, prop_info in props_schema.items()
            }
            # Require `reason` in the LLM-facing schema so the model states why each tool is called.
            required = list(dict.fromkeys([*schema.get("required", []), "reason"]))
            declarations.append(
                {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": {
                        "type": "object",
                        "properties": properties,
                        "required": required,
                    },
                }
            )
        return declarations

    def execute(
        self,
        tool_name: str,
        raw_args: dict[str, Any],
        step: int,
        reason: str | None = None,
    ) -> ToolCallRecord:
        """Validate arguments, invoke the tool with exception isolation, and return audit record."""
        start = time.perf_counter()
        started_at = datetime.now(timezone.utc).isoformat()
        args_copy = dict(raw_args or {})
        effective_reason = str(args_copy.get("reason") or reason or "").strip()
        if not effective_reason:
            effective_reason = f"Invoked {tool_name} to gather relevant travel data."

        clean_args = {k: v for k, v in args_copy.items() if k != "reason"}
        registered = self._tools.get(tool_name)
        if registered is None:
            elapsed = (time.perf_counter() - start) * 1000
            ended_at = datetime.now(timezone.utc).isoformat()
            return ToolCallRecord(
                step=step,
                tool_name=tool_name,
                arguments=clean_args,
                reason=effective_reason,
                result={"error": f"Unknown tool '{tool_name}'."},
                success=False,
                error=f"Unknown tool '{tool_name}'.",
                started_at=started_at,
                ended_at=ended_at,
                duration_ms=round(elapsed, 2),
            )

        try:
            validated = registered.args_schema.model_validate(
                {**clean_args, "reason": effective_reason}
            )
            result = registered.handler(validated)
            elapsed = (time.perf_counter() - start) * 1000
            ended_at = datetime.now(timezone.utc).isoformat()

            tool_error: str | None = None
            success = True
            if isinstance(result, dict) and result.get("status") == "error":
                success = False
                tool_error = str(result.get("error") or "Tool returned error status.")

            logged_args = validated.model_dump(exclude={"reason"})
            return ToolCallRecord(
                step=step,
                tool_name=tool_name,
                arguments=logged_args,
                reason=effective_reason,
                result=result,
                success=success,
                error=tool_error,
                started_at=started_at,
                ended_at=ended_at,
                duration_ms=round(elapsed, 2),
            )
        except ValidationError as exc:
            elapsed = (time.perf_counter() - start) * 1000
            ended_at = datetime.now(timezone.utc).isoformat()
            msg = f"Invalid arguments for '{tool_name}': {exc.errors()}"
            return ToolCallRecord(
                step=step,
                tool_name=tool_name,
                arguments=clean_args,
                reason=effective_reason,
                result={"error": msg},
                success=False,
                error=msg,
                started_at=started_at,
                ended_at=ended_at,
                duration_ms=round(elapsed, 2),
            )
        except Exception as exc:  # noqa: BLE001 - isolate unexpected tool failures
            elapsed = (time.perf_counter() - start) * 1000
            ended_at = datetime.now(timezone.utc).isoformat()
            msg = f"Tool '{tool_name}' execution failed: {exc}"
            return ToolCallRecord(
                step=step,
                tool_name=tool_name,
                arguments=clean_args,
                reason=effective_reason,
                result={"error": msg},
                success=False,
                error=msg,
                started_at=started_at,
                ended_at=ended_at,
                duration_ms=round(elapsed, 2),
            )
