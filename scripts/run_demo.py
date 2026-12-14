"""Demo runner that executes canonical TripMate queries and saves trace logs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from tripmate.agent.llm_client import LLMMessage, LLMResponse, LLMToolCall
from tripmate.agent.orchestrator import create_agent
from tripmate.config import PROJECT_ROOT, Settings


class DemoScriptedLLM:
    """Deterministic demo LLM that exercises real RAG + live Open-Meteo tools when no API key is set."""

    def generate(
        self,
        messages: list[LLMMessage],
        system_prompt: str,
        tool_declarations: list[dict[str, Any]],
    ) -> LLMResponse:
        user_query = messages[0].text
        tool_messages = [m for m in messages if m.role == "tool"]
        lowered = user_query.lower()

        # Out-of-scope example
        if "book" in lowered or "flight" in lowered:
            return LLMResponse(
                text=(
                    "I cannot book flights, reserve hotels, or make purchases—that is outside "
                    "my scope. I can help you with destination visa notes, local customs, safety "
                    "guidance, packing advice, and weather forecasts for your trip."
                )
            )

        # Multi-tool packing query
        if "pack" in lowered and "tokyo" in lowered:
            if not tool_messages:
                return LLMResponse(
                    text="Packing for Tokyo in November requires both destination tips and seasonal weather.",
                    tool_calls=[
                        LLMToolCall(
                            name="search_destination_guide",
                            arguments={"query": "Tokyo packing tips local customs"},
                            reason="Look up Tokyo-specific packing advice and cultural norms.",
                        ),
                        LLMToolCall(
                            name="get_weather_forecast",
                            arguments={"city": "Tokyo", "date_or_month": "November"},
                            reason="Check typical November temperatures and rainfall in Tokyo.",
                        ),
                    ],
                )
            guide = next(m.tool_result for m in tool_messages if m.tool_name == "search_destination_guide")
            weather = next(m.tool_result for m in tool_messages if m.tool_name == "get_weather_forecast")
            t_min, t_max = weather["temp_range_c"]
            return LLMResponse(
                text=(
                    f"For Tokyo in November, expect {weather['conditions']} weather with "
                    f"temperatures typically ranging from {t_min}°C to {t_max}°C "
                    f"(around {weather['precipitation_mm']} mm monthly precipitation). "
                    "Pack breathable layers, a warm mid-layer, and a compact umbrella. "
                    "From the Tokyo destination guide, also bring easy slip-on walking shoes for "
                    "temples and fitting rooms, a coin pouch with Japanese yen cash alongside an "
                    "IC card (Suica/PASMO), and a Type A two-flat-prong adapter if needed.\n\n"
                    f"Retrieved guide excerpts: {len(guide['chunks'])} section(s)."
                )
            )

        # Single-tool RAG query (visa or customs)
        if "visa" in lowered or "custom" in lowered or "paris" in lowered:
            if not tool_messages:
                q_text = (
                    "Tokyo visa and entry requirements"
                    if "visa" in lowered
                    else "Paris local customs greeting tipping"
                )
                return LLMResponse(
                    text="Checking destination knowledge base.",
                    tool_calls=[
                        LLMToolCall(
                            name="search_destination_guide",
                            arguments={
                                "query": q_text,
                                "reason": "Retrieve relevant destination guide policy details.",
                            },
                        )
                    ],
                )
            chunks = tool_messages[0].tool_result["chunks"]
            return LLMResponse(
                text=f"Based on the destination guide:\n- {chunks[0]}"
            )

        # Single-tool Weather query
        if "weather" in lowered and "reykjavik" in lowered:
            if not tool_messages:
                return LLMResponse(
                    text="Looking up seasonal weather in Reykjavik.",
                    tool_calls=[
                        LLMToolCall(
                            name="get_weather_forecast",
                            arguments={"city": "Reykjavik", "date_or_month": "January"},
                            reason="Fetch historical winter weather conditions for Reykjavik.",
                        )
                    ],
                )
            w = tool_messages[0].tool_result
            return LLMResponse(
                text=(
                    f"In January, {w['city']} is typically {w['conditions']} with temperatures "
                    f"around {w['temp_range_c'][0]}°C to {w['temp_range_c'][1]}°C and roughly "
                    f"{w['precipitation_mm']} mm of precipitation ({w['notes']})."
                )
            )

        return LLMResponse(text="Please ask about Tokyo, Paris, Cairo, or Reykjavik travel details.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run TripMate demo queries and save trace logs.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use live GeminiLLMClient (requires GEMINI_API_KEY in .env or environment).",
    )
    args = parser.parse_args()

    trace_jsonl = PROJECT_ROOT / "examples" / "example_traces.jsonl"
    trace_txt = PROJECT_ROOT / "examples" / "example_traces.txt"
    trace_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if trace_jsonl.exists():
        trace_jsonl.unlink()

    settings = Settings.from_env()
    settings = settings.model_copy(update={"trace_log_file": trace_jsonl})

    llm_override = None if args.live else DemoScriptedLLM()
    agent = create_agent(settings=settings, llm_client=llm_override)

    queries = [
        "What are the visa and entry requirements for Tokyo?",
        "What is the weather like in Reykjavik in January?",
        "What should I pack for Tokyo in November?",
        "Can you book my flight to Tokyo for November 10?",
    ]

    sections: list[str] = []
    for idx, q in enumerate(queries, start=1):
        response = agent.run(q)
        block = [
            f"=== Example {idx}: {q} ===",
            f"Status: {response.status}",
            f"Tools Called: {[t.tool_name for t in response.tools_called]}",
            "",
            "Answer:",
            response.answer,
            "",
            response.format_trace(),
            "",
        ]
        sections.append("\n".join(block))
        print(f"[Example {idx}] status={response.status} tools={[t.tool_name for t in response.tools_called]}")

    trace_txt.write_text("\n".join(sections), encoding="utf-8")
    print(f"\nSaved readable traces to {trace_txt}")
    print(f"Saved structured JSONL logs to {trace_jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
