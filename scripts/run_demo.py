"""Demo runner that executes canonical TripMate queries and saves trace logs."""

from __future__ import annotations

import argparse
from typing import Any

from tripmate.agent.llm_client import LLMMessage, LLMResponse, LLMToolCall
from tripmate.agent.orchestrator import create_agent
from tripmate.config import PROJECT_ROOT, Settings


class DemoScriptedLLM:
    """Deterministic demo LLM exercising real RAG + live Open-Meteo when no API key is set."""

    def generate(
        self,
        messages: list[LLMMessage],
        system_prompt: str,
        tool_declarations: list[dict[str, Any]],
    ) -> LLMResponse:
        user_query = messages[0].text
        tool_messages = [m for m in messages if m.role == "tool"]
        lowered = user_query.lower()

        if "book" in lowered or "flight" in lowered:
            return LLMResponse(
                text=(
                    "I cannot book flights, reserve hotels, or make purchases—that is outside "
                    "my scope. I can help with destination visa notes, best times to visit, local "
                    "customs, packing tips, safety & health notes, and weather forecasts."
                )
            )

        if "pack" in lowered and "tokyo" in lowered:
            if not tool_messages:
                return LLMResponse(
                    text="Packing for Tokyo in November requires both destination tips and seasonal weather.",
                    tool_calls=[
                        LLMToolCall(
                            name="search_destination_guide",
                            arguments={
                                "query": "Tokyo packing tips and local customs",
                                "reason": "Look up Tokyo-specific packing advice and cultural norms.",
                            },
                        ),
                        LLMToolCall(
                            name="get_weather_forecast",
                            arguments={
                                "city": "Tokyo",
                                "date_or_month": "November",
                                "reason": "Check historical seasonal November temperatures and rainfall in Tokyo.",
                            },
                        ),
                    ],
                )
            guide = next(m.tool_result for m in tool_messages if m.tool_name == "search_destination_guide")
            weather = next(m.tool_result for m in tool_messages if m.tool_name == "get_weather_forecast")
            t_min, t_max = weather["temp_range_c"]
            return LLMResponse(
                text=(
                    f"Based on historical seasonal climatology, Tokyo in November is typically "
                    f"{weather['conditions']} ({t_min}°C to {t_max}°C, {weather['precipitation_mm']} mm "
                    "precipitation). Pack layered clothing and comfortable walking shoes for travel on "
                    "foot and via train stations.\n\n"
                    f"Retrieved guide excerpts: {len(guide['chunks'])} section(s)."
                )
            )

        if "custom" in lowered or "bangkok" in lowered:
            if not tool_messages:
                return LLMResponse(
                    text="Checking destination knowledge base for Bangkok local customs.",
                    tool_calls=[
                        LLMToolCall(
                            name="search_destination_guide",
                            arguments={
                                "query": "Bangkok local customs etiquette",
                                "reason": "Retrieve cultural etiquette guidelines for Bangkok.",
                            },
                        )
                    ],
                )
            chunks = tool_messages[0].tool_result["chunks"]
            return LLMResponse(text=f"Key local customs in Bangkok:\n- {chunks[0]}")

        if "visa" in lowered or "tokyo" in lowered:
            if not tool_messages:
                return LLMResponse(
                    text="Checking destination knowledge base for Tokyo visa and entry rules.",
                    tool_calls=[
                        LLMToolCall(
                            name="search_destination_guide",
                            arguments={
                                "query": "Tokyo visa and entry requirements",
                                "reason": "Retrieve simplified reference visa and entry notes for Tokyo.",
                            },
                        )
                    ],
                )
            chunks = tool_messages[0].tool_result["chunks"]
            return LLMResponse(
                text=(
                    "Reference visa & entry notes for Tokyo (verify official embassy rules before travel):\n"
                    f"- {chunks[0]}"
                )
            )

        if "weather" in lowered and "reykjavik" in lowered:
            if not tool_messages:
                return LLMResponse(
                    text="Looking up historical seasonal weather in Reykjavik.",
                    tool_calls=[
                        LLMToolCall(
                            name="get_weather_forecast",
                            arguments={
                                "city": "Reykjavik",
                                "date_or_month": "January",
                                "reason": "Fetch historical winter weather conditions for Reykjavik.",
                            },
                        )
                    ],
                )
            w = tool_messages[0].tool_result
            return LLMResponse(
                text=(
                    f"Based on historical seasonal climatology, {w['city']} in January is typically "
                    f"{w['conditions']} ({w['temp_range_c'][0]}°C to {w['temp_range_c'][1]}°C, "
                    f"{w['precipitation_mm']} mm precipitation)."
                )
            )

        return LLMResponse(
            text="Ask about Tokyo, Reykjavik, Bangkok, or Barcelona travel guides or weather."
        )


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
