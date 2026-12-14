# TripMate Architecture

## System Overview

TripMate uses a layered agentic architecture that cleanly separates:
1. **Interface / CLI (`src/tripmate/cli.py`)**: Parses queries, toggles verbose trace output, and formats responses.
2. **Agent / Orchestrator (`src/tripmate/agent/`)**: Implements a bounded ReAct-style tool-calling loop (`TripMateAgent`), system instructions (`prompts.py`), normalized LLM adapter (`GeminiLLMClient`), and structured trace recording.
3. **Tool Layer (`src/tripmate/tools/`)**: Provides Pydantic-validated tool schemas (`ToolRegistry`), exception isolation, timing metrics, and the two core tools (`search_destination_guide`, `get_weather_forecast`).
4. **Data & External Services (`src/tripmate/rag/`, Open-Meteo)**: Handles destination JSON ingestion, section-aware chunking, embedding generation, FAISS `IndexFlatIP` cosine retrieval, and live Open-Meteo geocoding/forecast/archive calls.

## Component & Request Flow Diagram

```mermaid
flowchart TD
    User([User Query]) --> CLI[CLI / Python API]
    CLI --> Agent[TripMateAgent Orchestrator<br/>Input Validation + Step Loop + Trace Logger]

    Agent -->|Messages + Tool Schemas| LLM[LLM Provider<br/>GeminiLLMClient via google-genai]
    LLM -->|Tool Call Decision or Direct Answer| Agent

    Agent -->|Validated Args + Isolation| Registry[ToolRegistry]

    Registry -->|search_destination_guide| RAGTool[DestinationGuideTool]
    RAGTool --> KB[DestinationKnowledgeBase<br/>FAISS IndexFlatIP + City Affinity Boost]
    KB --> Embedder[Pluggable Embedder<br/>Local TF-IDF / Gemini / SentenceTransformer]
    KB --> DataPack[(data/destinations.json<br/>4-City Knowledge Pack)]

    Registry -->|get_weather_forecast| WeatherTool[WeatherTool]
    WeatherTool -->|Geocoding + <=15d Forecast| ForecastAPI[(Open-Meteo Forecast API)]
    WeatherTool -->|Month / >15d Climatology| ArchiveAPI[(Open-Meteo Historical Archive API)]

    Registry -->|Structured Tool Result| Agent
    Agent -->|Synthesized Answer + Trace| CLI
    Agent -->|JSONL Audit Events| Logs[(Structured Trace Logs<br/>logs/tripmate_traces.jsonl)]
    CLI --> User
```

## Request Execution Sequence

1. **Receive & Validate**: `TripMateAgent.run()` validates non-empty, bounded input and logs `query_received`.
2. **Dynamic Tool Reasoning**: `GeminiLLMClient` receives conversation history, `system_instruction`, and JSON-schema function declarations for `search_destination_guide` and `get_weather_forecast`.
   - **Out-of-scope / Ambiguous**: The LLM responds directly with zero tool calls (e.g., refusing flight booking or asking for a missing city).
   - **Single-tool**: The LLM selects either `search_destination_guide` (visas, customs, safety) or `get_weather_forecast` (weather/climate).
   - **Multi-tool**: For packing/preparation queries, the LLM invokes both tools so advice combines local cultural tips with real temperature/precipitation data.
3. **Isolated Execution**: `ToolRegistry.execute()` validates arguments via Pydantic, traps exceptions/timeouts, measures latency, and emits `tool_call` / `tool_error` trace steps and JSONL log entries.
4. **Synthesis**: Tool outputs are fed back as `FunctionResponse` turns; the LLM synthesizes one grounded natural-language answer returned alongside the full `AgentResponse.trace`.
