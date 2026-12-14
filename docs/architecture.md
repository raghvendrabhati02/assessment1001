# TripMate Architecture

## System Overview

TripMate uses a layered agentic architecture powered by **LangGraph (`StateGraph`)** that separates:
1. **Interface Layer (`src/tripmate/cli.py`, `src/tripmate/web.py`)**: Interactive/single-query CLI (`--verbose`, `--json`) and dark-themed FastAPI web UI (`/` and `POST /api/chat`) with safe Markdown rendering and live trace cards.
2. **LangGraph Orchestrator (`src/tripmate/agent/orchestrator.py`)**: Compiled `StateGraph` managing input validation (`validate_input`), LLM reasoning (`agent_reason`), parallel tool fan-out via LangGraph `Send` (`execute_tool` with `operator.add` reducers on `messages`, `tools_called`, and `trace`), response finalization (`finalize_response`), and max-step safeguards (`fallback_max_steps`).
3. **Tool Layer (`src/tripmate/tools/`)**: `ToolRegistry` builds JSON-schema declarations (requiring a `reason` explanation per call), validates arguments with Pydantic, isolates exceptions/timeouts, and records `started_at`/`ended_at`/latency metrics.
4. **Data & External Services (`src/tripmate/rag/`, Open-Meteo)**: Section-aware chunking, pluggable embeddings (`local_tfidf`, `gemini`, `sentence_transformer`), FAISS `IndexFlatIP` cosine similarity with strict destination metadata and topic-aware filtering + LRU caching, and pooled Open-Meteo geocoding, forecast, and archive APIs with TTL caching.

## LangGraph & Component Flow Diagram

```mermaid
flowchart TD
    User([User Query]) --> Entry[CLI / FastAPI Web UI]
    Entry --> Validate[LangGraph Node: validate_input]
    Validate -->|Invalid Input| EndNode([END: Error Response])
    Validate -->|Valid Query| Reason[LangGraph Node: agent_reason<br/>GeminiLLMClient via google-genai]

    Reason -->|LLM Error| EndNode
    Reason -->|LangGraph Send Parallel Fan-Out & step < max_steps| Exec[LangGraph Node: execute_tool<br/>ToolRegistry + Pydantic Validation]
    Reason -->|No Tool Calls| Finalize[LangGraph Node: finalize_response]
    Reason -->|step >= max_steps| Fallback[LangGraph Node: fallback_max_steps]

    Exec -->|search_destination_guide| RAGTool[DestinationGuideTool]
    RAGTool --> KB[FAISS IndexFlatIP + Metadata & Topic Filtering + LRU Cache]
    KB --> DataPack[(data/destinations.json)]

    Exec -->|get_weather_forecast| WeatherTool[WeatherTool]
    WeatherTool -->|<=15d Date| ForecastAPI[(Open-Meteo Forecast API)]
    WeatherTool -->|Month / >15d| ArchiveAPI[(Open-Meteo Archive API)]

    Exec -->|Tool Results merged via operator.add| Reason
    Finalize --> Logs[(logs/tripmate_traces.jsonl)]
    Finalize --> EndNode
    Fallback --> EndNode
    EndNode --> User
```
