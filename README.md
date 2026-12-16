# TripMate AI — Agentic Travel Assistant

**Loom Walkthrough Video:** https://www.loom.com/share/ed8274a52c6b4243851c4970442c5319

## 1. Project Overview & Assessment Objectives

TripMate AI is a modular Python AI agent built for the **AI Agent Developer Technical Assessment**. It helps travelers plan trips by answering natural-language questions about **visa and entry notes**, **best time to visit**, **local customs**, **packing tips**, **safety & health**, and **weather**.

The assessment evaluates the ability to:
- Design and reason about agentic AI systems without hardcoded keyword routing.
- Build tools that an LLM-based agent invokes dynamically based on user intent.
- Integrate Retrieval-Augmented Generation (RAG) into an agentic workflow using the official destination data pack.
- Combine multiple tools (RAG + Weather) into one coherent response.
- Handle out-of-scope requests, unsupported destinations, errors, logging, and automated testing cleanly.

---

## 2. Features

- **LangGraph Orchestration (`StateGraph`):** Explicit graph nodes for input validation (`validate_input`), LLM reasoning (`agent_reason`), parallel tool fan-out (`execute_tool` via LangGraph `Send` + `operator.add` reducers), response finalization (`finalize_response`), and step-limit fallback (`fallback_max_steps`).
- **Dynamic Zero/Single/Multi-Tool Execution:** Answers out-of-scope or direct queries without tools, routes single-topic queries to RAG or Weather, and executes RAG + Weather concurrently in parallel for packing queries.
- **Official 4-City RAG Pipeline (`search_destination_guide`):** Parses and chunks the supplied `.txt` documents (`tokyo.txt`, `reykjavik.txt`, `bangkok.txt`, `barcelona.txt`), indexes them in FAISS `IndexFlatIP`, enforces strict destination metadata and topic-aware filtering, flags unsupported cities (`unknown_destination`), and caches repeated searches with `lru_cache`.
- **Keyless Open-Meteo Weather Tool (`get_weather_forecast`):** Geocodes cities and routes near-term dates (0–15 days) to `/v1/forecast` (`data_type: forecast`) and monthly/distant queries to `/v1/archive` (`data_type: historical_climatology`), using connection pooling and TTL caching.
- **Observable Reasoning & Tool Trace:** Records non-null LLM `why` rationales, arguments, `tool_started`/`tool_executed` timestamps, durations, retrieved RAG sources with similarity scores, and weather data types.
- **CLI & Light Split-Pane Web UI:** Terminal CLI (`--verbose`, `--json`) and a light-mode FastAPI split-pane chat + timeline trace inspector (`GET /`, `POST /api/chat`, `GET /api/health`).

---

## 3. Technology Stack

- **Language:** Python 3.10+ (verified on Python 3.11.0)
- **Agent Orchestration:** `langgraph` (`StateGraph`, `Send`) + `google-genai` (`gemini-3.5-flash-lite`)
- **Vector Store & Retrieval:** `faiss-cpu` (`IndexFlatIP`), `numpy`, pluggable embeddings (`local_tfidf`, `gemini`, `sentence_transformer`)
- **Weather API & HTTP:** Open-Meteo Geocoding, Forecast, and Historical Archive APIs via `httpx`
- **Validation & Config:** `pydantic`, `python-dotenv`
- **Web & API:** `fastapi`, `uvicorn`
- **Testing:** `pytest`

---

## 4. Architecture Diagram

```mermaid
flowchart TD
    User([User Query]) --> Entry[CLI / FastAPI Split-Pane Web UI]
    Entry --> Validate[LangGraph: validate_input]
    Validate -->|Invalid| EndNode([END])
    Validate -->|Valid| Reason[LangGraph: agent_reason<br/>GeminiLLMClient via google-genai]

    Reason -->|LLM Error| EndNode
    Reason -->|LangGraph Send Parallel Fan-Out| Exec[LangGraph: execute_tool<br/>ToolRegistry + Pydantic]
    Reason -->|No Tool Calls| Finalize[LangGraph: finalize_response]
    Reason -->|Max Steps| Fallback[LangGraph: fallback_max_steps]

    Exec -->|search_destination_guide| RAG[DestinationGuideTool<br/>FAISS IndexFlatIP + LRU Cache]
    RAG --> Data[(data/destinations/*.txt<br/>Tokyo · Reykjavik · Bangkok · Barcelona)]

    Exec -->|get_weather_forecast| Weather[WeatherTool<br/>Pooled HTTP + TTL Cache]
    Weather -->|<=15d Date| Forecast[(Open-Meteo Forecast API)]
    Weather -->|Month / >15d| Archive[(Open-Meteo Archive API)]

    Exec --> Reason
    Finalize --> Logs[(logs/tripmate_traces.jsonl)]
    Finalize --> EndNode
    Fallback --> EndNode
    EndNode --> User
```

See [docs/architecture.md](docs/architecture.md) for full component details.

---

## 5. Dataset Information & Provenance

The destination knowledge base uses the official **TripMate Destination Data Pack** (`tripmate-destination-data.zip`) stored in [data/destinations/](file:///c:/Users/LAPTOP%20WORLD/OneDrive/Desktop/Task/data/destinations):
- [tokyo.txt](file:///c:/Users/LAPTOP%20WORLD/OneDrive/Desktop/Task/data/destinations/tokyo.txt) — Tokyo, Japan
- [reykjavik.txt](file:///c:/Users/LAPTOP%20WORLD/OneDrive/Desktop/Task/data/destinations/reykjavik.txt) — Reykjavik, Iceland
- [bangkok.txt](file:///c:/Users/LAPTOP%20WORLD/OneDrive/Desktop/Task/data/destinations/bangkok.txt) — Bangkok, Thailand
- [barcelona.txt](file:///c:/Users/LAPTOP%20WORLD/OneDrive/Desktop/Task/data/destinations/barcelona.txt) — Barcelona, Spain
- [README.txt](file:///c:/Users/LAPTOP%20WORLD/OneDrive/Desktop/Task/data/destinations/README.txt) — Data pack notes

Each document covers 5 sections: **Visa & Entry**, **Best Time to Visit**, **Local Customs**, **Packing Tips**, and **Safety & Health**.

> **Provenance Disclaimer:** As documented in `README.txt` and each destination file, this is a simplified reference dataset created for a technical assessment exercise. It is **not** authoritative or up-to-date travel, health, or visa advice.

---

## 6. Installation & Environment Configuration

```bash
git clone https://github.com/raghvendrabhati02/assessment1001.git
cd assessment1001
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set your Gemini API key (`.env` is gitignored and never committed):

| Variable | Default | Purpose |
| --- | --- | --- |
| `GEMINI_API_KEY` | *(required for live LLM)* | Google Gemini API key |
| `TRIPMATE_MODEL` | `gemini-3.5-flash-lite` | Gemini model used by `GeminiLLMClient` |
| `TRIPMATE_EMBEDDING_BACKEND` | `local_tfidf` | `local_tfidf`, `gemini`, or `sentence_transformer` |
| `TRIPMATE_EMBEDDING_MODEL` | `gemini-embedding-001` | Embedding model for `gemini` / `sentence_transformer` |
| `TRIPMATE_DATA_PATH` | `data/destinations` | Directory of official `.txt` guides (or `.json` file) |
| `TRIPMATE_MAX_AGENT_STEPS` | `6` | Maximum LangGraph reasoning iterations |
| `TRIPMATE_WEATHER_TIMEOUT_SEC` | `8.0` | HTTP timeout for Open-Meteo requests |
| `TRIPMATE_RAG_TOP_K` | `3` | Maximum chunks returned per RAG search |
| `TRIPMATE_RAG_MIN_SCORE` | `0.08` | Cosine similarity floor to filter noise |
| `TRIPMATE_TRACE_LOG_FILE` | `logs/tripmate_traces.jsonl` | Structured JSONL trace log destination |

---

## 7. How to Run the Application

### Terminal CLI
```powershell
$env:PYTHONPATH = "src"
# Single query with reasoning trace:
python -m tripmate.cli "What should I pack for Tokyo in November?" --verbose

# Interactive chat loop:
python -m tripmate.cli --verbose
```

### Localhost Web UI (FastAPI + Uvicorn)
```powershell
$env:PYTHONPATH = "src"
python -m uvicorn tripmate.web:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in your browser.

### 4-Scenario Live Demo Script
```powershell
$env:PYTHONPATH = "src"
python scripts/run_demo.py --live
```

---

## 8. How Core Pipelines Work

### How the RAG Pipeline Works
1. **Loading & Chunking ([chunker.py](file:///c:/Users/LAPTOP%20WORLD/OneDrive/Desktop/Task/src/tripmate/rag/chunker.py)):** Reads all `.txt` files in `data/destinations/` (skipping `README.txt`), extracts `city`, `country`, and the 5 uppercase topic sections, splits long sections at sentence boundaries, and prepends `[Destination: City, Country | Topic: Topic]`.
2. **Embedding & Indexing ([embeddings.py](file:///c:/Users/LAPTOP%20WORLD/OneDrive/Desktop/Task/src/tripmate/rag/embeddings.py), [knowledge_base.py](file:///c:/Users/LAPTOP%20WORLD/OneDrive/Desktop/Task/src/tripmate/rag/knowledge_base.py)):** Generates L2-normalized vectors (`LocalTfidfEmbedder` by default; `GeminiEmbedder` or `SentenceTransformerEmbedder` optional) and indexes them in `faiss.IndexFlatIP`.
3. **Filtering & Fallbacks:** `_detect_destinations` strictly scopes queries mentioning an indexed city/country and returns `unknown_destination` (`0` chunks) when an unrecognized city (e.g., Paris or Cairo) is requested; `_detect_topics` prioritizes matching topic categories; `min_score=0.08` filters irrelevant queries (`no_relevant_match`); `lru_cache(maxsize=256)` caches repeated lookups.

### How the Agent Selects Tools
- `TripMateAgent` ([orchestrator.py](file:///c:/Users/LAPTOP%20WORLD/OneDrive/Desktop/Task/src/tripmate/agent/orchestrator.py)) sends the query, system prompt, and Pydantic-derived JSON tool schemas (requiring `reason`) to `GeminiLLMClient`.
- Gemini dynamically chooses 0 tools (direct answers or out-of-scope refusals), 1 tool (RAG or Weather), or 2 tools (e.g. RAG + Weather for packing).
- `_route_after_reason` uses LangGraph `Send("execute_tool", ...)` to run multiple independent tools in parallel and merges results back into `AgentGraphState` via `operator.add` reducers.

### How Weather Retrieval Works
- `WeatherTool.get_weather_forecast(city, date_or_month)` ([weather.py](file:///c:/Users/LAPTOP%20WORLD/OneDrive/Desktop/Task/src/tripmate/tools/weather.py)) validates inputs, checks a thread-safe TTL cache (`1800s` forecasts / `86400s` climate), geocodes the city via Open-Meteo (cached), and routes:
  - **0–15 days ahead:** Open-Meteo `/v1/forecast` → `data_type: "forecast"` (live short-range forecast).
  - **Month names or >15 days:** Open-Meteo `/v1/archive` → `data_type: "historical_climatology"` (historical seasonal baseline, explicitly never labeled as a live forecast).

---

## 9. Tool Schemas Provided to the LLM

`ToolRegistry.gemini_function_declarations()` ([registry.py](file:///c:/Users/LAPTOP%20WORLD/OneDrive/Desktop/Task/src/tripmate/tools/registry.py)) exposes:

1. **`search_destination_guide(query: str) -> list[str]`** — Schema requires `query` and `reason` (stripped before calling the Python tool). Tool output also includes `retrieved_sources`, `retrieved_destinations`, `retrieved_topics`, `top_score`, `relevance_status`, and `provenance_disclaimer`.
2. **`get_weather_forecast(city: str, date_or_month: str) -> dict`** — Schema requires `city`, `date_or_month`, and `reason`. Returns `WeatherForecast` (`city`, `date_or_month`, `status`, `data_type`, `source`, `cached`, `conditions`, `temp_range_c`, `precipitation_mm`, `notes`, `error`).

---

## 10. Example Execution Traces (Official Dataset)

Captured live via `python scripts/run_demo.py --live` (`gemini-3.5-flash-lite`, LangGraph, FAISS, Open-Meteo) and saved in [examples/example_traces.txt](file:///c:/Users/LAPTOP%20WORLD/OneDrive/Desktop/Task/examples/example_traces.txt) and [examples/example_traces.jsonl](file:///c:/Users/LAPTOP%20WORLD/OneDrive/Desktop/Task/examples/example_traces.jsonl):

1. **RAG Only — `"What are the visa and entry requirements for Tokyo?"`**
   - Selected `search_destination_guide(query="Tokyo visa and entry requirements")` in `4.6 ms` (`count=1`, `top_score=0.1583`, `relevance_status="medium"`, `retrieved_destinations=["Tokyo, Japan"]`, `retrieved_topics=["Visa & Entry"]`).
   - Synthesized general entry notes + 90-day visa-free nationalities + simplified reference disclaimer.
2. **Weather Only — `"What is the weather like in Reykjavik in January?"`**
   - Selected `get_weather_forecast(city="Reykjavik", date_or_month="January")` in `3787.0 ms` (`data_type="historical_climatology"`, `-1.9°C` to `2.0°C`, `45.8 mm`, `cold, typically overcast`).
3. **Multi-Tool Parallel — `"What should I pack for Tokyo in November?"`**
   - LangGraph `Send` executed `search_destination_guide` (`3.4 ms`, `tokyo_packing_tips_1` `0.1636` + `tokyo_local_customs_1` `0.1508`, `relevance_status="high"`) in parallel with `get_weather_forecast` (`1697.4 ms`, `historical_climatology`, `7.6°C` to `15.7°C`, `127.0 mm`).
   - Synthesized seasonal layering with Tokyo walking/train/shoe-removal tips.
4. **Out-of-Scope — `"Can you book my flight to Tokyo for November 10?"`**
   - `0` tools invoked (`status="out_of_scope"` in `1373.9 ms`); clearly declined booking and stated supported destinations.

---

## 11. Testing Instructions & Results

```bash
python -m pytest -v
```

**Verified Result:** **38 passed** (using stubbed/scripted LLMs and `httpx.MockTransport` HTTP mocks so tests run deterministically offline):
- [tests/test_destination_guide.py](file:///c:/Users/LAPTOP%20WORLD/OneDrive/Desktop/Task/tests/test_destination_guide.py) (10 tests: chunking, all 4 official cities, all 20 city×topic combinations, cross-destination isolation, unsupported cities `Paris`/`Cairo`/`Dubai`, irrelevant query, score ordering, LRU cache)
- [tests/test_weather_tool.py](file:///c:/Users/LAPTOP%20WORLD/OneDrive/Desktop/Task/tests/test_weather_tool.py) (8 tests: forecast, archive climatology, unknown city, incomplete payload, timeout, HTTP 503, input validation, geocoding/TTL cache)
- [tests/test_tool_selection.py](file:///c:/Users/LAPTOP%20WORLD/OneDrive/Desktop/Task/tests/test_tool_selection.py) (14 tests: RAG-only, Weather-only, multi-tool parallel `Send`, direct response, unknown destination, out-of-scope, clarification, empty/oversized input, validation isolation, LLM/RAG errors, max steps, non-null trace checks, 503 retry)
- [tests/test_integration.py](file:///c:/Users/LAPTOP%20WORLD/OneDrive/Desktop/Task/tests/test_integration.py), [tests/test_cli_and_config.py](file:///c:/Users/LAPTOP%20WORLD/OneDrive/Desktop/Task/tests/test_cli_and_config.py), [tests/test_web.py](file:///c:/Users/LAPTOP%20WORLD/OneDrive/Desktop/Task/tests/test_web.py) (6 tests: end-to-end LangGraph packing + JSONL start/end logs, settings/schemas/CLI, FastAPI endpoints)

---

## 12. Known Limitations, Future Improvements & Scalability

### Known Limitations
- **4-City Reference Dataset:** Guides cover only Tokyo, Reykjavik, Bangkok, and Barcelona (simplified reference text, not authoritative/up-to-date travel or visa advice).
- **Stateless Requests:** Each `TripMateAgent.run()` call starts with an empty message list (no cross-turn conversation memory).
- **Single-Year Archive Baseline:** Monthly climate lookups summarize one recent completed year rather than a 30-year climate normal.
- **Lexical Default Embedder:** `local_tfidf` works offline in milliseconds; deep semantic synonyms require `gemini` or `sentence_transformer` embeddings.

### Future Improvements
- Add LangGraph checkpointers (`MemorySaver` / SQLite) for multi-turn conversation memory.
- Use dense embeddings (`gemini-embedding-001`) with persisted FAISS indexes and multi-year climate normals.
- Add `asyncio` / `httpx.AsyncClient` end-to-end async execution and an automated live evaluation suite.

### Scalability Discussion
1. **4 → Hundreds of Cities:** Partition FAISS (`IndexIVFPQ`/HNSW) or use Qdrant/pgvector with metadata pre-filtering, incremental content-hashed ingestion, BM25 + dense hybrid RRF, and cross-encoder reranking.
2. **Caching Repeated Queries:** Use Redis TTL caches for weather/tool results and a semantic query cache (`>0.96` cosine similarity) before LLM invocation.
3. **Reducing LLM API Costs:** Route simple queries through fast lightweight models (`gemini-3.5-flash-lite`), compress retrieved payloads, and enforce cheap input/scope validation upfront.
4. **Tool-Selection Latency as Tools Grow:** Introduce **Tool RAG** (index tool descriptions and inject only top-k relevant tool schemas per query) alongside parallel tool execution.
