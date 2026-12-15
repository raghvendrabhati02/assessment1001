# TripMate AI — Agentic Travel Assistant

**Loom Walkthrough Video:** https://www.loom.com/share/ed8274a52c6b4243851c4970442c5319

## 1. Project Overview

TripMate AI is a modular Python AI agent built to help travelers plan trips by answering natural-language questions about **visa and entry requirements**, **best time to visit**, **local customs**, **packing advice**, **safety notes**, and **weather forecasts**.

Rather than relying on fixed scripts or keyword-based tool routing, TripMate uses a **LangGraph `StateGraph`** orchestrator with **Google Gemini (`google-genai`)** function calling to dynamically decide per query whether to answer directly, call one tool, or chain multiple tools together.

---

## 2. Features

- **LangGraph Orchestration (`StateGraph`):** Explicit graph nodes for input validation (`validate_input`), LLM reasoning (`agent_reason`), parallel tool fan-out (`execute_tool` via LangGraph `Send` + `operator.add` reducers), response finalization (`finalize_response`), and step-limit fallback (`fallback_max_steps`).
- **Dynamic Zero/Single/Multi-Tool Routing & Parallel Execution:** Handles out-of-scope refusals (0 tools), visa/customs/weather lookups (1 tool), and packing recommendations running RAG + Weather concurrently in parallel (2 tools).
- **FAISS-Backed Destination RAG (`search_destination_guide`):** Section-aware chunking with provenance headers (`[Destination: City, Country | Topic: Topic]`), cosine similarity via `IndexFlatIP`, strict destination metadata filtering, topic-aware retrieval, confidence scoring, and LRU query caching over 4 cities (`Tokyo`, `Paris`, `Cairo`, `Reykjavik`).
- **Live Keyless Weather Tool (`get_weather_forecast`):** Open-Meteo geocoding paired with `/v1/forecast` (0–15 days ahead, `data_type: forecast`) and `/v1/archive` (monthly/historical baselines, `data_type: historical_climatology`).
- **Observable Reasoning & Tool Trace:** Every trace captures query receipt, tool-selection decisions with **non-null LLM `why` explanations**, arguments, execution category (`rag` / `weather`), status, duration, concise output summary, and final response generation.
- **CLI & Dark-Theme Web UI:** Terminal CLI (`--verbose`, `--json`) and FastAPI web interface with Markdown rendering, loading states, tool status pills, and readable trace cards.

---

## 3. Technology Stack

- **Language:** Python 3.10+ (verified on Python 3.11.0)
- **Agent Orchestration:** `langgraph` (`StateGraph`) + `google-genai` (`gemini-3.5-flash-lite`)
- **Vector Store & Retrieval:** `faiss-cpu` (`IndexFlatIP`), `numpy`, pluggable embeddings (`local_tfidf`, `gemini`, `sentence_transformer`)
- **Weather API & HTTP:** Open-Meteo Geocoding, Forecast, and Historical Archive APIs via `httpx`
- **Validation & Config:** `pydantic`, `python-dotenv`
- **Web & API:** `fastapi`, `uvicorn`
- **Testing:** `pytest`

---

## 4. Architecture Diagram

```mermaid
flowchart TD
    User([User Query]) --> Entry[CLI / FastAPI Web UI]
    Entry --> Validate[LangGraph: validate_input]
    Validate -->|Invalid| EndNode([END])
    Validate -->|Valid| Reason[LangGraph: agent_reason<br/>GeminiLLMClient via google-genai]

    Reason -->|LLM Error| EndNode
    Reason -->|LangGraph Send Parallel Fan-Out| Exec[LangGraph: execute_tool<br/>ToolRegistry + Pydantic]
    Reason -->|No Tool Calls| Finalize[LangGraph: finalize_response]
    Reason -->|Max Steps| Fallback[LangGraph: fallback_max_steps]

    Exec -->|search_destination_guide| RAG[DestinationGuideTool<br/>FAISS IndexFlatIP + LRU Cache]
    RAG --> Data[(data/destinations.json)]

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

## 5. Installation Instructions

```bash
git clone https://github.com/raghvendrabhati02/assessment1001.git
cd assessment1001
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

---

## 6. Environment Configuration

Copy `.env.example` to `.env` and set your Gemini API key (`.env` is gitignored):

```bash
cp .env.example .env
```

| Variable | Default | Purpose |
| --- | --- | --- |
| `GEMINI_API_KEY` | *(required for live LLM)* | Google Gemini API key |
| `TRIPMATE_MODEL` | `gemini-3.5-flash-lite` | Gemini model used by `GeminiLLMClient` |
| `TRIPMATE_EMBEDDING_BACKEND` | `local_tfidf` | `local_tfidf`, `gemini`, or `sentence_transformer` |
| `TRIPMATE_EMBEDDING_MODEL` | `gemini-embedding-001` | Embedding model for `gemini` / `sentence_transformer` |
| `TRIPMATE_MAX_AGENT_STEPS` | `6` | Maximum LangGraph reasoning iterations |
| `TRIPMATE_WEATHER_TIMEOUT_SEC` | `8.0` | HTTP timeout for Open-Meteo requests |
| `TRIPMATE_RAG_TOP_K` | `3` | Maximum chunks returned per RAG search |
| `TRIPMATE_RAG_MIN_SCORE` | `0.08` | Cosine similarity floor to filter noise |
| `TRIPMATE_TRACE_LOG_FILE` | `logs/tripmate_traces.jsonl` | Structured JSONL trace log destination |

---

## 7. How to Run the Project

### Terminal CLI
```powershell
$env:PYTHONPATH="src"
# Single query with reasoning trace:
python -m tripmate.cli "What should I pack for Tokyo in November?" --verbose

# Interactive chat loop:
python -m tripmate.cli --verbose
```

### Localhost Web UI (FastAPI + Uvicorn)
```powershell
$env:PYTHONPATH="src"
python -m uvicorn tripmate.web:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in your browser.

### 4-Scenario Live Demo Script
```powershell
$env:PYTHONPATH="src"
python scripts/run_demo.py --live
```

---

## 8. Tool Schemas & Descriptions Provided to the LLM

`ToolRegistry.gemini_function_declarations()` dynamically builds JSON schemas from Pydantic models in [src/tripmate/tools/registry.py](src/tripmate/tools/registry.py). Both schemas require a `reason` field so the LLM records *why* each tool is invoked before execution strips `reason` and calls the clean Python tool signature.

### 1. `search_destination_guide(query: str) -> list[str]`
- **Description:** *"Search TripMate's destination knowledge base for visa/entry requirements, best time to visit, local customs, destination-specific packing tips, and safety notes. Currently indexed destinations: Tokyo, Japan, Paris, France, Cairo, Egypt, Reykjavik, Iceland."*
- **LLM Schema Parameters:**
  ```json
  {
    "type": "object",
    "properties": {
      "query": {
        "type": "string",
        "description": "Natural-language question or topic to look up in the destination guide (e.g., 'Tokyo packing tips and customs', 'Cairo visa requirements')."
      },
      "reason": {
        "type": "string",
        "description": "Concise 1-sentence explanation of why search_destination_guide is needed for this query."
      }
    },
    "required": ["query", "reason"]
  }
  ```

### 2. `get_weather_forecast(city: str, date_or_month: str) -> dict`
- **Description:** *"Retrieve weather conditions, temperature range in Celsius, and precipitation for a city and a specific date or month. Use this whenever weather, climate, temperature, or seasonal packing advice is requested."*
- **LLM Schema Parameters:**
  ```json
  {
    "type": "object",
    "properties": {
      "city": {
        "type": "string",
        "description": "Destination city name, e.g. 'Tokyo', 'Paris', 'Cairo', 'Reykjavik'."
      },
      "date_or_month": {
        "type": "string",
        "description": "Target travel month (e.g. 'November') or ISO date (e.g. '2026-12-20')."
      },
      "reason": {
        "type": "string",
        "description": "Concise 1-sentence explanation of why get_weather_forecast is needed for this query."
      }
    },
    "required": ["city", "date_or_month", "reason"]
  }
  ```

---

## 9. Four Example Queries with Actual Execution Traces

All four traces below were captured live via `python scripts/run_demo.py --live` (`gemini-3.5-flash-lite`, LangGraph `StateGraph`, FAISS RAG, and Open-Meteo). Full traces are stored in [examples/example_traces.txt](examples/example_traces.txt) and [examples/example_traces.jsonl](examples/example_traces.jsonl).

### Example 1 — Visa Question (RAG Only)
- **Query:** `"What are the visa and entry requirements for Tokyo?"`
- **Trace:**
  ```text
  [Step 0] (query_received) Received user query.
  [Step 1] (llm_decision) Selected 1 tool(s) to invoke.
      planned_calls: [{'tool': 'search_destination_guide', 'arguments': {'query': 'Tokyo visa and entry requirements'}, 'why': 'Retrieve specific visa, entry rules, and passport requirements for Tokyo, Japan.'}]
  [Step 1] (tool_call) Executed search_destination_guide in 3.6 ms
      why: Retrieve specific visa, entry rules, and passport requirements for Tokyo, Japan.
      result_summary: {'count': 1, 'top_score': 0.2455, 'relevance_status': 'high', 'retrieved_destinations': ['Tokyo, Japan'], 'retrieved_topics': ['Visa & Entry']}
  [Step 2] (llm_decision) Synthesized final answer from 1 tool call(s) (search_destination_guide).
  [Step 2] (final_answer) Produced final response.
  ```
- **Output Summary:** Separates general entry requirements (passport validity, Visit Japan Web QR declarations, onward travel) from nationality-specific 90-day visa-free short stays (US, UK, EU, Canada, Australia) and advises checking official embassy rules for the traveler's citizenship.

### Example 2 — Weather Question (Weather Only)
- **Query:** `"What is the weather like in Reykjavik in January?"`
- **Trace:**
  ```text
  [Step 0] (query_received) Received user query.
  [Step 1] (llm_decision) Selected 1 tool(s) to invoke.
      planned_calls: [{'tool': 'get_weather_forecast', 'arguments': {'date_or_month': 'January', 'city': 'Reykjavik'}, 'why': "Retrieve the historical seasonal climate baseline and temperatures for Reykjavik in January to answer the user's weather question."}]
  [Step 1] (tool_call) Executed get_weather_forecast in 3275.2 ms
      result_summary: {'city': 'Reykjavik, Iceland', 'date_or_month': 'January', 'status': 'ok', 'data_type': 'historical_climatology', 'source': 'open-meteo-archive', 'conditions': 'cold, typically overcast', 'temp_range_c': [-2.1, 1.9], 'precipitation_mm': 45.8}
  [Step 2] (llm_decision) Synthesized final answer from 1 tool call(s) (get_weather_forecast).
  ```
- **Output Summary:** Reports `-2.1°C to 1.9°C`, cold overcast conditions, `45.8 mm` precipitation, and explicitly notes the figures come from historical seasonal climatology.

---

## 10. Multi-Tool Execution Example (Packing Query: RAG + Weather)

- **Query:** `"What should I pack for Tokyo in November?"`
- **Trace:**
  ```text
  [Step 0] (query_received) Received user query.
  [Step 1] (llm_decision) Selected 2 tool(s) to invoke in parallel.
      planned_calls:
        - search_destination_guide({'query': 'Tokyo packing tips and customs'})
          why: Retrieve destination-specific packing tips and cultural customs for Tokyo to help the user prepare.
        - get_weather_forecast({'date_or_month': 'November', 'city': 'Tokyo'})
          why: Retrieve expected weather conditions and temperatures in Tokyo for November to guide clothing choices.
  [Step 1] (tool_call) Executed search_destination_guide in 7.9 ms -> {'count': 2, 'top_score': 0.1337, 'relevance_status': 'medium', 'retrieved_destinations': ['Tokyo, Japan'], 'retrieved_topics': ['Packing Tips', 'Local Customs'], 'retrieved_scores': [0.1337, 0.1042]}
  [Step 1] (tool_call) Executed get_weather_forecast in 2374.3 ms -> {'city': 'Tokyo, Japan', 'data_type': 'historical_climatology', 'conditions': 'chilly, typically overcast', 'temp_range_c': [7.7, 15.9], 'precipitation_mm': 127.0}
  [Step 2] (llm_decision) Synthesized final answer from 2 tool call(s) (search_destination_guide, get_weather_forecast).
  [Step 2] (final_answer) Produced final response.
  ```
- **Output Summary:** Synthesizes `7.7°C–15.9°C` / `127.0 mm` rainfall layering advice (sweaters, medium-weight coat, compact umbrella) with Tokyo guide essentials (easy slip-on walking shoes for temples/ryokan, coin pouch + yen cash alongside Suica/PASMO, Type A 100V plug adapter, small trash pouch, and earthquake alert app).

---

## 11. Out-of-Scope Example (Zero Tools)

- **Query:** `"Can you book my flight to Tokyo for November 10?"`
- **Trace:**
  ```text
  [Step 0] (query_received) Received user query.
  [Step 1] (llm_decision) Declined out-of-scope request directly without calling tools. (status=out_of_scope)
  [Step 1] (final_answer) Produced final response.
  ```
- **Output:** *"I cannot book flights or make reservations for you. TripMate can help you with travel planning information such as visa and entry requirements, best times to visit, local customs, safety notes, packing advice, and weather forecasts for supported destinations..."*

---

## 12. Design Decisions & Assumptions

1. **LangGraph `StateGraph` + Protocol-Abstracted `LLMClient`:** LangGraph manages explicit state transitions (`validate_input → agent_reason → execute_tool` via `Send` parallel fan-out `→ finalize_response`) while speaking a normalized `LLMClient` interface so `GeminiLLMClient` runs live and offline tests exercise the exact same compiled graph deterministically.
2. **LLM-Generated `reason` Parameter in Tool Schemas:** Rather than exposing raw hidden chain-of-thought or leaving `reason: null`, tool schemas require a concise `reason` argument from the LLM and strip it before calling the underlying tool function.
3. **Section-Aware Chunking + Strict Destination & Topic Metadata Filtering:** Chunks keep `[Destination: City, Country | Topic: Topic]` prefixes and sentence overlap. Retrieval uses FAISS `IndexFlatIP` cosine similarity paired with strict destination metadata filtering (preventing cross-city leakage such as Paris or Cairo chunks appearing in Tokyo queries), topic-aware filtering, `unknown_destination` / `no_relevant_match` fallbacks, and genuine unboosted similarity scores, while preserving pure semantic lookup for queries without a named destination.
4. **Open-Meteo Forecast vs. Archive Distinction:** Dates within 15 days hit `/v1/forecast` (`data_type: forecast`); month names or distant dates hit `/v1/archive` (`data_type: historical_climatology`).
5. **Destination Data Pack Assumption:** Since no external file was provided in the workspace, [data/destinations.json](data/destinations.json) contains a structured 4-city pack; alternate packs matching the JSON schema can be configured via `TRIPMATE_DATA_PATH`.

---

## 13. Error Handling

| Failure Scenario | Handling Mechanism |
| --- | --- |
| Empty or oversized query (`>2000` chars) | Caught in `validate_input` node before any LLM/tool call (`status="error"`). |
| Unknown / non-alphabetic city | Rejected in `WeatherTool` validation or empty Open-Meteo geocoding (`data_type="error"`). |
| Unrecognized date or incomplete API payload | Structured `WeatherForecast(status="error", ...)` returned instead of guessing. |
| Weather API timeout / HTTP 5xx | Caught via `httpx.TimeoutException` / `HTTPError`; logged and reported transparently. |
| RAG retrieval error or low confidence | `ToolRegistry.execute` isolates exceptions into `tool_error`; `low_confidence` flags weak matches. |
| Invalid tool args or infinite tool loop | Pydantic `ValidationError` isolated per call; `max_steps` routes to `fallback_max_steps`. |
| LLM provider error / missing API key | `agent_reason` catches provider errors cleanly; CLI fails fast with exit code `1`. |

---

## 14. Testing Instructions & Results

Run the full automated test suite (uses `ScriptedLLMClient` and `httpx.MockTransport` so no API costs or network access are required):

```bash
python -m pytest -v
```

**Latest Verified Result:** **36 passed** across:
- [tests/test_destination_guide.py](tests/test_destination_guide.py) (chunking, FAISS retrieval across all 4 cities, destination/topic isolation, unknown destinations, LRU cache, score ordering, empty/unrelated queries)
- [tests/test_weather_tool.py](tests/test_weather_tool.py) (short-range forecast, monthly archive climatology, geocoding & TTL caching, unknown city, incomplete payload, timeout, HTTP 503, input validation)
- [tests/test_tool_selection.py](tests/test_tool_selection.py) (RAG-only, weather-only, multi-tool parallel `Send` execution, out-of-scope, ambiguous clarification, empty/oversized input, tool validation error, LLM failure & 503 retry, RAG failure, max-step guard, non-null trace checks)
- [tests/test_integration.py](tests/test_integration.py) (end-to-end LangGraph multi-tool packing flow + `tool_started`/`tool_executed` JSONL trace verification)
- [tests/test_cli_and_config.py](tests/test_cli_and_config.py) & [tests/test_web.py](tests/test_web.py) (settings, Gemini schema declarations, CLI exit/verbose output, FastAPI `/`, `/api/health`, `/api/chat`)

---

## 15. Known Limitations

- **Destination Guide Scope:** Only 4 cities are indexed in `data/destinations.json`; queries about other cities must fall back to Open-Meteo weather only.
- **Stateless Requests:** Each `TripMateAgent.run()` invocation is single-turn without cross-turn session memory.
- **Single-Year Archive Baseline:** Monthly climate baselines summarize one completed year's calendar month rather than a 30-year climate normal.
- **Lexical Default Embedder:** `local_tfidf` works offline in milliseconds but captures deep semantic synonyms less effectively than `gemini` or `sentence_transformer` embeddings.

---

## 16. Future Improvements

- Persist multi-turn conversation memory via LangGraph checkpointers (`MemorySaver` / SQLite) for follow-up questions.
- Use dense embeddings (`gemini-embedding-001`) with disk-persisted FAISS indexes and multi-year climate normals.
- Add an automated live evaluation benchmark over 30+ queries to track tool-selection accuracy and groundedness.

---

## Scalability Considerations

1. **Scaling RAG from 4 Cities to Several Hundred:**
   - Replace in-memory `IndexFlatIP` with a two-stage pipeline: metadata-filtered vector search (e.g., `city`, `country`, `topic` in Qdrant/pgvector or partitioned FAISS `IndexIVFPQ`/HNSW) followed by a cross-encoder reranker on top candidates.
   - Persist embeddings and run incremental, content-hashed ingestion jobs so updating one city never re-embeds the whole corpus.
   - Pair dense semantic embeddings with BM25 hybrid retrieval (Reciprocal Rank Fusion) to preserve exact proper-noun recall (`Suica`, `ETIAS`) at scale.
2. **Avoiding Redundant Tool Calls & LLM Calls:**
   - Cache normalized tool responses in Redis (e.g., 24h TTL for monthly climate baselines, 1–3h TTL for short-range forecasts).
   - Add a semantic query cache (cosine similarity > 0.96) before invoking LangGraph, and deduplicate repeated identical tool calls within a trace.
3. **Reducing LLM API Costs at High Volume:**
   - Route routine lookups through lightweight fast models (`gemini-3.5-flash-lite`), escalating only complex multi-destination comparisons to larger models.
   - Cap `rag_top_k` tightly (`2–3` chunks), compress tool JSON payloads before synthesis, and enforce cheap input/scope validation before LLM calls.
4. **Keeping Tool-Selection Latency Low as Tools Grow:**
   - Introduce **Tool RAG** (index tool descriptions in a vector store and inject only the top 3–5 relevant schemas per query instead of dozens of schemas).
   - Run independent selected tools concurrently via async execution in LangGraph.
