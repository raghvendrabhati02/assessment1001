# TripMate — Agentic AI Travel Planning Assistant

TripMate is a modular Python AI agent that helps travelers plan trips by dynamically deciding which tools to invoke for natural-language questions covering **visa/entry rules**, **best time to visit**, **local customs**, **packing advice**, **safety notes**, and **weather forecasts**.

Instead of brittle keyword routing or hardcoded scripts, TripMate uses native LLM function calling (`google-genai`) paired with:
- A **FAISS-backed RAG tool** (`search_destination_guide`) over a structured 4-city destination knowledge base (`Tokyo`, `Paris`, `Cairo`, `Reykjavik`).
- A **keyless live Weather tool** (`get_weather_forecast`) powered by Open-Meteo (supporting both 16-day forecasts for upcoming dates and historical monthly climate baselines for any month).
- Full **reasoning & tool-call tracing**, structured JSONL logging, input validation, and out-of-scope refusal.

---

## Project Structure

```text
├── data/
│   └── destinations.json          # 4-city destination data pack (Tokyo, Paris, Cairo, Reykjavik)
├── docs/
│   └── architecture.md            # Standalone architecture diagram and flow notes
├── examples/
│   ├── example_traces.txt         # Human-readable example runs (RAG, Weather, Multi-tool, Out-of-scope)
│   └── example_traces.jsonl       # Structured JSONL trace logs from the example runs
├── scripts/
│   └── run_demo.py                # Reproducible demo script (--live or offline demo LLM with real tools)
├── src/tripmate/
│   ├── config.py                  # Environment variable configuration via python-dotenv + Pydantic
│   ├── logging_config.py          # Structured JSON formatter & trace file persistence
│   ├── models.py                  # Shared Pydantic schemas (WeatherForecast, AgentResponse, etc.)
│   ├── cli.py                     # Single-query and interactive CLI (--verbose, --json)
│   ├── rag/
│   │   ├── chunker.py             # Section-aware chunking with city/topic context headers
│   │   ├── embeddings.py          # Pluggable Embedder (local_tfidf, gemini, sentence_transformer)
│   │   └── knowledge_base.py      # FAISS IndexFlatIP ingestion & hybrid city-affinity retrieval
│   ├── tools/
│   │   ├── destination_guide.py   # Module 2: search_destination_guide(query: str) -> list[str]
│   │   ├── weather.py             # Module 3: get_weather_forecast(city: str, date_or_month: str) -> dict
│   │   └── registry.py            # Tool schemas, Pydantic arg validation, exception isolation
│   └── agent/
│       ├── prompts.py             # System prompt governing tool use, multi-tool synthesis, and scope
│       ├── llm_client.py          # LLMClient protocol & GeminiLLMClient (google-genai SDK)
│       └── orchestrator.py        # TripMateAgent ReAct loop, trace builder, error fallbacks
└── tests/
    ├── test_destination_guide.py  # Unit tests for chunking & FAISS RAG retrieval
    ├── test_weather_tool.py       # Unit tests for Open-Meteo parsing, errors, timeouts (MockTransport)
    ├── test_tool_selection.py     # Unit tests for single-tool, multi-tool, no-tool, validation & max steps
    ├── test_integration.py        # End-to-end multi-tool packing flow + JSONL trace verification
    └── test_cli_and_config.py     # Configuration, declaration schema, and CLI tests
```

---

## Setup & Run Instructions

### 1. Prerequisites
- Python **3.10+** (verified on Python 3.11.0)
- A Google Gemini API key (for live LLM inference)

### 2. Installation
```bash
git clone <your-repo-url>
cd Task
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

### 3. Configuration
Copy `.env.example` to `.env` and add your Gemini API key:
```bash
cp .env.example .env
```
Key environment variables (all loaded via `src/tripmate/config.py`):
- `GEMINI_API_KEY`: Your Gemini API key.
- `TRIPMATE_MODEL`: Defaults to `gemini-3.5-flash-lite`.
- `TRIPMATE_EMBEDDING_BACKEND`: `local_tfidf` (zero-download offline default), `gemini`, or `sentence_transformer`.
- `TRIPMATE_MAX_AGENT_STEPS`: Max ReAct loop turns (default `6`).
- `TRIPMATE_WEATHER_TIMEOUT_SEC`: HTTP timeout for Open-Meteo (default `8.0`).
- `TRIPMATE_TRACE_LOG_FILE`: Path for structured JSONL logs (default `logs/tripmate_traces.jsonl`).

### 4. Running TripMate

**Single query with full reasoning trace (`--verbose`):**
```bash
tripmate "What should I pack for Tokyo in November?" --verbose
```
*(Or without editable install: `PYTHONPATH=src python -m tripmate.cli "What should I pack for Tokyo in November?" --verbose`)*

**Interactive chat mode:**
```bash
tripmate --verbose
```

**Localhost web UI (FastAPI + Uvicorn):**
```bash
PYTHONPATH=src python -m uvicorn tripmate.web:app --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000
```

**Run the 4-scenario demo script (live Gemini or offline demo LLM with real RAG + live Open-Meteo):**
```bash
# With GEMINI_API_KEY configured:
python scripts/run_demo.py --live

# Without an API key (uses scripted LLM decisions + real FAISS RAG + live Open-Meteo):
python scripts/run_demo.py
```

### 5. Running Tests
```bash
python -m pytest -v
```

---

## Architecture Overview

```mermaid
flowchart TD
    User([User Query]) --> CLI[CLI / Python API]
    CLI --> Agent[TripMateAgent Orchestrator<br/>Validation + Tool Loop + Trace Builder]

    Agent -->|Messages + Tool Declarations| LLM[GeminiLLMClient<br/>google-genai SDK]
    LLM -->|Tool Calls or Final Answer| Agent

    Agent --> Registry[ToolRegistry<br/>Pydantic Validation + Error Isolation]
    Registry -->|search_destination_guide| RAG[DestinationGuideTool<br/>FAISS IndexFlatIP + Section Chunker]
    RAG --> Data[(data/destinations.json)]

    Registry -->|get_weather_forecast| Weather[WeatherTool<br/>Open-Meteo Geocoding]
    Weather -->|Dates <= 15 days| Forecast[(Open-Meteo Forecast API)]
    Weather -->|Months / Future Dates| Archive[(Open-Meteo Archive API)]

    Agent -->|JSONL Events| Logs[(logs/tripmate_traces.jsonl)]
    Agent -->|Answer + Trace| User
```

**Request Flow:**
1. `TripMateAgent.run()` validates input (non-empty, length-bounded) and starts a reasoning trace.
2. `GeminiLLMClient` evaluates the query against the system prompt and tool declarations.
3. If tools are needed, `ToolRegistry.execute()` validates arguments with Pydantic, isolates exceptions/timeouts, records execution latency, and feeds tool results back into the conversation.
4. Once sufficient context is gathered (or immediately for out-of-scope / clarification queries), the LLM synthesizes a grounded answer and returns an `AgentResponse` containing both the answer and the step-by-step trace.

See [docs/architecture.md](docs/architecture.md) for full details.

---

## Tool Schemas (Provided to the LLM)

`ToolRegistry.gemini_function_declarations()` dynamically generates these JSON-schema declarations from Pydantic models in `src/tripmate/tools/registry.py`:

### 1. `search_destination_guide`
- **Description:** *"Search TripMate's destination knowledge base for visa/entry requirements, best time to visit, local customs, destination-specific packing tips, and safety notes. Currently indexed destinations: Tokyo, Japan, Paris, France, Cairo, Egypt, Reykjavik, Iceland."*
- **Parameters:**
  ```json
  {
    "type": "object",
    "properties": {
      "query": {
        "type": "string",
        "description": "Natural-language question or topic to look up in the destination guide (e.g., 'Tokyo packing tips and customs', 'Cairo visa requirements')."
      }
    },
    "required": ["query"]
  }
  ```

### 2. `get_weather_forecast`
- **Description:** *"Retrieve weather conditions, temperature range in Celsius, and precipitation for a city and a specific date or month. Use this whenever weather, climate, temperature, or seasonal packing advice is requested."*
- **Parameters:**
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
      }
    },
    "required": ["city", "date_or_month"]
  }
  ```

---

## Example Runs & Traces

The traces below were captured live via `python scripts/run_demo.py --live` using `gemini-3.5-flash-lite`, the FAISS destination guide, and live Open-Meteo APIs (full outputs are saved in [examples/example_traces.txt](examples/example_traces.txt) and [examples/example_traces.jsonl](examples/example_traces.jsonl)).

### Example 1 — Single-Tool (RAG Only)
- **Input:** `"What are the local customs I should know before visiting Paris?"`
- **Trace:**
  ```text
  [Step 0] (query_received) Received user query.
  [Step 1] (llm_decision) Selected 1 tool(s) to invoke.
      planned_calls: [{'tool': 'search_destination_guide', 'arguments': {'query': 'Paris local customs and etiquette'}}]
  [Step 1] (tool_call) Executed search_destination_guide in 6.0 ms -> returned 3 Paris chunks (Local Customs, Safety Notes, Packing Tips)
  [Step 2] (llm_decision) Synthesized final answer after 1 tool call(s).
  ```
- **Output:** Explains greeting with *"Bonjour"* / *"Bonsoir"*, France's included *"service compris"* tipping etiquette (optional 5–10% for exceptional service), and keeping conversation volume moderate in cafes and on the Metro.

### Example 2 — Single-Tool (Weather Only)
- **Input:** `"What is the weather like in Reykjavik in January?"`
- **Trace:**
  ```text
  [Step 0] (query_received) Received user query.
  [Step 1] (llm_decision) Selected 1 tool(s) to invoke.
      planned_calls: [{'tool': 'get_weather_forecast', 'arguments': {'date_or_month': 'January', 'city': 'Reykjavik'}}]
  [Step 1] (tool_call) Executed get_weather_forecast in 10629.8 ms
      result: {'city': 'Reykjavik, Iceland', 'date_or_month': 'January', 'status': 'ok', 'source': 'open-meteo-archive', 'conditions': 'cold, typically overcast', 'temp_range_c': [-2.1, 1.9], 'precipitation_mm': 45.8}
  [Step 2] (llm_decision) Synthesized final answer after 1 tool call(s).
  ```
- **Output:** `"In January, Reykjavik experiences cold, typically overcast weather. The temperature generally ranges from a low of -2.1°C to a high of 1.9°C. You can also expect some precipitation, with an average of around 45.8 mm for the month."`

### Example 3 — Multi-Tool Reasoning (RAG + Weather Combined)
- **Input:** `"What should I pack for Tokyo in November?"`
- **Trace:**
  ```text
  [Step 0] (query_received) Received user query.
  [Step 1] (llm_decision) Selected 2 tool(s) to invoke.
      planned_calls:
        1. search_destination_guide({'query': 'Tokyo packing tips and customs'})
        2. get_weather_forecast({'city': 'Tokyo', 'date_or_month': 'November'})
  [Step 1] (tool_call) Executed search_destination_guide in 1.0 ms -> Tokyo Packing Tips, Safety Notes, Local Customs
  [Step 1] (tool_call) Executed get_weather_forecast in 10063.9 ms -> {'city': 'Tokyo, Japan', 'conditions': 'chilly, typically overcast', 'temp_range_c': [7.7, 15.9], 'precipitation_mm': 127.0}
  [Step 2] (llm_decision) Synthesized final answer after 2 tool call(s).
  ```
- **Output:** Synthesizes November's chilly `7.7°C to 15.9°C` / `127.0 mm` weather (layers, medium coat, compact umbrella) with Tokyo-specific guide insights (easy slip-on walking shoes for shrines/ryokan, coin pouch + yen cash alongside Suica/PASMO, Type A adapter, small trash pouch, and earthquake alert app).

### Example 4 — Out-of-Scope Handling (Zero Tools)
- **Input:** `"Can you book my flight to Tokyo for November 10?"`
- **Trace:**
  ```text
  [Step 0] (query_received) Received user query.
  [Step 1] (llm_decision) Answered directly without invoking tools. (status=out_of_scope)
  [Step 1] (final_answer) Produced final response.
  ```
- **Output:** `"I cannot book flights or handle reservations, as my capabilities are strictly limited to providing travel planning information—such as visa requirements, best times to visit, local customs, packing advice, safety notes, and weather forecasts."`

---

## Design Decisions & Assumptions

1. **Direct SDK Orchestrator vs. Heavy Agent Framework:**
   Implemented a clean, explicit ReAct loop directly over `google-genai` behind an `LLMClient` protocol instead of pulling in a heavy graph framework. With 2 tools and a small bounded loop (`max_steps=6`), direct orchestration keeps tool schemas, reasoning traces, and error isolation completely transparent and easily testable without network dependency.
2. **Section-Aware Chunking + City-Affinity FAISS Retrieval:**
   Each destination section is chunked with sentence-boundary splitting and prefixed with `[Destination: <City>, <Country> | Topic: <Topic>]` so chunks never lose provenance. During retrieval (`DestinationKnowledgeBase.search`), FAISS `IndexFlatIP` cosine similarity is combined with a soft city-affinity boost when an indexed city is explicitly named—preventing cross-city keyword collisions (e.g., `"Tokyo local customs"` matching Cairo's `"local customs"`) while keeping purely semantic queries without a city name (e.g., `"shower before geothermal pools"`) working cleanly.
3. **Pluggable Embedding Backends:**
   `LocalTfidfEmbedder` (word unigrams/bigrams + character 4-grams, L2-normalized) is the default so the project runs and tests in milliseconds offline with zero model downloads, while `GeminiEmbedder` (`gemini-embedding-001`) and `SentenceTransformerEmbedder` (`all-MiniLM-L6-v2`) can be enabled via `TRIPMATE_EMBEDDING_BACKEND`.
4. **Open-Meteo Forecast + Archive Hybrid for Weather:**
   Short-range dates (0–15 days ahead) query Open-Meteo's `/v1/forecast` endpoint; month names (`"November"`) or distant future dates query `/v1/archive` for the most recent completed corresponding calendar month to produce realistic seasonal baselines, all behind a consistent `WeatherForecast` schema and `httpx` timeout/error handling.
5. **Sample Destination Data Pack:**
   Since no external data file was supplied in the workspace, `data/destinations.json` provides a structured 4-city pack (`Tokyo`, `Paris`, `Cairo`, `Reykjavik`). Any JSON file matching the schema can be swapped in via `TRIPMATE_DATA_PATH`.

---

## Known Limitations

- **Destination Guide Coverage:** The RAG guide only covers the 4 indexed cities (`Tokyo`, `Paris`, `Cairo`, `Reykjavik`). Queries about other cities will receive weather data (globally supported via Open-Meteo) but must be declined for destination guide details.
- **Single-Turn CLI State:** Each `agent.run(query)` call is stateless; follow-up turns in the interactive CLI do not yet persist multi-turn conversation history across prompts.
- **Seasonal Baseline Granularity:** Open-Meteo archive lookups summarize a single completed calendar year's month rather than a 10–30 year climatology average, and do not account for rare anomalous weather events.
- **Lexical Default Embedder:** `local_tfidf` handles morphology via character 4-grams but does not capture deep semantic synonyms (e.g., `"attire"` vs `"clothing"`) as well as `gemini` or `sentence_transformer` embeddings.

---

## Suggested Future Improvements

- Add **conversation memory** (session-scoped message history with sliding window summarization) for multi-turn trip planning in the CLI/API.
- Switch default embeddings in production to dense vectors (`gemini-embedding-001` or `bge-small-en-v1.5`) with **disk-persisted FAISS indexes** and multi-year climate normals.
- Add **async tool execution** (`asyncio.gather` + `httpx.AsyncClient`) so multi-tool calls like RAG + Weather execute concurrently rather than sequentially.
- Add an **automated LLM-judge / live evaluation suite** measuring tool-selection precision/recall and groundedness across 30+ real queries.

---

## Scalability Considerations

1. **Scaling RAG from 4 Cities to Several Hundred:**
   - Move from raw in-memory `IndexFlatIP` + JSON file to a **two-stage retrieval pipeline**: metadata pre-filtering (`city`, `country`, `topic` in Qdrant/pgvector/Milvus or FAISS `IndexIVFPQ` / HNSW partitioned by region) followed by a lightweight **cross-encoder reranker** on the top 15–20 candidates.
   - Persist pre-computed embeddings and run **incremental ingestion pipelines** keyed by content hash so adding or updating one city does not re-embed the entire corpus.
   - Use dense semantic embeddings (`gemini-embedding-001` or `text-embedding-3-small`) combined with BM25 hybrid search (Reciprocal Rank Fusion) to preserve exact proper-noun recall (e.g., `"Suica"`, `"ETIAS"`) across hundreds of destinations.

2. **Avoiding Redundant Tool Calls or LLM Calls for Repeated/Similar Queries:**
   - **Exact & Semantic Caching:** Cache normalized tool outputs (e.g., `(city, month)` weather baselines with a 24h TTL for seasonal queries and 1–3h TTL for short-range forecasts) in Redis/in-memory LRU.
   - **Semantic Query Cache:** Embed incoming user queries and check a fast cache index (cosine similarity > 0.96) before invoking the orchestrator LLM; also deduplicate identical tool calls within a single agent trace.

3. **Reducing LLM API Costs at Higher Query Volume:**
   - **Model Tiering / Routing:** Use a fast, low-cost model (`gemini-3.5-flash-lite`) for tool selection and simple lookups, escalating to a larger reasoning model only for complex multi-destination comparisons.
   - **Prompt & Context Compression:** Keep system prompts concise, cap `rag_top_k` tightly (`2–3` chunks), and strip verbose metadata before feeding tool outputs back to the synthesis step.
   - **Early Guardrails:** Validate inputs and catch obvious out-of-scope/unsupported patterns cheaply before invoking the LLM.

4. **Keeping Tool-Selection Latency Low as the Tool Catalog Grows:**
   - **Dynamic Tool Retrieval (Tool RAG):** Instead of stuffing 30–50 tool JSON schemas into every LLM context (which inflates token latency and degrades selection accuracy), index tool descriptions in a vector store and inject only the **top 3–5 relevant tools** per query.
   - **Hierarchical Routing & Parallel Execution:** Group tools into high-level domains (e.g., `DestinationInfo`, `LiveTravelData`) or execute independent selected tools concurrently via `asyncio`.
