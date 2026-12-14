"""FastAPI web interface and JSON API for TripMate."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from tripmate.agent.orchestrator import TripMateAgent, create_agent
from tripmate.config import Settings

HTML_UI = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>TripMate — Agentic Travel Assistant</title>
  <style>
    :root {
      --bg: #0f172a;
      --panel: #1e293b;
      --panel-2: #0b1220;
      --border: #334155;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --accent-2: #22c55e;
      --warn: #f59e0b;
      --err: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Inter, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: linear-gradient(160deg, #0b1120 0%, #0f172a 60%, #111827 100%);
      color: var(--text);
      min-height: 100vh;
    }
    .container {
      max-width: 1060px;
      margin: 0 auto;
      padding: 28px 20px 48px;
    }
    header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
      margin-bottom: 22px;
    }
    .brand h1 {
      margin: 0;
      font-size: 1.75rem;
      letter-spacing: -0.02em;
    }
    .brand p {
      margin: 4px 0 0;
      color: var(--muted);
      font-size: 0.95rem;
    }
    .badges {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
    }
    .badge {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 5px 12px;
      font-size: 0.8rem;
      color: var(--accent);
    }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 18px;
      margin-bottom: 18px;
      box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
    }
    .query-form {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
    }
    input[type="text"] {
      flex: 1 1 320px;
      background: var(--panel-2);
      border: 1px solid var(--border);
      color: var(--text);
      padding: 12px 14px;
      border-radius: 10px;
      font-size: 1rem;
      outline: none;
    }
    input[type="text"]:focus {
      border-color: var(--accent);
    }
    button.primary {
      background: var(--accent);
      color: #082f49;
      font-weight: 700;
      border: none;
      padding: 12px 20px;
      border-radius: 10px;
      cursor: pointer;
      font-size: 0.95rem;
    }
    button.primary:disabled {
      opacity: 0.6;
      cursor: wait;
    }
    .presets {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 12px;
    }
    .chip {
      background: var(--panel-2);
      color: var(--muted);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 6px 10px;
      font-size: 0.82rem;
      cursor: pointer;
    }
    .chip:hover {
      color: var(--text);
      border-color: var(--accent);
    }
    .grid {
      display: grid;
      grid-template-columns: 1.2fr 1fr;
      gap: 18px;
    }
    @media (max-width: 860px) {
      .grid { grid-template-columns: 1fr; }
    }
    .section-title {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin: 0 0 12px;
      font-size: 1rem;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }
    .status-pill {
      font-size: 0.75rem;
      padding: 3px 9px;
      border-radius: 999px;
      font-weight: 600;
      text-transform: none;
      letter-spacing: 0;
    }
    .status-ok { background: rgba(34, 197, 94, 0.15); color: var(--accent-2); }
    .status-out_of_scope { background: rgba(245, 158, 11, 0.15); color: var(--warn); }
    .status-clarification_needed { background: rgba(56, 189, 248, 0.15); color: var(--accent); }
    .status-error { background: rgba(239, 68, 68, 0.15); color: var(--err); }
    .answer-box {
      white-space: pre-wrap;
      line-height: 1.6;
      font-size: 0.98rem;
      color: var(--text);
    }
    .trace-list {
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    .trace-item {
      background: var(--panel-2);
      border: 1px solid var(--border);
      border-left: 3px solid var(--accent);
      border-radius: 8px;
      padding: 10px 12px;
      font-size: 0.85rem;
    }
    .trace-item.tool_error, .trace-item.error_fallback {
      border-left-color: var(--err);
    }
    .trace-item.tool_call {
      border-left-color: var(--accent-2);
    }
    .trace-head {
      font-weight: 600;
      margin-bottom: 4px;
    }
    .trace-meta {
      color: var(--muted);
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.78rem;
      white-space: pre-wrap;
      word-break: break-word;
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div class="brand">
        <h1>TripMate AI</h1>
        <p>Dynamic travel planning agent — FAISS destination RAG + live Open-Meteo weather</p>
      </div>
      <div class="badges">
        <span class="badge">Cities: Tokyo · Paris · Cairo · Reykjavik</span>
      </div>
    </header>

    <div class="card">
      <form class="query-form" id="chatForm">
        <input id="queryInput" type="text" placeholder="Ask about visas, local customs, weather, safety, or what to pack..." required />
        <button class="primary" id="submitBtn" type="submit">Ask TripMate</button>
      </form>
      <div class="presets">
        <button class="chip" type="button" data-q="What are the local customs I should know before visiting Paris?">RAG: Paris customs</button>
        <button class="chip" type="button" data-q="What is the weather like in Reykjavik in January?">Weather: Reykjavik Jan</button>
        <button class="chip" type="button" data-q="What should I pack for Tokyo in November?">Multi-tool: Pack Tokyo Nov</button>
        <button class="chip" type="button" data-q="Can you book my flight to Tokyo for November 10?">Out-of-scope: Book flight</button>
      </div>
    </div>

    <div class="grid">
      <div class="card">
        <div class="section-title">
          <span>Response</span>
          <span id="statusPill"></span>
        </div>
        <div id="answerBox" class="answer-box">Submit a travel question above to see TripMate's synthesized answer and reasoning trace.</div>
      </div>

      <div class="card">
        <div class="section-title">
          <span>Reasoning & Tool Trace</span>
          <span id="durationMeta" style="font-size:0.78rem;"></span>
        </div>
        <div id="traceList" class="trace-list">
          <div class="trace-meta">No trace yet.</div>
        </div>
      </div>
    </div>
  </div>

  <script>
    const form = document.getElementById("chatForm");
    const input = document.getElementById("queryInput");
    const submitBtn = document.getElementById("submitBtn");
    const answerBox = document.getElementById("answerBox");
    const traceList = document.getElementById("traceList");
    const statusPill = document.getElementById("statusPill");
    const durationMeta = document.getElementById("durationMeta");

    document.querySelectorAll(".chip").forEach(btn => {
      btn.addEventListener("click", () => {
        input.value = btn.dataset.q;
        form.requestSubmit();
      });
    });

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const query = input.value.trim();
      if (!query) return;

      submitBtn.disabled = true;
      submitBtn.textContent = "Thinking...";
      answerBox.textContent = "Reasoning and invoking tools...";
      traceList.innerHTML = "";
      statusPill.className = "";
      statusPill.textContent = "";
      durationMeta.textContent = "";

      try {
        const res = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query })
        });
        const data = await res.json();

        answerBox.textContent = data.answer || data.detail || "No response.";
        if (data.status) {
          statusPill.className = "status-pill status-" + data.status;
          statusPill.textContent = data.status;
        }
        if (typeof data.total_duration_ms === "number") {
          durationMeta.textContent = data.total_duration_ms.toFixed(0) + " ms";
        }

        const trace = data.trace || [];
        if (trace.length === 0) {
          traceList.innerHTML = '<div class="trace-meta">No trace recorded.</div>';
        } else {
          trace.forEach(step => {
            const div = document.createElement("div");
            div.className = "trace-item " + (step.event_type || "");

            const head = document.createElement("div");
            head.className = "trace-head";
            head.textContent = `[Step ${step.step}] ${step.event_type} — ${step.summary}`;
            div.appendChild(head);

            if (step.details && Object.keys(step.details).length > 0) {
              const meta = document.createElement("div");
              meta.className = "trace-meta";
              meta.textContent = JSON.stringify(step.details, null, 2);
              div.appendChild(meta);
            }
            traceList.appendChild(div);
          });
        }
      } catch (err) {
        answerBox.textContent = "Request failed: " + err.message;
      } finally {
        submitBtn.disabled = false;
        submitBtn.textContent = "Ask TripMate";
      }
    });
  </script>
</body>
</html>
"""


class ChatRequest(BaseModel):
    """JSON request body for /api/chat."""

    query: str = Field(..., description="Natural-language travel query")


@lru_cache(maxsize=1)
def _get_default_agent() -> TripMateAgent:
    return create_agent(settings=Settings.from_env())


def create_app(agent: TripMateAgent | None = None) -> FastAPI:
    """Create the FastAPI application with optional injected TripMateAgent."""
    app = FastAPI(title="TripMate API", version="0.1.0")

    def resolve_agent() -> TripMateAgent:
        return agent if agent is not None else _get_default_agent()

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return HTML_UI

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "service": "tripmate"}

    @app.post("/api/chat")
    def chat(payload: ChatRequest) -> dict[str, Any]:
        tripmate_agent = resolve_agent()
        response = tripmate_agent.run(payload.query)
        return response.model_dump()

    return app


app = create_app()


def main() -> None:
    """Launch TripMate web server on http://127.0.0.1:8000."""
    import uvicorn

    uvicorn.run("tripmate.web:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()
