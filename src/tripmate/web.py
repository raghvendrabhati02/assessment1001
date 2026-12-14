"""FastAPI web interface and JSON API for TripMate."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from tripmate.agent.orchestrator import TripMateAgent, create_agent
from tripmate.config import Settings

HTML_UI = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>TripMate AI — Agentic Travel Assistant</title>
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
      --rag: #a78bfa;
      --weather: #38bdf8;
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
      max-width: 1140px;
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
      transition: border-color 0.2s ease;
    }
    .card.state-ok { border-color: rgba(34, 197, 94, 0.45); }
    .card.state-out_of_scope { border-color: rgba(245, 158, 11, 0.5); }
    .card.state-error { border-color: rgba(239, 68, 68, 0.55); }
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
      display: inline-flex;
      align-items: center;
      gap: 8px;
    }
    button.primary:disabled {
      opacity: 0.65;
      cursor: wait;
    }
    .spinner {
      width: 14px;
      height: 14px;
      border: 2px solid rgba(8, 47, 73, 0.3);
      border-top-color: #082f49;
      border-radius: 50%;
      animation: spin 0.75s linear infinite;
    }
    @keyframes spin {
      to { transform: rotate(360deg); }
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
      grid-template-columns: 1.1fr 1.05fr;
      gap: 18px;
      align-items: start;
    }
    @media (max-width: 920px) {
      .grid { grid-template-columns: 1fr; }
    }
    .section-title {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin: 0 0 12px;
      font-size: 0.9rem;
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
    .status-ok { background: rgba(34, 197, 94, 0.16); color: var(--accent-2); }
    .status-out_of_scope { background: rgba(245, 158, 11, 0.16); color: var(--warn); }
    .status-clarification_needed { background: rgba(56, 189, 248, 0.16); color: var(--accent); }
    .status-error { background: rgba(239, 68, 68, 0.16); color: var(--err); }
    .tools-bar {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 12px;
    }
    .tool-pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 4px 10px;
      border-radius: 8px;
      font-size: 0.78rem;
      font-weight: 600;
      background: var(--panel-2);
      border: 1px solid var(--border);
    }
    .tool-pill.rag { border-color: rgba(167, 139, 250, 0.5); color: var(--rag); }
    .tool-pill.weather { border-color: rgba(56, 189, 248, 0.5); color: var(--weather); }
    .tool-pill.none { color: var(--muted); }
    .tool-pill .dot {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: var(--accent-2);
    }
    .tool-pill.failed .dot { background: var(--err); }
    .answer-box {
      line-height: 1.65;
      font-size: 0.96rem;
      color: var(--text);
    }
    .answer-box h1, .answer-box h2, .answer-box h3, .answer-box h4 {
      margin: 14px 0 8px;
      color: #f8fafc;
      line-height: 1.3;
    }
    .answer-box h2 { font-size: 1.15rem; }
    .answer-box h3 { font-size: 1.04rem; color: var(--accent); }
    .answer-box p { margin: 8px 0; }
    .answer-box ul, .answer-box ol {
      margin: 6px 0 10px;
      padding-left: 20px;
    }
    .answer-box li { margin-bottom: 5px; }
    .answer-box code {
      background: var(--panel-2);
      border: 1px solid var(--border);
      padding: 1px 5px;
      border-radius: 5px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.85em;
    }
    .loading-banner {
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 12px;
      border-radius: 10px;
      background: rgba(56, 189, 248, 0.08);
      border: 1px solid rgba(56, 189, 248, 0.28);
      color: var(--accent);
      font-size: 0.9rem;
    }
    .loading-banner .spinner {
      border-color: rgba(56, 189, 248, 0.25);
      border-top-color: var(--accent);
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
    .trace-item.tool_error, .trace-item.error_fallback { border-left-color: var(--err); }
    .trace-item.tool_call.cat-rag { border-left-color: var(--rag); }
    .trace-item.tool_call.cat-weather { border-left-color: var(--weather); }
    .trace-item.final_answer { border-left-color: var(--accent-2); }
    .trace-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
      font-weight: 600;
      margin-bottom: 6px;
    }
    .trace-badges {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      flex-wrap: wrap;
    }
    .cat-tag, .exec-tag, .time-tag {
      font-size: 0.72rem;
      padding: 2px 7px;
      border-radius: 6px;
      font-weight: 600;
    }
    .cat-tag.rag { background: rgba(167, 139, 250, 0.16); color: var(--rag); }
    .cat-tag.weather { background: rgba(56, 189, 248, 0.16); color: var(--weather); }
    .exec-tag.ok { background: rgba(34, 197, 94, 0.16); color: var(--accent-2); }
    .exec-tag.err { background: rgba(239, 68, 68, 0.16); color: var(--err); }
    .time-tag { background: rgba(148, 163, 184, 0.12); color: var(--muted); }
    .trace-why {
      color: #cbd5e1;
      font-size: 0.82rem;
      margin-bottom: 8px;
      line-height: 1.45;
    }
    .metrics-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(125px, 1fr));
      gap: 6px;
      margin-bottom: 8px;
    }
    .metric-box {
      background: rgba(15, 23, 42, 0.75);
      border: 1px solid rgba(51, 65, 85, 0.65);
      border-radius: 6px;
      padding: 6px 8px;
    }
    .metric-label {
      font-size: 0.68rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--muted);
    }
    .metric-val {
      font-size: 0.8rem;
      font-weight: 600;
      color: var(--text);
      margin-top: 2px;
      word-break: break-word;
    }
    .sources-box {
      display: flex;
      flex-direction: column;
      gap: 6px;
      margin-bottom: 8px;
    }
    .source-card {
      background: rgba(15, 23, 42, 0.85);
      border: 1px solid rgba(167, 139, 250, 0.28);
      border-radius: 6px;
      padding: 7px 9px;
    }
    .source-head {
      display: flex;
      justify-content: space-between;
      gap: 8px;
      font-size: 0.76rem;
      font-weight: 600;
      color: var(--rag);
      margin-bottom: 4px;
    }
    .source-excerpt {
      font-size: 0.78rem;
      color: #cbd5e1;
      line-height: 1.45;
    }
    details.trace-details {
      margin-top: 6px;
    }
    details.trace-details summary {
      cursor: pointer;
      color: var(--accent);
      font-size: 0.78rem;
      font-weight: 600;
      user-select: none;
      padding: 3px 0;
    }
    pre.trace-meta {
      margin: 6px 0 0;
      color: var(--muted);
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.75rem;
      white-space: pre-wrap;
      word-break: break-word;
      background: rgba(15, 23, 42, 0.85);
      border-radius: 6px;
      padding: 8px 10px;
      border: 1px solid rgba(51, 65, 85, 0.6);
      max-height: 280px;
      overflow-y: auto;
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div class="brand">
        <h1>TripMate AI</h1>
        <p>Agentic travel assistant — LangGraph · FAISS destination RAG · Open-Meteo forecasts & historical climate</p>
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
        <button class="chip" type="button" data-q="What are the visa and entry requirements for Tokyo?">Visa (RAG): Tokyo visa</button>
        <button class="chip" type="button" data-q="What is the weather like in Reykjavik in January?">Weather: Reykjavik Jan</button>
        <button class="chip" type="button" data-q="What should I pack for Tokyo in November?">Multi-tool: Pack Tokyo Nov</button>
        <button class="chip" type="button" data-q="Can you book my flight to Tokyo for November 10?">Out-of-scope: Book flight</button>
      </div>
    </div>

    <div class="grid">
      <div class="card" id="responseCard">
        <div class="section-title">
          <span>Response</span>
          <span id="statusPill"></span>
        </div>
        <div id="toolsBar" class="tools-bar"></div>
        <div id="answerBox" class="answer-box">Submit a travel question above to see TripMate's synthesized answer and reasoning trace.</div>
      </div>

      <div class="card">
        <div class="section-title">
          <span>Reasoning & Tool Trace</span>
          <span id="durationMeta" style="font-size:0.78rem;"></span>
        </div>
        <div id="traceList" class="trace-list">
          <pre class="trace-meta">No trace yet.</pre>
        </div>
      </div>
    </div>
  </div>

  <script>
    const form = document.getElementById("chatForm");
    const input = document.getElementById("queryInput");
    const submitBtn = document.getElementById("submitBtn");
    const responseCard = document.getElementById("responseCard");
    const toolsBar = document.getElementById("toolsBar");
    const answerBox = document.getElementById("answerBox");
    const traceList = document.getElementById("traceList");
    const statusPill = document.getElementById("statusPill");
    const durationMeta = document.getElementById("durationMeta");

    function decodeHtmlEntities(text) {
      const map = {
        "&amp;": "&",
        "&lt;": "<",
        "&gt;": ">",
        "&quot;": '"',
        "&#39;": "'",
        "&#x27;": "'",
        "&apos;": "'",
        "&nbsp;": " ",
        "&mdash;": "—",
        "&ndash;": "–",
        "&rsquo;": "’",
        "&lsquo;": "‘",
        "&rdquo;": "”",
        "&ldquo;": "“"
      };
      return String(text || "").replace(
        /&(?:amp|lt|gt|quot|apos|nbsp|mdash|ndash|rsquo|lsquo|rdquo|ldquo|#39|#x27);/g,
        (entity) => map[entity] || entity
      );
    }

    function appendInlineFormatted(parent, rawText) {
      const text = decodeHtmlEntities(rawText);
      const tokenRe = /(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)/g;
      let lastIndex = 0;
      let match;
      while ((match = tokenRe.exec(text)) !== null) {
        if (match.index > lastIndex) {
          parent.appendChild(document.createTextNode(text.slice(lastIndex, match.index)));
        }
        const tok = match[0];
        if (tok.startsWith("**") && tok.endsWith("**")) {
          const strong = document.createElement("strong");
          strong.textContent = tok.slice(2, -2);
          parent.appendChild(strong);
        } else if (tok.startsWith("*") && tok.endsWith("*")) {
          const em = document.createElement("em");
          em.textContent = tok.slice(1, -1);
          parent.appendChild(em);
        } else if (tok.startsWith("`") && tok.endsWith("`")) {
          const code = document.createElement("code");
          code.textContent = tok.slice(1, -1);
          parent.appendChild(code);
        }
        lastIndex = tokenRe.lastIndex;
      }
      if (lastIndex < text.length) {
        parent.appendChild(document.createTextNode(text.slice(lastIndex)));
      }
    }

    function renderMarkdown(container, markdown) {
      container.innerHTML = "";
      const normalized = decodeHtmlEntities(String(markdown || "")).replace(/\r\n/g, "\n");
      const lines = normalized.split("\n");
      let listEl = null;
      let listTag = null;

      function closeList() {
        if (listEl) {
          container.appendChild(listEl);
          listEl = null;
          listTag = null;
        }
      }

      for (const rawLine of lines) {
        const line = rawLine.trimEnd();
        const trimmed = line.trim();

        if (!trimmed) {
          closeList();
          continue;
        }

        const headingMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
        if (headingMatch) {
          closeList();
          const level = Math.min(headingMatch[1].length + 1, 4);
          const h = document.createElement("h" + level);
          appendInlineFormatted(h, headingMatch[2]);
          container.appendChild(h);
          continue;
        }

        const ulMatch = trimmed.match(/^[-*•]\s+(.+)$/);
        if (ulMatch) {
          if (listTag !== "ul") {
            closeList();
            listEl = document.createElement("ul");
            listTag = "ul";
          }
          const li = document.createElement("li");
          appendInlineFormatted(li, ulMatch[1]);
          listEl.appendChild(li);
          continue;
        }

        const olMatch = trimmed.match(/^\d+\.\s+(.+)$/);
        if (olMatch) {
          if (listTag !== "ol") {
            closeList();
            listEl = document.createElement("ol");
            listTag = "ol";
          }
          const li = document.createElement("li");
          appendInlineFormatted(li, olMatch[1]);
          listEl.appendChild(li);
          continue;
        }

        closeList();
        const p = document.createElement("p");
        appendInlineFormatted(p, trimmed);
        container.appendChild(p);
      }
      closeList();
    }

    function renderToolPills(toolsCalled) {
      toolsBar.innerHTML = "";
      if (!toolsCalled || toolsCalled.length === 0) {
        const pill = document.createElement("span");
        pill.className = "tool-pill none";
        pill.textContent = "Tools: None (direct response)";
        toolsBar.appendChild(pill);
        return;
      }
      for (const t of toolsCalled) {
        const isRag = t.tool_name === "search_destination_guide";
        const pill = document.createElement("span");
        pill.className = "tool-pill " + (isRag ? "rag" : "weather") + (t.success ? "" : " failed");
        const dot = document.createElement("span");
        dot.className = "dot";
        pill.appendChild(dot);

        const label = isRag ? "RAG" : "Weather";
        const stateText = t.success ? "OK" : "Error";
        const ms = typeof t.duration_ms === "number" ? `${t.duration_ms.toFixed(1)} ms` : "";
        pill.appendChild(document.createTextNode(`${t.tool_name} (${label}) · ${stateText} · ${ms}`));
        toolsBar.appendChild(pill);
      }
    }

    function addMetric(grid, label, value) {
      const box = document.createElement("div");
      box.className = "metric-box";
      const lbl = document.createElement("div");
      lbl.className = "metric-label";
      lbl.textContent = label;
      const val = document.createElement("div");
      val.className = "metric-val";
      val.textContent = decodeHtmlEntities(String(value));
      box.appendChild(lbl);
      box.appendChild(val);
      grid.appendChild(box);
    }

    function createCollapsibleJson(title, dataObj, openByDefault = false) {
      const details = document.createElement("details");
      details.className = "trace-details";
      if (openByDefault) details.open = true;
      const summary = document.createElement("summary");
      summary.textContent = title;
      const pre = document.createElement("pre");
      pre.className = "trace-meta";
      pre.textContent = decodeHtmlEntities(JSON.stringify(dataObj, null, 2));
      details.appendChild(summary);
      details.appendChild(pre);
      return details;
    }

    function setLoadingState(loading) {
      submitBtn.disabled = loading;
      submitBtn.innerHTML = "";
      if (loading) {
        const sp = document.createElement("span");
        sp.className = "spinner";
        submitBtn.appendChild(sp);
        submitBtn.appendChild(document.createTextNode("Reasoning..."));
      } else {
        submitBtn.textContent = "Ask TripMate";
      }
    }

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

      setLoadingState(true);
      responseCard.className = "card";
      toolsBar.innerHTML = "";
      statusPill.className = "";
      statusPill.textContent = "";
      durationMeta.textContent = "";

      answerBox.innerHTML = '<div class="loading-banner"><span class="spinner"></span><span>Running LangGraph agent, RAG retrieval, and weather checks...</span></div>';
      traceList.innerHTML = '<div class="loading-banner"><span class="spinner"></span><span>Recording reasoning & tool trace...</span></div>';

      try {
        const res = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query })
        });
        const data = await res.json();

        const st = data.status || "ok";
        responseCard.className = "card state-" + st;
        statusPill.className = "status-pill status-" + st;
        statusPill.textContent = st;

        if (typeof data.total_duration_ms === "number") {
          durationMeta.textContent = data.total_duration_ms.toFixed(0) + " ms";
        }

        renderToolPills(data.tools_called || []);
        renderMarkdown(answerBox, data.answer || data.detail || "No response.");

        traceList.innerHTML = "";
        const trace = data.trace || [];
        if (trace.length === 0) {
          traceList.innerHTML = '<pre class="trace-meta">No trace recorded.</pre>';
        } else {
          trace.forEach(step => {
            const details = step.details || {};
            const cat = details.tool_category || "";
            const div = document.createElement("div");
            div.className = "trace-item " + (step.event_type || "") + (cat ? " cat-" + cat : "");

            const head = document.createElement("div");
            head.className = "trace-head";

            const titleSpan = document.createElement("span");
            titleSpan.textContent = decodeHtmlEntities(`[Step ${step.step}] ${step.event_type} — ${step.summary}`);
            head.appendChild(titleSpan);

            const badges = document.createElement("span");
            badges.className = "trace-badges";
            if (cat) {
              const tag = document.createElement("span");
              tag.className = "cat-tag " + cat;
              tag.textContent = cat === "rag" ? "RAG Guide" : "Open-Meteo Weather";
              badges.appendChild(tag);
            }
            if (typeof details.success === "boolean") {
              const execTag = document.createElement("span");
              execTag.className = "exec-tag " + (details.success ? "ok" : "err");
              execTag.textContent = details.success ? "SUCCESS" : "FAILED";
              badges.appendChild(execTag);
            }
            if (typeof details.duration_ms === "number") {
              const timeTag = document.createElement("span");
              timeTag.className = "time-tag";
              timeTag.textContent = `${details.duration_ms.toFixed(1)} ms`;
              badges.appendChild(timeTag);
            }
            if (badges.childNodes.length > 0) {
              head.appendChild(badges);
            }
            div.appendChild(head);

            if (details.why) {
              const whyDiv = document.createElement("div");
              whyDiv.className = "trace-why";
              const strong = document.createElement("strong");
              strong.textContent = "Why selected: ";
              whyDiv.appendChild(strong);
              whyDiv.appendChild(document.createTextNode(decodeHtmlEntities(details.why)));
              div.appendChild(whyDiv);
            }

            const resultSummary = details.result_summary || {};
            if (cat === "rag" && details.result_summary) {
              const grid = document.createElement("div");
              grid.className = "metrics-grid";
              const dests = (resultSummary.retrieved_destinations || []).join(", ") || "None";
              const topics = (resultSummary.retrieved_topics || []).join(", ") || "None";
              addMetric(grid, "Destination", dests);
              addMetric(grid, "Topic", topics);
              addMetric(grid, "Chunks", resultSummary.count ?? 0);
              addMetric(grid, "Top Similarity", resultSummary.top_score ?? 0);
              addMetric(grid, "Relevance", resultSummary.relevance_status || "unknown");
              div.appendChild(grid);

              const sources = resultSummary.retrieved_sources || [];
              if (sources.length > 0) {
                const srcBox = document.createElement("div");
                srcBox.className = "sources-box";
                sources.forEach(src => {
                  const sc = document.createElement("div");
                  sc.className = "source-card";
                  const sh = document.createElement("div");
                  sh.className = "source-head";
                  const left = document.createElement("span");
                  left.textContent = decodeHtmlEntities(`${src.destination} · ${src.topic}`);
                  const right = document.createElement("span");
                  right.textContent = `score: ${src.similarity_score}`;
                  sh.appendChild(left);
                  sh.appendChild(right);
                  const ex = document.createElement("div");
                  ex.className = "source-excerpt";
                  ex.textContent = decodeHtmlEntities(src.excerpt);
                  sc.appendChild(sh);
                  sc.appendChild(ex);
                  srcBox.appendChild(sc);
                });
                div.appendChild(srcBox);
              }
            } else if (cat === "weather" && details.result_summary) {
              const grid = document.createElement("div");
              grid.className = "metrics-grid";
              addMetric(grid, "City", resultSummary.city || "N/A");
              addMetric(grid, "Data Type", resultSummary.data_type || "N/A");
              addMetric(grid, "Conditions", resultSummary.conditions || resultSummary.error || "N/A");
              if (Array.isArray(resultSummary.temp_range_c)) {
                addMetric(grid, "Temp (°C)", `${resultSummary.temp_range_c[0]} to ${resultSummary.temp_range_c[1]}`);
              }
              div.appendChild(grid);
            }

            if (details.arguments) {
              div.appendChild(createCollapsibleJson("Tool Arguments", details.arguments, false));
            }
            if (details.result_summary) {
              div.appendChild(createCollapsibleJson("Tool Output JSON", details.result_summary, false));
            }

            const residual = Object.fromEntries(
              Object.entries(details).filter(
                ([k, v]) =>
                  v !== null &&
                  v !== undefined &&
                  !["why", "tool_category", "success", "duration_ms", "arguments", "result_summary"].includes(k)
              )
            );
            if (Object.keys(residual).length > 0) {
              div.appendChild(createCollapsibleJson("Step Details (JSON)", residual, step.event_type === "llm_decision"));
            }

            traceList.appendChild(div);
          });
        }
      } catch (err) {
        responseCard.className = "card state-error";
        statusPill.className = "status-pill status-error";
        statusPill.textContent = "error";
        answerBox.textContent = "Request failed: " + err.message;
        traceList.innerHTML = "";
      } finally {
        setLoadingState(false);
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
