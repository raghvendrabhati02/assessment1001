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
  <title>TripMate AI</title>
  <style>
    :root {
      --bg: #ffffff;
      --surface: #fafafa;
      --surface-2: #f4f4f5;
      --border: #e4e4e7;
      --border-strong: #d4d4d8;
      --text: #18181b;
      --text-2: #3f3f46;
      --muted: #71717a;
      --accent: #18181b;
      --link: #0969da;
      --ok: #15803d;
      --ok-bg: #f0fdf4;
      --ok-border: #bbf7d0;
      --warn: #a16207;
      --warn-bg: #fefce8;
      --warn-border: #fde047;
      --err: #b91c1c;
      --err-bg: #fef2f2;
      --err-border: #fecaca;
    }
    * { box-sizing: border-box; }
    html, body {
      height: 100%;
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      background: var(--bg);
      color: var(--text);
      -webkit-font-smoothing: antialiased;
    }
    .app-shell {
      display: flex;
      flex-direction: column;
      height: 100vh;
    }
    .topbar {
      height: 54px;
      flex-shrink: 0;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      padding: 0 20px;
      background: var(--bg);
      border-bottom: 1px solid var(--border);
    }
    .brand {
      display: flex;
      align-items: baseline;
      gap: 10px;
      min-width: 0;
    }
    .brand-mark {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      font-weight: 650;
      font-size: 0.98rem;
      letter-spacing: -0.015em;
      color: var(--text);
      white-space: nowrap;
    }
    .brand-sub {
      color: var(--muted);
      font-size: 0.8rem;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .topbar-actions {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-shrink: 0;
    }
    .dest-label {
      font-size: 0.78rem;
      color: var(--muted);
      padding-right: 6px;
    }
    .ghost-btn {
      background: var(--bg);
      color: var(--text-2);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 5px 10px;
      font-size: 0.79rem;
      font-weight: 500;
      cursor: pointer;
    }
    .ghost-btn:hover {
      background: var(--surface-2);
      color: var(--text);
    }
    .workspace {
      flex: 1;
      min-height: 0;
      display: grid;
      grid-template-columns: 1fr 440px;
    }
    .workspace.inspector-hidden {
      grid-template-columns: 1fr;
    }
    .workspace.inspector-hidden .inspector-pane {
      display: none;
    }
    @media (max-width: 960px) {
      .brand-sub, .dest-label { display: none; }
      .workspace {
        grid-template-columns: 1fr;
        grid-template-rows: 1fr 42vh;
      }
      .inspector-pane {
        border-left: none !important;
        border-top: 1px solid var(--border);
      }
    }

    /* Left Chat Pane */
    .chat-pane {
      display: flex;
      flex-direction: column;
      min-height: 0;
      background: var(--bg);
    }
    .messages-scroll {
      flex: 1;
      overflow-y: auto;
      padding: 24px 20px 12px;
    }
    .chat-inner {
      max-width: 720px;
      margin: 0 auto;
    }
    .empty-state {
      padding: 44px 8px 20px;
    }
    .empty-state h2 {
      margin: 0 0 6px;
      font-size: 1.35rem;
      font-weight: 650;
      letter-spacing: -0.02em;
    }
    .empty-state p {
      margin: 0 0 20px;
      color: var(--muted);
      font-size: 0.92rem;
      line-height: 1.5;
    }
    .sample-list {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
    }
    @media (max-width: 640px) {
      .sample-list { grid-template-columns: 1fr; }
    }
    .sample-btn {
      text-align: left;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 11px 13px;
      cursor: pointer;
      color: var(--text-2);
      font-size: 0.86rem;
      line-height: 1.4;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      transition: background 0.12s ease, border-color 0.12s ease;
    }
    .sample-btn:hover {
      background: var(--surface-2);
      border-color: var(--border-strong);
      color: var(--text);
    }
    .sample-arrow {
      color: var(--muted);
      font-size: 0.9rem;
      flex-shrink: 0;
    }

    .turn-group {
      margin-bottom: 24px;
    }
    .user-row {
      display: flex;
      justify-content: flex-end;
      margin-bottom: 12px;
    }
    .user-bubble {
      background: var(--surface-2);
      color: var(--text);
      padding: 10px 14px;
      border-radius: 14px;
      border-bottom-right-radius: 4px;
      max-width: 82%;
      font-size: 0.94rem;
      line-height: 1.5;
    }
    .assistant-row {
      padding: 2px 2px 10px;
      border-bottom: 1px solid #f4f4f5;
    }
    .assistant-row.selected-turn {
      border-bottom-color: var(--border-strong);
    }
    .assistant-meta-top {
      display: flex;
      align-items: center;
      gap: 8px;
      margin-bottom: 6px;
      font-size: 0.78rem;
      color: var(--muted);
    }
    .assistant-name {
      font-weight: 600;
      color: var(--text);
    }
    .status-pill {
      font-size: 0.72rem;
      padding: 1px 7px;
      border-radius: 999px;
      font-weight: 500;
      border: 1px solid var(--border);
    }
    .status-ok { background: var(--ok-bg); color: var(--ok); border-color: var(--ok-border); }
    .status-out_of_scope { background: var(--warn-bg); color: var(--warn); border-color: var(--warn-border); }
    .status-clarification_needed { background: #eff6ff; color: var(--link); border-color: #bfdbfe; }
    .status-error { background: var(--err-bg); color: var(--err); border-color: var(--err-border); }

    .answer-box {
      line-height: 1.65;
      font-size: 0.94rem;
      color: var(--text);
    }
    .answer-box h1, .answer-box h2, .answer-box h3, .answer-box h4 {
      margin: 14px 0 6px;
      color: var(--text);
      font-weight: 650;
      line-height: 1.35;
    }
    .answer-box h2 { font-size: 1.08rem; }
    .answer-box h3 { font-size: 0.98rem; }
    .answer-box p { margin: 6px 0 8px; }
    .answer-box ul, .answer-box ol {
      margin: 6px 0 10px;
      padding-left: 20px;
    }
    .answer-box li { margin-bottom: 4px; }
    .answer-box code {
      background: var(--surface-2);
      border: 1px solid var(--border);
      padding: 1px 5px;
      border-radius: 4px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.85em;
    }

    .assistant-footer {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      margin-top: 10px;
    }
    .tools-bar {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
    }
    .tool-pill {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      padding: 2px 8px;
      border-radius: 5px;
      font-size: 0.74rem;
      font-weight: 500;
      background: var(--surface);
      border: 1px solid var(--border);
      color: var(--text-2);
    }
    .tool-pill .dot {
      width: 6px;
      height: 6px;
      border-radius: 50%;
      background: #16a34a;
    }
    .tool-pill.failed .dot { background: #dc2626; }
    .inspect-link {
      background: none;
      border: none;
      padding: 2px 4px;
      font-size: 0.76rem;
      font-weight: 500;
      color: var(--link);
      cursor: pointer;
    }
    .inspect-link:hover { text-decoration: underline; }

    .loading-row {
      display: flex;
      align-items: center;
      gap: 9px;
      color: var(--muted);
      font-size: 0.88rem;
      padding: 8px 0;
    }
    .spinner {
      width: 14px;
      height: 14px;
      border: 2px solid var(--border-strong);
      border-top-color: var(--text);
      border-radius: 50%;
      animation: spin 0.7s linear infinite;
      flex-shrink: 0;
    }
    @keyframes spin { to { transform: rotate(360deg); } }

    .composer-wrap {
      flex-shrink: 0;
      padding: 10px 20px 18px;
      background: var(--bg);
    }
    .composer-box {
      max-width: 720px;
      margin: 0 auto;
      display: flex;
      align-items: center;
      gap: 8px;
      padding: 6px 6px 6px 14px;
      border: 1px solid var(--border-strong);
      border-radius: 12px;
      background: var(--bg);
      box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
    }
    .composer-box:focus-within {
      border-color: var(--text);
    }
    .composer-box input[type="text"] {
      flex: 1;
      border: none;
      outline: none;
      background: transparent;
      font-size: 0.94rem;
      color: var(--text);
      padding: 6px 0;
    }
    .composer-box input[type="text"]::placeholder {
      color: #a1a1aa;
    }
    button.send-btn {
      background: var(--accent);
      color: #ffffff;
      border: none;
      border-radius: 8px;
      padding: 8px 14px;
      font-size: 0.85rem;
      font-weight: 600;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }
    button.send-btn:hover:not(:disabled) { background: #27272a; }
    button.send-btn:disabled { opacity: 0.55; cursor: wait; }
    .send-btn .spinner {
      border-color: rgba(255, 255, 255, 0.35);
      border-top-color: #ffffff;
    }

    /* Right Inspector Pane */
    .inspector-pane {
      display: flex;
      flex-direction: column;
      min-height: 0;
      background: var(--surface);
      border-left: 1px solid var(--border);
    }
    .inspector-header {
      padding: 12px 16px;
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      background: var(--bg);
    }
    .inspector-title {
      font-size: 0.82rem;
      font-weight: 600;
      color: var(--text);
    }
    .inspector-meta {
      font-size: 0.76rem;
      color: var(--muted);
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }
    .inspector-scroll {
      flex: 1;
      overflow-y: auto;
      padding: 14px 16px 24px;
    }
    .trace-empty {
      color: var(--muted);
      font-size: 0.83rem;
      line-height: 1.5;
      padding: 8px 2px;
    }
    .timeline {
      position: relative;
      padding-left: 16px;
      border-left: 1px solid var(--border-strong);
      margin-left: 5px;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    .trace-item {
      position: relative;
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 11px;
      font-size: 0.81rem;
    }
    .trace-item::before {
      content: "";
      position: absolute;
      left: -21px;
      top: 13px;
      width: 9px;
      height: 9px;
      border-radius: 50%;
      background: #a1a1aa;
      border: 2px solid var(--surface);
    }
    .trace-item.tool_call::before, .trace-item.final_answer::before { background: #16a34a; }
    .trace-item.tool_error::before, .trace-item.error_fallback::before { background: #dc2626; }
    .trace-item.llm_decision::before { background: var(--text); }

    .trace-head {
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 8px;
      font-weight: 600;
      color: var(--text);
      margin-bottom: 5px;
      line-height: 1.35;
    }
    .trace-badges {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      flex-shrink: 0;
    }
    .tag {
      font-size: 0.69rem;
      padding: 1px 6px;
      border-radius: 4px;
      font-weight: 600;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text-2);
    }
    .tag.ok { background: var(--ok-bg); border-color: var(--ok-border); color: var(--ok); }
    .tag.err { background: var(--err-bg); border-color: var(--err-border); color: var(--err); }
    .trace-why {
      color: var(--text-2);
      font-size: 0.79rem;
      line-height: 1.45;
      margin-bottom: 7px;
    }
    .kv-list {
      display: grid;
      grid-template-columns: auto 1fr;
      gap: 3px 10px;
      font-size: 0.76rem;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 7px 9px;
      margin-bottom: 7px;
    }
    .kv-k {
      color: var(--muted);
      font-weight: 500;
    }
    .kv-v {
      color: var(--text);
      font-weight: 500;
      word-break: break-word;
    }
    .sources-box {
      display: flex;
      flex-direction: column;
      gap: 6px;
      margin-bottom: 7px;
    }
    .source-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 7px 9px;
    }
    .source-head {
      display: flex;
      justify-content: space-between;
      gap: 8px;
      font-size: 0.74rem;
      font-weight: 600;
      color: var(--text);
      margin-bottom: 3px;
    }
    .source-score {
      color: var(--muted);
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-weight: 500;
    }
    .source-excerpt {
      font-size: 0.76rem;
      color: var(--text-2);
      line-height: 1.45;
    }
    details.trace-details { margin-top: 4px; }
    details.trace-details summary {
      cursor: pointer;
      color: var(--link);
      font-size: 0.75rem;
      font-weight: 500;
      user-select: none;
      padding: 2px 0;
    }
    pre.trace-meta {
      margin: 4px 0 0;
      color: var(--text-2);
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.72rem;
      white-space: pre-wrap;
      word-break: break-word;
      background: var(--surface);
      border-radius: 6px;
      padding: 7px 9px;
      border: 1px solid var(--border);
      max-height: 240px;
      overflow-y: auto;
    }
  </style>
</head>
<body>
  <div class="app-shell">
    <header class="topbar">
      <div class="brand">
        <span class="brand-mark">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <circle cx="12" cy="12" r="10"></circle>
            <polygon points="16.24 7.76 14.12 14.12 7.76 16.24 9.88 9.88 16.24 7.76"></polygon>
          </svg>
          TripMate AI
        </span>
        <span class="brand-sub">Agentic travel assistant — LangGraph · FAISS destination RAG · Open-Meteo forecasts & historical climate</span>
      </div>
      <div class="topbar-actions">
        <span class="dest-label">Tokyo · Reykjavik · Bangkok · Barcelona</span>
        <button class="ghost-btn" id="clearBtn" type="button">New chat</button>
        <button class="ghost-btn" id="toggleInspectorBtn" type="button">Hide trace</button>
      </div>
    </header>

    <main class="workspace" id="workspace">
      <section class="chat-pane">
        <div class="messages-scroll" id="messagesScroll">
          <div class="chat-inner" id="chatThread">
            <div class="empty-state" id="emptyState">
              <h2>Plan a trip</h2>
              <p>Ask about visa &amp; entry notes, best time to visit, local customs, packing tips, safety &amp; health, or weather for Tokyo, Reykjavik, Bangkok, and Barcelona.</p>
              <div class="sample-list">
                <button class="sample-btn" type="button" data-q="What are the visa and entry requirements for Tokyo?">
                  <span>What are the visa and entry requirements for Tokyo?</span>
                  <span class="sample-arrow">→</span>
                </button>
                <button class="sample-btn" type="button" data-q="What is the weather like in Reykjavik in January?">
                  <span>What is the weather like in Reykjavik in January?</span>
                  <span class="sample-arrow">→</span>
                </button>
                <button class="sample-btn" type="button" data-q="What should I pack for Tokyo in November?">
                  <span>What should I pack for Tokyo in November?</span>
                  <span class="sample-arrow">→</span>
                </button>
                <button class="sample-btn" type="button" data-q="Can you book my flight to Tokyo for November 10?">
                  <span>Can you book my flight to Tokyo for November 10?</span>
                  <span class="sample-arrow">→</span>
                </button>
              </div>
            </div>
          </div>
        </div>

        <div class="composer-wrap">
          <form class="composer-box" id="chatForm">
            <input id="queryInput" type="text" placeholder="Ask about visas, customs, weather, safety, or packing..." autocomplete="off" required />
            <button class="send-btn" id="submitBtn" type="submit">Ask</button>
          </form>
          <div style="max-width:720px;margin:6px auto 0;font-size:0.72rem;color:#71717a;text-align:center;">Simplified reference guides for Tokyo, Reykjavik, Bangkok &amp; Barcelona — verify official travel and visa rules before departure.</div>
        </div>
      </section>

      <aside class="inspector-pane" id="inspectorPane">
        <div class="inspector-header">
          <span class="inspector-title">Execution trace</span>
          <span class="inspector-meta" id="durationMeta">Idle</span>
        </div>
        <div class="inspector-scroll" id="traceList">
          <div class="trace-empty">Send a question to inspect the agent's tool decisions, retrieved destination sources, weather lookups, and timings.</div>
        </div>
      </aside>
    </main>
  </div>

  <script>
    const form = document.getElementById("chatForm");
    const input = document.getElementById("queryInput");
    const submitBtn = document.getElementById("submitBtn");
    const chatThread = document.getElementById("chatThread");
    const messagesScroll = document.getElementById("messagesScroll");
    const emptyState = document.getElementById("emptyState");
    const traceList = document.getElementById("traceList");
    const durationMeta = document.getElementById("durationMeta");
    const workspace = document.getElementById("workspace");
    const toggleInspectorBtn = document.getElementById("toggleInspectorBtn");
    const clearBtn = document.getElementById("clearBtn");

    let activeRowEl = null;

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

    function renderToolPills(container, toolsCalled) {
      container.innerHTML = "";
      if (!toolsCalled || toolsCalled.length === 0) {
        const pill = document.createElement("span");
        pill.className = "tool-pill";
        pill.textContent = "Direct reply (no tools)";
        container.appendChild(pill);
        return;
      }
      for (const t of toolsCalled) {
        const pill = document.createElement("span");
        pill.className = "tool-pill" + (t.success ? "" : " failed");
        const dot = document.createElement("span");
        dot.className = "dot";
        pill.appendChild(dot);
        const ms = typeof t.duration_ms === "number" ? ` · ${t.duration_ms.toFixed(0)} ms` : "";
        pill.appendChild(document.createTextNode(`${t.tool_name}${ms}`));
        container.appendChild(pill);
      }
    }

    function addKvRow(grid, label, value) {
      const k = document.createElement("div");
      k.className = "kv-k";
      k.textContent = label;
      const v = document.createElement("div");
      v.className = "kv-v";
      v.textContent = decodeHtmlEntities(String(value));
      grid.appendChild(k);
      grid.appendChild(v);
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

    function renderTracePanel(data) {
      const st = data.status || "ok";
      const ms = typeof data.total_duration_ms === "number" ? `${data.total_duration_ms.toFixed(0)} ms` : "";
      durationMeta.textContent = `${st}${ms ? " · " + ms : ""}`;

      traceList.innerHTML = "";
      const trace = data.trace || [];
      if (trace.length === 0) {
        traceList.innerHTML = '<div class="trace-empty">No trace recorded.</div>';
        return;
      }

      const timeline = document.createElement("div");
      timeline.className = "timeline";

      trace.forEach(step => {
        const details = step.details || {};
        const cat = details.tool_category || "";
        const div = document.createElement("div");
        div.className = "trace-item " + (step.event_type || "");

        const head = document.createElement("div");
        head.className = "trace-head";

        const titleSpan = document.createElement("span");
        titleSpan.textContent = decodeHtmlEntities(`[${step.step}] ${step.summary}`);
        head.appendChild(titleSpan);

        const badges = document.createElement("span");
        badges.className = "trace-badges";
        if (cat) {
          const tag = document.createElement("span");
          tag.className = "tag";
          tag.textContent = cat === "rag" ? "RAG" : "Weather";
          badges.appendChild(tag);
        }
        if (typeof details.success === "boolean") {
          const execTag = document.createElement("span");
          execTag.className = "tag " + (details.success ? "ok" : "err");
          execTag.textContent = details.success ? "OK" : "Error";
          badges.appendChild(execTag);
        }
        if (typeof details.duration_ms === "number") {
          const timeTag = document.createElement("span");
          timeTag.className = "tag";
          timeTag.textContent = `${details.duration_ms.toFixed(1)} ms`;
          badges.appendChild(timeTag);
        }
        if (badges.childNodes.length > 0) head.appendChild(badges);
        div.appendChild(head);

        if (details.why) {
          const whyDiv = document.createElement("div");
          whyDiv.className = "trace-why";
          whyDiv.textContent = decodeHtmlEntities(details.why);
          div.appendChild(whyDiv);
        }

        const resultSummary = details.result_summary || {};
        if (cat === "rag" && details.result_summary) {
          const kv = document.createElement("div");
          kv.className = "kv-list";
          addKvRow(kv, "Destination", (resultSummary.retrieved_destinations || []).join(", ") || "None");
          addKvRow(kv, "Topic", (resultSummary.retrieved_topics || []).join(", ") || "None");
          addKvRow(kv, "Chunks", `${resultSummary.count ?? 0} (top score: ${resultSummary.top_score ?? 0})`);
          addKvRow(kv, "Relevance", resultSummary.relevance_status || "unknown");
          div.appendChild(kv);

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
              right.className = "source-score";
              right.textContent = `${src.similarity_score}`;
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
          const kv = document.createElement("div");
          kv.className = "kv-list";
          const dtMap = {
            forecast: "Live short-range forecast",
            historical_climatology: "Historical climatology (archive)",
            mock_seasonal: "Mock seasonal data",
            error: "Error"
          };
          addKvRow(kv, "City", resultSummary.city || "N/A");
          addKvRow(kv, "Data type", dtMap[resultSummary.data_type] || resultSummary.data_type || "N/A");
          addKvRow(kv, "Conditions", resultSummary.conditions || resultSummary.error || "N/A");
          if (Array.isArray(resultSummary.temp_range_c)) {
            addKvRow(kv, "Temp (°C)", `${resultSummary.temp_range_c[0]} to ${resultSummary.temp_range_c[1]}`);
          }
          if (typeof resultSummary.cached === "boolean") {
            addKvRow(kv, "Source cache", resultSummary.cached ? "Cached hit" : "Fresh Open-Meteo API");
          }
          div.appendChild(kv);
        }

        if (details.arguments) {
          div.appendChild(createCollapsibleJson("Arguments", details.arguments, false));
        }
        if (details.result_summary) {
          div.appendChild(createCollapsibleJson("Tool output JSON", details.result_summary, false));
        }

        const residual = Object.fromEntries(
          Object.entries(details).filter(
            ([k, v]) =>
              v !== null &&
              v !== undefined &&
              !["why", "tool_category", "success", "duration_ms", "arguments", "result_summary", "started_at", "ended_at"].includes(k)
          )
        );
        if (Object.keys(residual).length > 0 && step.event_type === "llm_decision") {
          div.appendChild(createCollapsibleJson("Decision payload", residual, false));
        }

        timeline.appendChild(div);
      });

      traceList.appendChild(timeline);
    }

    function setLoadingState(loading) {
      submitBtn.disabled = loading;
      submitBtn.innerHTML = "";
      if (loading) {
        const sp = document.createElement("span");
        sp.className = "spinner";
        submitBtn.appendChild(sp);
      } else {
        submitBtn.textContent = "Ask";
      }
    }

    function selectTurn(rowEl, data) {
      if (activeRowEl) activeRowEl.classList.remove("selected-turn");
      activeRowEl = rowEl;
      activeRowEl.classList.add("selected-turn");
      renderTracePanel(data);
    }

    toggleInspectorBtn.addEventListener("click", () => {
      const hidden = workspace.classList.toggle("inspector-hidden");
      toggleInspectorBtn.textContent = hidden ? "Show trace" : "Hide trace";
    });

    clearBtn.addEventListener("click", () => {
      chatThread.innerHTML = "";
      chatThread.appendChild(emptyState);
      emptyState.style.display = "block";
      activeRowEl = null;
      durationMeta.textContent = "Idle";
      traceList.innerHTML = '<div class="trace-empty">Send a question to inspect the agent\'s tool decisions, retrieved destination sources, weather lookups, and timings.</div>';
      input.focus();
    });

    document.querySelectorAll(".sample-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        input.value = btn.dataset.q;
        form.requestSubmit();
      });
    });

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const query = input.value.trim();
      if (!query) return;

      emptyState.style.display = "none";
      input.value = "";
      setLoadingState(true);

      const turn = document.createElement("div");
      turn.className = "turn-group";

      const userRow = document.createElement("div");
      userRow.className = "user-row";
      const userBubble = document.createElement("div");
      userBubble.className = "user-bubble";
      userBubble.textContent = query;
      userRow.appendChild(userBubble);
      turn.appendChild(userRow);

      const assistantRow = document.createElement("div");
      assistantRow.className = "assistant-row";
      assistantRow.innerHTML = '<div class="loading-row"><span class="spinner"></span><span>Thinking and checking sources...</span></div>';
      turn.appendChild(assistantRow);

      chatThread.appendChild(turn);
      messagesScroll.scrollTop = messagesScroll.scrollHeight;

      durationMeta.textContent = "Running...";
      traceList.innerHTML = '<div class="loading-row"><span class="spinner"></span><span>Executing LangGraph workflow...</span></div>';

      try {
        const res = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query })
        });
        const data = await res.json();
        const st = data.status || "ok";

        assistantRow.innerHTML = "";

        const metaTop = document.createElement("div");
        metaTop.className = "assistant-meta-top";
        const nameSpan = document.createElement("span");
        nameSpan.className = "assistant-name";
        nameSpan.textContent = "TripMate";
        metaTop.appendChild(nameSpan);
        const stPill = document.createElement("span");
        stPill.className = "status-pill status-" + st;
        stPill.textContent = st;
        metaTop.appendChild(stPill);
        assistantRow.appendChild(metaTop);

        const ansBox = document.createElement("div");
        ansBox.className = "answer-box";
        if (st === "error") {
          ansBox.style.background = "var(--err-bg)";
          ansBox.style.border = "1px solid var(--err-border)";
          ansBox.style.borderRadius = "8px";
          ansBox.style.padding = "10px 12px";
          ansBox.style.color = "var(--err)";
        }
        renderMarkdown(ansBox, data.answer || data.detail || "No response.");
        assistantRow.appendChild(ansBox);

        const footer = document.createElement("div");
        footer.className = "assistant-footer";
        const toolsBar = document.createElement("div");
        toolsBar.className = "tools-bar";
        renderToolPills(toolsBar, data.tools_called || []);
        footer.appendChild(toolsBar);

        const inspectBtn = document.createElement("button");
        inspectBtn.type = "button";
        inspectBtn.className = "inspect-link";
        inspectBtn.textContent = "View trace →";
        inspectBtn.addEventListener("click", () => {
          if (workspace.classList.contains("inspector-hidden")) {
            workspace.classList.remove("inspector-hidden");
            toggleInspectorBtn.textContent = "Hide trace";
          }
          selectTurn(assistantRow, data);
        });
        footer.appendChild(inspectBtn);
        assistantRow.appendChild(footer);

        selectTurn(assistantRow, data);
      } catch (err) {
        assistantRow.innerHTML = "";
        const errBox = document.createElement("div");
        errBox.className = "answer-box";
        errBox.textContent = "Request failed: " + err.message;
        assistantRow.appendChild(errBox);
        durationMeta.textContent = "error";
        traceList.innerHTML = '<div class="trace-empty">Request failed before receiving a trace.</div>';
      } finally {
        setLoadingState(false);
        messagesScroll.scrollTop = messagesScroll.scrollHeight;
        input.focus();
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
