"""TripMate LangGraph agent orchestrator with parallel tool fan-out (Module 1, 4, 5)."""

from __future__ import annotations

import logging
import operator
import time
from datetime import datetime, timezone
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from tripmate.agent.llm_client import GeminiLLMClient, LLMClient, LLMMessage, LLMToolCall
from tripmate.agent.prompts import build_system_prompt
from tripmate.config import Settings
from tripmate.logging_config import configure_logging, log_event
from tripmate.models import AgentResponse, ReasoningStep, ToolCallRecord
from tripmate.rag.embeddings import create_embedder
from tripmate.rag.knowledge_base import DestinationKnowledgeBase
from tripmate.tools.destination_guide import DestinationGuideTool
from tripmate.tools.registry import ToolRegistry
from tripmate.tools.weather import WeatherTool

MAX_QUERY_LENGTH = 2000


class AgentGraphState(TypedDict):
    """Typed state passed across LangGraph orchestration nodes."""

    raw_query: Any
    query: str
    messages: Annotated[list[LLMMessage], operator.add]
    step: int
    max_steps: int
    pending_tool_calls: list[LLMToolCall]
    tools_called: Annotated[list[ToolCallRecord], operator.add]
    trace: Annotated[list[ReasoningStep], operator.add]
    answer: str
    status: Literal["ok", "out_of_scope", "clarification_needed", "error"]
    invalid_input: bool
    llm_failed: bool


class TripMateAgent:
    """LangGraph StateGraph orchestrator with parallel Send tool execution."""

    def __init__(
        self,
        llm_client: LLMClient,
        tool_registry: ToolRegistry,
        supported_destinations: list[str],
        max_steps: int = 6,
        logger: logging.Logger | None = None,
    ) -> None:
        self._llm = llm_client
        self._registry = tool_registry
        self._supported_destinations = supported_destinations
        self._max_steps = max_steps
        self._system_prompt = build_system_prompt(supported_destinations)
        self._declarations = self._registry.gemini_function_declarations()
        self._logger = logger or logging.getLogger("tripmate")
        self._graph = self._build_graph()

    @property
    def supported_destinations(self) -> list[str]:
        """Return the destination names loaded into this agent's RAG tool."""
        return list(self._supported_destinations)

    def _build_graph(self) -> Any:
        graph = StateGraph(AgentGraphState)
        graph.add_node("validate_input", self._node_validate_input)
        graph.add_node("agent_reason", self._node_agent_reason)
        graph.add_node("execute_tool", self._node_execute_tool)
        graph.add_node("finalize_response", self._node_finalize_response)
        graph.add_node("fallback_max_steps", self._node_fallback_max_steps)

        graph.add_edge(START, "validate_input")
        graph.add_conditional_edges(
            "validate_input",
            self._route_after_validation,
            {"invalid": END, "valid": "agent_reason"},
        )
        graph.add_conditional_edges(
            "agent_reason",
            self._route_after_reason,
            ["execute_tool", "finalize_response", "fallback_max_steps", END],
        )
        graph.add_edge("execute_tool", "agent_reason")
        graph.add_edge("finalize_response", END)
        graph.add_edge("fallback_max_steps", END)

        return graph.compile()

    def _node_validate_input(self, state: AgentGraphState) -> dict[str, Any]:
        raw_query = state["raw_query"]
        if not isinstance(raw_query, str) or not raw_query.strip():
            msg = "Query must be a non-empty string. Ask a travel question about a destination."
            step_item = ReasoningStep(
                step=0,
                event_type="error_fallback",
                summary="Rejected empty or non-string input.",
                details={"error": msg},
            )
            log_event(self._logger, logging.WARNING, "invalid_input", error=msg)
            return {
                "query": str(raw_query) if raw_query is not None else "",
                "answer": msg,
                "status": "error",
                "trace": [step_item],
                "invalid_input": True,
            }

        cleaned = raw_query.strip()
        if len(cleaned) > MAX_QUERY_LENGTH:
            msg = (
                f"Query exceeds maximum supported length ({MAX_QUERY_LENGTH} characters). "
                "Please shorten your question."
            )
            step_item = ReasoningStep(
                step=0,
                event_type="error_fallback",
                summary="Rejected oversized query.",
                details={"length": len(cleaned), "max_length": MAX_QUERY_LENGTH},
            )
            log_event(self._logger, logging.WARNING, "oversized_input", length=len(cleaned))
            return {
                "query": cleaned[:120] + "...",
                "answer": msg,
                "status": "error",
                "trace": [step_item],
                "invalid_input": True,
            }

        received_step = ReasoningStep(
            step=0,
            event_type="query_received",
            summary="Received user query.",
            details={"query": cleaned},
        )
        log_event(self._logger, logging.INFO, "query_received", query=cleaned)
        return {
            "query": cleaned,
            "messages": [LLMMessage(role="user", text=cleaned)],
            "trace": [received_step],
            "invalid_input": False,
        }

    def _node_agent_reason(self, state: AgentGraphState) -> dict[str, Any]:
        next_step = state["step"] + 1
        messages = list(state["messages"])

        try:
            llm_response = self._llm.generate(
                messages=messages,
                system_prompt=self._system_prompt,
                tool_declarations=self._declarations,
            )
        except Exception as exc:  # noqa: BLE001
            err_msg = (
                "I encountered an error while communicating with the language model "
                f"({exc}). Please verify your API key and network connection."
            )
            err_step = ReasoningStep(
                step=next_step,
                event_type="error_fallback",
                summary="LLM provider call failed.",
                details={"error": str(exc)},
            )
            log_event(self._logger, logging.ERROR, "llm_error", step=next_step, error=str(exc))
            return {
                "step": next_step,
                "trace": [err_step],
                "answer": err_msg,
                "status": "error",
                "llm_failed": True,
                "pending_tool_calls": [],
            }

        if not llm_response.tool_calls:
            answer = llm_response.text or (
                "I could not generate a response for that request. Please rephrase your question."
            )
            return {
                "step": next_step,
                "answer": answer,
                "pending_tool_calls": [],
                "llm_failed": False,
            }

        if next_step >= state["max_steps"]:
            return {
                "step": next_step,
                "pending_tool_calls": llm_response.tool_calls,
                "llm_failed": False,
            }

        planned_calls = []
        for tc in llm_response.tool_calls:
            why = str(tc.arguments.get("reason") or tc.reason or "").strip()
            if not why:
                why = f"Selected {tc.name} to gather evidence for the user's query."
            clean_args = {k: v for k, v in tc.arguments.items() if k != "reason"}
            planned_calls.append(
                {"tool": tc.name, "arguments": clean_args, "why": why}
            )

        execution_mode = (
            "parallel" if len(llm_response.tool_calls) > 1 else "single"
        )
        decision_details: dict[str, Any] = {
            "execution_mode": execution_mode,
            "planned_calls": planned_calls,
        }
        if llm_response.text:
            decision_details["decision_note"] = llm_response.text

        decision_step = ReasoningStep(
            step=next_step,
            event_type="llm_decision",
            summary=(
                f"Selected {len(llm_response.tool_calls)} tool(s) to invoke"
                + (" in parallel." if execution_mode == "parallel" else ".")
            ),
            details=decision_details,
        )
        log_event(
            self._logger,
            logging.INFO,
            "llm_tool_selection",
            step=next_step,
            **decision_details,
        )

        assistant_msg = LLMMessage(
            role="assistant",
            text=llm_response.text,
            tool_calls=llm_response.tool_calls,
            raw_content=llm_response.raw_content,
        )

        return {
            "step": next_step,
            "messages": [assistant_msg],
            "trace": [decision_step],
            "pending_tool_calls": llm_response.tool_calls,
            "llm_failed": False,
        }

    def _node_execute_tool(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Execute one tool call branch (invoked concurrently via LangGraph Send)."""
        tc: LLMToolCall = payload["tool_call"]
        step: int = payload["step"]

        clean_args = {k: v for k, v in (tc.arguments or {}).items() if k != "reason"}
        why = str((tc.arguments or {}).get("reason") or tc.reason or "").strip()
        if not why:
            why = f"Invoked {tc.name} to gather relevant travel data."
        started_at = datetime.now(timezone.utc).isoformat()

        log_event(
            self._logger,
            logging.INFO,
            "tool_started",
            step=step,
            tool=tc.name,
            arguments=clean_args,
            why=why,
            started_at=started_at,
        )

        record = self._registry.execute(
            tool_name=tc.name,
            raw_args=tc.arguments,
            step=step,
            reason=tc.reason,
        )

        event_type: Literal["tool_call", "tool_error"] = (
            "tool_call" if record.success else "tool_error"
        )
        details: dict[str, Any] = {
            "tool": record.tool_name,
            "tool_category": (
                "rag" if record.tool_name == "search_destination_guide" else "weather"
            ),
            "arguments": record.arguments,
            "why": record.reason,
            "success": record.success,
            "started_at": record.started_at,
            "ended_at": record.ended_at,
            "duration_ms": record.duration_ms,
            "result_summary": _summarize_result(record.result),
        }
        if record.error:
            details["error"] = record.error

        trace_step = ReasoningStep(
            step=step,
            event_type=event_type,
            summary=(
                f"Executed {record.tool_name} in {record.duration_ms:.1f} ms"
                + ("" if record.success else f" (error: {record.error})")
            ),
            details=details,
        )

        log_payload: dict[str, Any] = {
            "step": step,
            "tool": record.tool_name,
            "arguments": record.arguments,
            "why": record.reason,
            "success": record.success,
            "started_at": record.started_at,
            "ended_at": record.ended_at,
            "duration_ms": record.duration_ms,
            "result": record.result,
        }
        if record.error:
            log_payload["error"] = record.error
        log_event(
            self._logger,
            logging.INFO if record.success else logging.WARNING,
            "tool_executed",
            **log_payload,
        )

        tool_msg = LLMMessage(
            role="tool",
            tool_name=record.tool_name,
            tool_result=(
                record.result
                if isinstance(record.result, dict)
                else {"result": record.result}
            ),
        )

        return {
            "messages": [tool_msg],
            "tools_called": [record],
            "trace": [trace_step],
        }

    def _node_finalize_response(self, state: AgentGraphState) -> dict[str, Any]:
        step = state["step"]
        answer = state["answer"]
        tools_called = state["tools_called"]

        status = self._infer_status(answer, tools_called)
        if not tools_called:
            if status == "out_of_scope":
                decision_summary = "Declined out-of-scope request directly without calling tools."
            elif status == "clarification_needed":
                decision_summary = "Requested missing trip details before invoking tools."
            else:
                decision_summary = "Answered directly without invoking tools."
        else:
            tool_names = ", ".join(t.tool_name for t in tools_called)
            decision_summary = (
                f"Synthesized final answer from {len(tools_called)} tool call(s) ({tool_names})."
            )

        decision_step = ReasoningStep(
            step=step,
            event_type="llm_decision",
            summary=decision_summary,
            details={
                "tools_invoked_total": len(tools_called),
                "status": status,
            },
        )
        final_step = ReasoningStep(
            step=step,
            event_type="final_answer",
            summary="Produced final response.",
            details={"answer_preview": answer[:180]},
        )

        return {"status": status, "trace": [decision_step, final_step]}

    def _node_fallback_max_steps(self, state: AgentGraphState) -> dict[str, Any]:
        fallback_answer = (
            "I reached the maximum reasoning step limit before finishing your request. "
            "Please try narrowing your question to a specific destination and topic."
        )
        err_step = ReasoningStep(
            step=state["max_steps"],
            event_type="error_fallback",
            summary="Reached max_steps limit without final response.",
            details={"max_steps": state["max_steps"]},
        )
        log_event(
            self._logger,
            logging.WARNING,
            "max_steps_reached",
            max_steps=state["max_steps"],
        )
        return {
            "answer": fallback_answer,
            "status": "error",
            "trace": [err_step],
            "pending_tool_calls": [],
        }

    @staticmethod
    def _route_after_validation(state: AgentGraphState) -> str:
        return "invalid" if state["invalid_input"] else "valid"

    @staticmethod
    def _route_after_reason(state: AgentGraphState) -> str | list[Send]:
        if state["llm_failed"]:
            return END
        if not state["pending_tool_calls"]:
            return "finalize_response"
        if state["step"] >= state["max_steps"]:
            return "fallback_max_steps"
        return [
            Send("execute_tool", {"tool_call": tc, "step": state["step"]})
            for tc in state["pending_tool_calls"]
        ]

    def run(self, query: str) -> AgentResponse:
        """Process a user travel query through the LangGraph orchestration workflow."""
        overall_start = time.perf_counter()
        initial_state: AgentGraphState = {
            "raw_query": query,
            "query": "",
            "messages": [],
            "step": 0,
            "max_steps": self._max_steps,
            "pending_tool_calls": [],
            "tools_called": [],
            "trace": [],
            "answer": "",
            "status": "ok",
            "invalid_input": False,
            "llm_failed": False,
        }
        final_state: AgentGraphState = self._graph.invoke(initial_state)
        total_ms = round((time.perf_counter() - overall_start) * 1000, 2)

        if not final_state["invalid_input"] and not final_state["llm_failed"]:
            log_event(
                self._logger,
                logging.INFO,
                "agent_completed",
                status=final_state["status"],
                steps=final_state["step"],
                tools_called=[t.tool_name for t in final_state["tools_called"]],
                duration_ms=total_ms,
            )

        return AgentResponse(
            query=final_state["query"],
            answer=final_state["answer"],
            tools_called=final_state["tools_called"],
            trace=final_state["trace"],
            status=final_state["status"],
            total_duration_ms=total_ms,
        )

    @staticmethod
    def _infer_status(
        answer: str,
        tools_called: list[ToolCallRecord],
    ) -> Literal["ok", "out_of_scope", "clarification_needed", "error"]:
        if tools_called:
            return "ok"
        lowered = answer.lower()
        out_of_scope_markers = (
            "cannot book",
            "can't book",
            "unable to book",
            "outside my scope",
            "cannot reserve",
            "can't reserve",
            "cannot process",
            "cannot help you",
            "cannot explain",
            "only help with",
            "strictly limited to",
        )
        if any(marker in lowered for marker in out_of_scope_markers):
            return "out_of_scope"
        if "?" in answer and len(answer) < 400:
            return "clarification_needed"
        return "ok"


def _summarize_result(result: Any) -> Any:
    if isinstance(result, dict) and "chunks" in result:
        summary: dict[str, Any] = {
            "count": result.get("count", 0),
            "top_score": result.get("top_score", 0.0),
            "relevance_status": result.get("relevance_status", "unknown"),
            "retrieved_destinations": result.get("retrieved_destinations", []),
            "retrieved_topics": result.get("retrieved_topics", []),
            "retrieved_sources": result.get("retrieved_sources", []),
            "low_confidence": result.get("low_confidence", False),
        }
        if result.get("unknown_destinations"):
            summary["unknown_destinations"] = result["unknown_destinations"]
        if result.get("note"):
            summary["note"] = result["note"]
        return summary
    if isinstance(result, dict):
        return {k: v for k, v in result.items() if v is not None}
    return result


def create_agent(
    settings: Settings | None = None,
    llm_client: LLMClient | None = None,
) -> TripMateAgent:
    """Wire configuration, RAG knowledge base, weather tool, and LangGraph TripMateAgent."""
    cfg = settings or Settings.from_env()
    logger = configure_logging(level=cfg.log_level, trace_log_file=cfg.trace_log_file)

    embedder = create_embedder(
        backend=cfg.embedding_backend,
        api_key=cfg.gemini_api_key,
        model_name=cfg.embedding_model,
    )
    kb = DestinationKnowledgeBase(data_path=cfg.data_path, embedder=embedder)
    destination_tool = DestinationGuideTool(
        knowledge_base=kb,
        top_k=cfg.rag_top_k,
        min_score=cfg.rag_min_score,
    )
    weather_tool = WeatherTool(timeout_sec=cfg.weather_timeout_sec)
    registry = ToolRegistry(destination_tool=destination_tool, weather_tool=weather_tool)

    if llm_client is None:
        if not cfg.gemini_api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        llm_client = GeminiLLMClient(
            api_key=cfg.gemini_api_key,
            model_name=cfg.model_name,
        )

    return TripMateAgent(
        llm_client=llm_client,
        tool_registry=registry,
        supported_destinations=kb.supported_destinations(),
        max_steps=cfg.max_agent_steps,
        logger=logger,
    )
