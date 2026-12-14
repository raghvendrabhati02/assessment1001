"""TripMate agent orchestrator (Module 1, Module 4, Module 5)."""

from __future__ import annotations

import logging
import time
from typing import Any, Literal

from tripmate.agent.llm_client import GeminiLLMClient, LLMClient, LLMMessage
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


class TripMateAgent:
    """ReAct-style tool-calling orchestrator with full reasoning trace and error isolation."""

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
        self._logger = logger or logging.getLogger("tripmate")

    def run(self, query: str) -> AgentResponse:
        """Process a user travel query through dynamic tool reasoning and synthesis."""
        overall_start = time.perf_counter()
        trace: list[ReasoningStep] = []
        tools_called: list[ToolCallRecord] = []

        # Input validation
        if not isinstance(query, str) or not query.strip():
            msg = "Query must be a non-empty string. Ask a travel question about a destination."
            trace.append(
                ReasoningStep(
                    step=0,
                    event_type="error_fallback",
                    summary="Rejected empty or non-string input.",
                    details={"error": msg},
                )
            )
            log_event(self._logger, logging.WARNING, "invalid_input", error=msg)
            return AgentResponse(
                query=str(query) if query is not None else "",
                answer=msg,
                status="error",
                trace=trace,
                total_duration_ms=round((time.perf_counter() - overall_start) * 1000, 2),
            )

        cleaned_query = query.strip()
        if len(cleaned_query) > MAX_QUERY_LENGTH:
            msg = (
                f"Query exceeds maximum supported length ({MAX_QUERY_LENGTH} characters). "
                "Please shorten your question."
            )
            trace.append(
                ReasoningStep(
                    step=0,
                    event_type="error_fallback",
                    summary="Rejected oversized query.",
                    details={"length": len(cleaned_query)},
                )
            )
            log_event(self._logger, logging.WARNING, "oversized_input", length=len(cleaned_query))
            return AgentResponse(
                query=cleaned_query[:120] + "...",
                answer=msg,
                status="error",
                trace=trace,
                total_duration_ms=round((time.perf_counter() - overall_start) * 1000, 2),
            )

        trace.append(
            ReasoningStep(
                step=0,
                event_type="query_received",
                summary="Received user query.",
                details={"query": cleaned_query},
            )
        )
        log_event(self._logger, logging.INFO, "query_received", query=cleaned_query)

        messages: list[LLMMessage] = [LLMMessage(role="user", text=cleaned_query)]
        declarations = self._registry.gemini_function_declarations()

        for step in range(1, self._max_steps + 1):
            try:
                llm_response = self._llm.generate(
                    messages=messages,
                    system_prompt=self._system_prompt,
                    tool_declarations=declarations,
                )
            except Exception as exc:  # noqa: BLE001
                err_msg = (
                    "I encountered an error while communicating with the language model "
                    f"({exc}). Please verify your API key and network connection."
                )
                trace.append(
                    ReasoningStep(
                        step=step,
                        event_type="error_fallback",
                        summary="LLM call failed.",
                        details={"error": str(exc)},
                    )
                )
                log_event(self._logger, logging.ERROR, "llm_error", step=step, error=str(exc))
                return AgentResponse(
                    query=cleaned_query,
                    answer=err_msg,
                    tools_called=tools_called,
                    trace=trace,
                    status="error",
                    total_duration_ms=round((time.perf_counter() - overall_start) * 1000, 2),
                )

            if not llm_response.tool_calls:
                answer = llm_response.text or (
                    "I could not generate a response for that request. Please rephrase your question."
                )
                decision_summary = (
                    "Answered directly without invoking tools."
                    if not tools_called
                    else f"Synthesized final answer after {len(tools_called)} tool call(s)."
                )
                trace.append(
                    ReasoningStep(
                        step=step,
                        event_type="llm_decision",
                        summary=decision_summary,
                        details={"tools_invoked_total": len(tools_called)},
                    )
                )
                trace.append(
                    ReasoningStep(
                        step=step,
                        event_type="final_answer",
                        summary="Produced final response.",
                        details={"answer_preview": answer[:180]},
                    )
                )

                status = self._infer_status(answer, tools_called)
                total_ms = round((time.perf_counter() - overall_start) * 1000, 2)
                log_event(
                    self._logger,
                    logging.INFO,
                    "agent_completed",
                    status=status,
                    steps=step,
                    tools_called=[t.tool_name for t in tools_called],
                    duration_ms=total_ms,
                )
                return AgentResponse(
                    query=cleaned_query,
                    answer=answer,
                    tools_called=tools_called,
                    trace=trace,
                    status=status,
                    total_duration_ms=total_ms,
                )

            # Record the LLM's tool selection decision before executing tools.
            planned_calls = [
                {"tool": tc.name, "arguments": tc.arguments, "reason": tc.reason}
                for tc in llm_response.tool_calls
            ]
            trace.append(
                ReasoningStep(
                    step=step,
                    event_type="llm_decision",
                    summary=f"Selected {len(llm_response.tool_calls)} tool(s) to invoke.",
                    details={
                        "planned_calls": planned_calls,
                        "model_note": llm_response.text or None,
                    },
                )
            )
            log_event(
                self._logger,
                logging.INFO,
                "llm_tool_selection",
                step=step,
                planned_calls=planned_calls,
                model_note=llm_response.text or None,
            )

            messages.append(
                LLMMessage(
                    role="assistant",
                    text=llm_response.text,
                    tool_calls=llm_response.tool_calls,
                    raw_content=llm_response.raw_content,
                )
            )

            for tc in llm_response.tool_calls:
                record = self._registry.execute(
                    tool_name=tc.name,
                    raw_args=tc.arguments,
                    step=step,
                    reason=tc.reason,
                )
                tools_called.append(record)

                event_type = "tool_call" if record.success else "tool_error"
                trace.append(
                    ReasoningStep(
                        step=step,
                        event_type=event_type,
                        summary=(
                            f"Executed {record.tool_name} in {record.duration_ms:.1f} ms"
                            + ("" if record.success else f" (error: {record.error})")
                        ),
                        details={
                            "tool": record.tool_name,
                            "arguments": record.arguments,
                            "success": record.success,
                            "result_preview": _summarize_result(record.result),
                        },
                    )
                )
                log_event(
                    self._logger,
                    logging.INFO if record.success else logging.WARNING,
                    "tool_executed",
                    step=step,
                    tool=record.tool_name,
                    arguments=record.arguments,
                    success=record.success,
                    duration_ms=record.duration_ms,
                    error=record.error,
                    result=record.result,
                )

                messages.append(
                    LLMMessage(
                        role="tool",
                        tool_name=record.tool_name,
                        tool_result=(
                            record.result
                            if isinstance(record.result, dict)
                            else {"result": record.result}
                        ),
                    )
                )

        # Max-step safeguard
        fallback_answer = (
            "I reached the maximum reasoning step limit before finishing your request. "
            "Please try narrowing your question to a specific destination and topic."
        )
        trace.append(
            ReasoningStep(
                step=self._max_steps,
                event_type="error_fallback",
                summary="Reached max_steps limit without final response.",
                details={"max_steps": self._max_steps},
            )
        )
        log_event(
            self._logger,
            logging.WARNING,
            "max_steps_reached",
            max_steps=self._max_steps,
        )
        return AgentResponse(
            query=cleaned_query,
            answer=fallback_answer,
            tools_called=tools_called,
            trace=trace,
            status="error",
            total_duration_ms=round((time.perf_counter() - overall_start) * 1000, 2),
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
            "only help with",
        )
        if any(marker in lowered for marker in out_of_scope_markers):
            return "out_of_scope"
        if "?" in answer and len(answer) < 350:
            return "clarification_needed"
        return "ok"


def _summarize_result(result: Any) -> Any:
    if isinstance(result, dict) and "chunks" in result:
        return {
            "count": result.get("count"),
            "chunks": [c[:100] + "..." if len(c) > 100 else c for c in result.get("chunks", [])],
        }
    return result


def create_agent(
    settings: Settings | None = None,
    llm_client: LLMClient | None = None,
) -> TripMateAgent:
    """Wire configuration, RAG knowledge base, weather tool, and TripMateAgent."""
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
