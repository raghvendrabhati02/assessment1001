"""LLM client abstraction and Google Gemini SDK implementation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol


@dataclass
class LLMToolCall:
    """Normalized tool invocation emitted by an LLM."""

    name: str
    arguments: dict[str, Any]
    reason: str | None = None


@dataclass
class LLMMessage:
    """Normalized conversation message exchanged with an LLMClient."""

    role: Literal["user", "assistant", "tool"]
    text: str = ""
    tool_calls: list[LLMToolCall] = field(default_factory=list)
    tool_name: str | None = None
    tool_result: dict[str, Any] | None = None
    raw_content: Any = None


@dataclass
class LLMResponse:
    """Normalized response from a single LLM generation step."""

    text: str = ""
    tool_calls: list[LLMToolCall] = field(default_factory=list)
    raw_content: Any = None


class LLMClient(Protocol):
    """Protocol for pluggable LLM providers supporting native tool calling."""

    def generate(
        self,
        messages: list[LLMMessage],
        system_prompt: str,
        tool_declarations: list[dict[str, Any]],
    ) -> LLMResponse:
        """Produce either tool calls or a final natural-language answer."""


class GeminiLLMClient:
    """LLMClient backed by the google-genai SDK."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-3.5-flash-lite",
        temperature: float = 0.2,
    ) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required to initialize GeminiLLMClient.")
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self._model_name = model_name
        self._temperature = temperature

    def generate(
        self,
        messages: list[LLMMessage],
        system_prompt: str,
        tool_declarations: list[dict[str, Any]],
    ) -> LLMResponse:
        from google.genai import types

        contents: list[types.Content] = []
        for msg in messages:
            if msg.raw_content is not None:
                contents.append(msg.raw_content)
                continue

            if msg.role == "user":
                contents.append(
                    types.Content(
                        role="user",
                        parts=[types.Part.from_text(text=msg.text)],
                    )
                )
            elif msg.role == "assistant":
                parts: list[types.Part] = []
                if msg.text:
                    parts.append(types.Part.from_text(text=msg.text))
                for tc in msg.tool_calls:
                    parts.append(
                        types.Part.from_function_call(
                            name=tc.name,
                            args=tc.arguments,
                        )
                    )
                contents.append(types.Content(role="model", parts=parts))
            elif msg.role == "tool":
                contents.append(
                    types.Content(
                        role="user",
                        parts=[
                            types.Part.from_function_response(
                                name=msg.tool_name or "unknown_tool",
                                response=msg.tool_result or {},
                            )
                        ],
                    )
                )

        tools = [types.Tool(function_declarations=tool_declarations)] if tool_declarations else None
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=self._temperature,
            tools=tools,
        )

        response = self._client.models.generate_content(
            model=self._model_name,
            contents=contents,
            config=config,
        )

        candidate_content = None
        if response.candidates:
            candidate_content = response.candidates[0].content

        text_parts: list[str] = []
        tool_calls: list[LLMToolCall] = []

        if candidate_content and candidate_content.parts:
            for part in candidate_content.parts:
                if getattr(part, "thought", False):
                    continue
                if part.text:
                    text_parts.append(part.text)
                if part.function_call:
                    fn_call = part.function_call
                    tool_calls.append(
                        LLMToolCall(
                            name=fn_call.name,
                            arguments=dict(fn_call.args or {}),
                        )
                    )

        combined_text = "\n".join(text_parts).strip()
        if not combined_text and not tool_calls and getattr(response, "text", None):
            combined_text = str(response.text).strip()

        return LLMResponse(
            text=combined_text,
            tool_calls=tool_calls,
            raw_content=candidate_content,
        )
