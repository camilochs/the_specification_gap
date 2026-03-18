from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Type

import anthropic
from pydantic import BaseModel

from src.llm.logger import LLMCallRecord, compute_cost


class LLMClient:
    """Async wrapper around the Anthropic Claude API with structured output and retry logic."""

    MAX_RETRIES = 3
    RETRY_BASE_DELAY = 1.0  # seconds

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "claude-sonnet-4-20250514",
        default_temperature: float = 0.0,
    ):
        self.client = anthropic.AsyncAnthropic(api_key=api_key)
        self.model = model
        self.default_temperature = default_temperature
        self.call_history: list[LLMCallRecord] = []

    async def complete(
        self,
        messages: list[dict],
        system: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int = 4096,
        response_model: Type[BaseModel] | None = None,
        agent_name: str = "unknown",
    ) -> Any:
        """Call Claude API. If response_model is provided, use tool_use for structured output.

        Includes retry logic (3 retries with exponential backoff for rate limits/server errors).
        Logs every call via LLMCallRecord.
        """
        use_model = model or self.model
        use_temperature = temperature if temperature is not None else self.default_temperature

        kwargs: dict[str, Any] = {
            "model": use_model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": use_temperature,
        }

        if system is not None:
            kwargs["system"] = system

        # Structured output via tool_use
        if response_model is not None:
            tool_name = response_model.__name__
            tool_schema = response_model.model_json_schema()
            # Remove title/description keys that Anthropic API doesn't need at top level
            tool_schema.pop("title", None)

            kwargs["tools"] = [
                {
                    "name": tool_name,
                    "description": f"Return a structured {tool_name} object.",
                    "input_schema": tool_schema,
                }
            ]
            kwargs["tool_choice"] = {"type": "tool", "name": tool_name}

        # Retry loop
        last_exception: Exception | None = None
        for attempt in range(self.MAX_RETRIES):
            try:
                start = time.monotonic()
                response = await self.client.messages.create(**kwargs)
                latency_ms = (time.monotonic() - start) * 1000
                break
            except (
                anthropic.RateLimitError,
                anthropic.InternalServerError,
                anthropic.APIConnectionError,
            ) as exc:
                last_exception = exc
                if attempt < self.MAX_RETRIES - 1:
                    delay = self.RETRY_BASE_DELAY * (2**attempt)
                    await asyncio.sleep(delay)
                continue
        else:
            raise last_exception  # type: ignore[misc]

        # Extract result
        tokens_input = response.usage.input_tokens
        tokens_output = response.usage.output_tokens

        if response_model is not None:
            # Find the tool_use block
            tool_result: dict | None = None
            for block in response.content:
                if block.type == "tool_use" and block.name == response_model.__name__:
                    tool_result = block.input  # type: ignore[assignment]
                    break

            if tool_result is None:
                raise ValueError(
                    f"Expected tool_use block for {response_model.__name__} "
                    f"but got: {[b.type for b in response.content]}"
                )

            parsed = response_model.model_validate(tool_result)

            record = LLMCallRecord(
                agent=agent_name,
                model=use_model,
                messages=messages,
                system=system,
                response=tool_result,
                tokens_input=tokens_input,
                tokens_output=tokens_output,
                latency_ms=latency_ms,
                cost_usd=compute_cost(use_model, tokens_input, tokens_output),
            )
            self.call_history.append(record)
            return parsed
        else:
            # Plain text response
            text_parts = []
            for block in response.content:
                if block.type == "text":
                    text_parts.append(block.text)
            result_text = "\n".join(text_parts)

            record = LLMCallRecord(
                agent=agent_name,
                model=use_model,
                messages=messages,
                system=system,
                response=result_text,
                tokens_input=tokens_input,
                tokens_output=tokens_output,
                latency_ms=latency_ms,
                cost_usd=compute_cost(use_model, tokens_input, tokens_output),
            )
            self.call_history.append(record)
            return result_text

    @property
    def total_cost(self) -> float:
        """Sum of all recorded call costs."""
        return sum(r.cost_usd for r in self.call_history)

    @property
    def total_tokens(self) -> tuple[int, int]:
        """Total (input_tokens, output_tokens) across all calls."""
        inp = sum(r.tokens_input for r in self.call_history)
        out = sum(r.tokens_output for r in self.call_history)
        return inp, out
