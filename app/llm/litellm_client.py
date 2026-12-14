"""litellm-backed implementation of `LLMClient`.

Streaming with tool calls, a 20 s per-call timeout (§8.1) and `max_tokens` from
settings. Provider selection is entirely `LLM_PROVIDER` / `LLM_MODEL` /
`LLM_BASE_URL`, so swapping provider is a configuration change.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any, Final

from app.llm.client import Completion, LLMClient, LLMError, ToolCall

DEFAULT_TIMEOUT: Final = 20.0


class LiteLLMClient(LLMClient):
    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        provider: str | None = None,
        api_base: str | None = None,
    ) -> None:
        self._model = f"{provider}/{model}" if provider else model
        self._api_key = api_key
        self._api_base = api_base

    async def stream(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]],
        timeout: float = DEFAULT_TIMEOUT,  # noqa: ASYNC109 - provider parameter
        max_tokens: int = 1000,
        model: str | None = None,
    ) -> AsyncIterator[str | Completion]:
        # Import through the guard: litellm calls load_dotenv() on import and would
        # copy a .env file into os.environ behind Settings' back.
        from app.settings import import_without_dotenv

        import_without_dotenv()
        from litellm import acompletion

        kwargs: dict[str, Any] = {
            "model": model or self._model,
            "messages": messages,
            "max_tokens": max_tokens,
            "timeout": timeout,
            "api_key": self._api_key,
            "stream": True,
            # Tool calls must arrive whole, so ask for the non-delta form.
            "stream_options": {"include_usage": True},
        }
        if tools:
            kwargs["tools"] = [{"type": "function", "function": tool} for tool in tools]
        if self._api_base:
            kwargs["api_base"] = self._api_base

        collected_calls: dict[int, dict[str, str]] = {}
        text_parts: list[str] = []
        usage_in = 0
        usage_out = 0
        finish: str = "stop"

        try:
            stream = await acompletion(**kwargs)
            async with asyncio.timeout(timeout):
                async for chunk in stream:
                    choice = _first_choice(chunk)
                    if choice is None:
                        usage = getattr(chunk, "usage", None)
                        if usage is not None:
                            usage_in = usage.prompt_tokens or usage_in
                            usage_out = usage.completion_tokens or usage_out
                        continue
                    delta = choice.delta
                    if getattr(delta, "content", None):
                        text_parts.append(delta.content)
                        yield delta.content
                    for call in getattr(delta, "tool_calls", None) or []:
                        _merge_call(collected_calls, call)
                    if choice.finish_reason:
                        finish = str(choice.finish_reason)
                    usage = getattr(chunk, "usage", None)
                    if usage is not None:
                        usage_in = usage.prompt_tokens or usage_in
                        usage_out = usage.completion_tokens or usage_out
        except TimeoutError as exc:
            raise LLMError("llm call timed out") from exc
        except LLMError:
            raise
        except Exception as exc:  # litellm raises a wide family; never leak it upward
            raise LLMError(f"llm call failed: {type(exc).__name__}") from exc

        calls = [
            ToolCall(
                tool_call_id=f"call_{index}",
                name=entry["name"],
                arguments=_parse_args(entry.get("arguments", "")),
                raw_arguments=entry.get("arguments", "{}") or "{}",
            )
            for index, entry in sorted(collected_calls.items())
        ]
        yield Completion(
            text="".join(text_parts),
            tool_calls=calls,
            input_tokens=usage_in,
            output_tokens=usage_out,
            finish_reason="tool_calls" if calls else finish,  # type: ignore[arg-type]
        )

    def count_tokens(self, messages: list[dict[str, Any]]) -> int:
        try:
            import litellm

            counted: int = litellm.token_counter(  # type: ignore[attr-defined]
                model=self._model, messages=messages
            )
            return counted
        except Exception:  # tokenizer unavailable: fall back to a conservative estimate
            chars = sum(len(json.dumps(message, default=str)) for message in messages)
            return chars // 3


def _first_choice(chunk: Any) -> Any:
    choices = getattr(chunk, "choices", None)
    if not choices:
        return None
    return choices[0]


def _merge_call(store: dict[int, dict[str, str]], call: Any) -> None:
    index = int(getattr(call, "index", 0) or 0)
    entry = store.setdefault(index, {"name": "", "arguments": ""})
    function = getattr(call, "function", None)
    if function is None:
        return
    if getattr(function, "name", None):
        entry["name"] = function.name
    if getattr(function, "arguments", None):
        entry["arguments"] += function.arguments


def _parse_args(raw: str) -> dict[str, Any]:
    if not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}
