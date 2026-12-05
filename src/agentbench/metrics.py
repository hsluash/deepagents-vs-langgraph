"""Run metrics collected through LangChain callbacks.

Callbacks are used (rather than reading the final message list) because they also see LLM and
tool calls made inside sub-agents, which never appear in the parent agent's message list.
"""

from collections import Counter
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult
from pydantic import BaseModel

_MAX_TRACE = 300


class CallUsage(BaseModel):
    """Token usage of one model call. `input_tokens` is the whole prompt, cached part included."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read: int = 0
    cache_write: int = 0


def _cache_tokens(usage: dict[str, Any]) -> tuple[int, int]:
    """(read, write) prompt-cache tokens from LangChain usage metadata; 0 when not reported."""
    details = usage.get("input_token_details") or {}
    read = details.get("cache_read") or 0
    write = (details.get("cache_creation") or 0) + sum(
        details.get(k) or 0 for k in ("ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens")
    )
    return int(read), int(write)


class RunMetrics(BaseCallbackHandler):
    """Counts LLM calls, tool calls and tokens for one agent run."""

    def __init__(self) -> None:
        self.llm_calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.max_input_tokens = 0  # largest prompt sent in one call (peak context size)
        self.cache_read_tokens = 0
        self.cache_write_tokens = 0
        self.calls: list[CallUsage] = []  # per call, so cost can be priced call by call
        self.tool_counts: Counter[str] = Counter()
        self.tool_sequence: list[str] = []  # ordered calls, for traces

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        self.llm_calls += 1
        for generations in response.generations:
            for generation in generations:
                usage = getattr(getattr(generation, "message", None), "usage_metadata", None)
                if not usage:
                    continue
                tokens_in = usage.get("input_tokens", 0)
                tokens_out = usage.get("output_tokens", 0)
                read, write = _cache_tokens(usage)
                self.input_tokens += tokens_in
                self.output_tokens += tokens_out
                self.cache_read_tokens += read
                self.cache_write_tokens += write
                self.max_input_tokens = max(self.max_input_tokens, tokens_in)
                self.calls.append(
                    CallUsage(
                        input_tokens=tokens_in,
                        output_tokens=tokens_out,
                        cache_read=read,
                        cache_write=write,
                    )
                )

    def on_tool_start(self, serialized: dict[str, Any] | None, *args: Any, **kwargs: Any) -> None:
        name = kwargs.get("name") or (serialized or {}).get("name") or "unknown"
        self.tool_counts[name] += 1
        if len(self.tool_sequence) < _MAX_TRACE:
            self.tool_sequence.append(name)

    def snapshot(self, latency_s: float) -> "MetricsSnapshot":
        return MetricsSnapshot(
            llm_calls=self.llm_calls,
            tool_calls=sum(self.tool_counts.values()),
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            max_input_tokens=self.max_input_tokens,
            latency_s=round(latency_s, 2),
            tools_used=dict(self.tool_counts),
            tool_sequence=list(self.tool_sequence),
            cache_read_tokens=self.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens,
            calls=list(self.calls),
        )


class MetricsSnapshot(BaseModel):
    llm_calls: int
    tool_calls: int
    input_tokens: int
    output_tokens: int
    max_input_tokens: int
    latency_s: float
    tools_used: dict[str, int]
    tool_sequence: list[str] = []
    # Added later; older result files lack them and load with the defaults.
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    calls: list[CallUsage] = []

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens
