from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from agentbench.metrics import CallUsage, RunMetrics
from agentbench.pricing import Pricing

HAIKU = Pricing(input=0.10, output=0.50, input_long=0.50, output_long=2.50, long_threshold=100_000)


def _llm_end(metrics: RunMetrics, usage: dict) -> None:
    message = AIMessage(content="x", usage_metadata=usage)
    metrics.on_llm_end(LLMResult(generations=[[ChatGeneration(message=message)]]))


def test_metrics_record_cache_tokens_per_call():
    m = RunMetrics()
    _llm_end(
        m,
        {
            "input_tokens": 1_000,
            "output_tokens": 50,
            "total_tokens": 1_050,
            "input_token_details": {"cache_read": 600, "cache_creation": 300},
        },
    )
    _llm_end(m, {"input_tokens": 200, "output_tokens": 10, "total_tokens": 210})
    snap = m.snapshot(1.0)
    assert (snap.cache_read_tokens, snap.cache_write_tokens) == (600, 300)
    assert [c.input_tokens for c in snap.calls] == [1_000, 200]
    assert snap.calls[1].cache_read == 0


def test_ephemeral_cache_writes_are_counted():
    m = RunMetrics()
    _llm_end(
        m,
        {
            "input_tokens": 500,
            "output_tokens": 5,
            "total_tokens": 505,
            "input_token_details": {"cache_creation": 0, "ephemeral_5m_input_tokens": 400},
        },
    )
    assert m.snapshot(0).cache_write_tokens == 400


def test_short_and_long_prompts_use_different_rates():
    short = CallUsage(input_tokens=100_000, output_tokens=1_000)
    long = CallUsage(input_tokens=100_001, output_tokens=1_000)
    assert HAIKU.call_cost(short) == (100_000 * 0.10 + 1_000 * 0.50) / 1e6
    assert HAIKU.call_cost(long) == (100_001 * 0.50 + 1_000 * 2.50) / 1e6


def test_cached_reads_are_cheaper_than_fresh_input():
    fresh = CallUsage(input_tokens=50_000)
    cached = CallUsage(input_tokens=50_000, cache_read=40_000)
    assert HAIKU.call_cost(cached) < HAIKU.call_cost(fresh)
    assert HAIKU.call_cost(cached) == (10_000 * 0.10 + 40_000 * 0.01) / 1e6


def test_old_result_files_still_load():
    from agentbench.metrics import MetricsSnapshot

    old = MetricsSnapshot(
        llm_calls=1,
        tool_calls=0,
        input_tokens=10,
        output_tokens=1,
        max_input_tokens=10,
        latency_s=0.1,
        tools_used={},
    )
    assert old.calls == [] and old.cache_read_tokens == 0
