import pytest

from agentbench.metrics import CallUsage, MetricsSnapshot
from agentbench.pricing import Pricing
from agentbench.runner import RunResult, append_result
from agentbench.scaling import parse_point, scaling_table, write_scaling

PRICING = Pricing(input=0.1, output=0.5, input_long=0.5, output_long=2.5, long_threshold=100_000)


def _run(agent: str, peak: int) -> RunResult:
    return RunResult(
        task_id="T06",
        category="single-sector",
        agent=agent,
        model="m",
        repeat=0,
        success=True,
        score=1.0,
        failed_checks=[],
        answer="",
        error=None,
        metrics=MetricsSnapshot(
            llm_calls=1,
            tool_calls=1,
            input_tokens=peak,
            output_tokens=10,
            max_input_tokens=peak,
            latency_s=1.0,
            tools_used={},
            calls=[CallUsage(input_tokens=peak, output_tokens=10)],
        ),
    )


def test_parse_point():
    assert parse_point("16000=results/x.jsonl")[0] == 16000
    with pytest.raises(ValueError):
        parse_point("results/x.jsonl")


def test_table_flags_prompts_that_overflow_small_windows():
    points = [
        (3000, _run("langgraph", 60_000)),
        (16000, _run("langgraph", 250_000)),
        (16000, _run("deepagents", 40_000)),
    ]
    table = scaling_table(points, PRICING)
    rows = table.splitlines()[2:]
    assert rows[0].startswith("| 3,000 | langgraph")
    assert rows[1].startswith("| 16,000 | langgraph") and rows[1].endswith("**no** | **no** |")
    assert rows[2].startswith("| 16,000 | deepagents") and rows[2].endswith("yes | yes |")


def test_write_scaling_with_plot(tmp_path):
    pytest.importorskip("matplotlib")
    lg, da = tmp_path / "lg.jsonl", tmp_path / "da.jsonl"
    append_result(lg, _run("langgraph", 180_000))
    append_result(da, _run("deepagents", 45_000))
    out, png = tmp_path / "SCALING.md", tmp_path / "scaling.png"
    text = write_scaling([f"16000={lg}", f"16000={da}"], "T06", out, PRICING, png)
    assert "| 16,000 | langgraph" in text and png.stat().st_size > 0


def test_window_columns_use_the_largest_run():
    # Mean peak is 150k (fits 200k) but one run reached 210k, so 200k must say "no".
    points = [(16000, _run("langgraph", 90_000)), (16000, _run("langgraph", 210_000))]
    row = scaling_table(points, PRICING).splitlines()[2]
    assert "150,000" in row and row.endswith("**no** | **no** |")
