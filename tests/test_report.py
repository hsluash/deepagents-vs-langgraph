from agentbench.metrics import MetricsSnapshot
from agentbench.report import BASELINE, _by_agent, build_report, compress_trace, paired_summary
from agentbench.runner import RunResult, append_result, load_results


def _result(agent, task, ok, repeat=0, calls=5, tokens=1000, trace=()):
    return RunResult(
        task_id=task,
        category="lookup" if task == "T01" else "all-companies",
        agent=agent,
        model="fake",
        repeat=repeat,
        success=ok,
        score=1.0 if ok else 0.5,
        failed_checks=[] if ok else ['contains "x"'],
        answer="a",
        error=None,
        metrics=MetricsSnapshot(
            llm_calls=calls,
            tool_calls=len(trace),
            input_tokens=tokens,
            output_tokens=0,
            max_input_tokens=tokens // 2,
            latency_s=1.5,
            tools_used={},
            tool_sequence=list(trace),
        ),
    )


def test_compress_trace():
    assert compress_trace(["a", "a", "b", "a"]) == "a x2 -> b -> a"
    assert compress_trace([]) == "(no tool calls)"


def test_report_contains_both_agents_and_numbers():
    results = [
        _result("langgraph", "T01", True),
        _result("langgraph", "T09", False, calls=20, tokens=90000, trace=["read_document"] * 3),
        _result("deepagents", "T01", True),
        _result("deepagents", "T09", True, calls=12, tokens=40000, trace=["task", "task"]),
    ]
    text = build_report(results, trace_task="T09")
    assert "| langgraph | 2 | 50% |" in text
    assert "| deepagents | 2 | 100% |" in text
    assert "read_document x3" in text and "task x2" in text
    assert "only deepagents succeeded 1" in text
    assert text.index("| langgraph | 2") < text.index("| deepagents | 2")  # baseline first


def test_paired_summary_requires_both_agents():
    only = _by_agent([_result("langgraph", "T01", True)])
    assert paired_summary(only, "deepagents") is None
    assert BASELINE in only


def test_mixed_models_trigger_a_warning():
    other = _result("deepagents", "T01", True)
    other.model = "another-model"
    text = build_report([_result("langgraph", "T01", True), other])
    assert "mix several models" in text


def test_empty_results_message():
    assert build_report([]) == "No results yet.\n"


def test_old_result_lines_without_trace_still_load(tmp_path):
    path = tmp_path / "r.jsonl"
    result = _result("langgraph", "T01", True)
    line = result.model_dump_json().replace(',"tool_sequence":[]', "")
    path.write_text(line + "\n", "utf-8")
    assert load_results(path)[0].metrics.tool_sequence == []
    append_result(path, result)
    assert len(load_results(path)) == 2


def test_provider_errors_are_excluded_from_report_and_retried(tmp_path):
    from agentbench.runner import run_benchmark

    bad = _result("langgraph", "T01", False)
    bad.error = "GoogleRateLimitError: 429 RESOURCE_EXHAUSTED"
    good = _result("langgraph", "T02", True)
    assert bad.infra_error and not good.infra_error
    stepped = _result("langgraph", "T03", False)
    stepped.error = "step limit reached (40 model calls)"
    assert not stepped.infra_error  # a genuine agent failure stays in the results

    text = build_report([bad, good, stepped])
    assert "1 run(s) ended in provider errors" in text
    assert "| langgraph | 2 |" in text

    out = tmp_path / "r.jsonl"
    append_result(out, bad)
    append_result(out, good)
    ran: list[str] = []

    class Stub:
        def invoke(self, *a, **k):
            ran.append("x")
            return {"messages": []}

    from agentbench.tasks import Task

    tasks = [Task(id=i, category="lookup", prompt="p", checks=[]) for i in ("T01", "T02")]
    run_benchmark(Stub(), "langgraph", "m", tasks, out, max_steps=2, resume=True)
    assert len(ran) == 1  # only T01 (provider error) is retried; T02 is kept


def test_report_compares_only_tasks_both_agents_completed():
    results = [
        _result("langgraph", "T01", True, tokens=1000),
        _result("langgraph", "T10", False, tokens=400000),  # deepagents never ran this
        _result("deepagents", "T01", True, tokens=2000),
        _result("deepagents", "T09", True, tokens=5000),  # langgraph never ran this
    ]
    text = build_report(results)
    assert "2 run(s) have no counterpart" in text
    assert "400,000" not in text  # the unmatched expensive run must not inflate the average
    assert "## Tool use" in text


def test_cost_breakdown_splits_price_tier_and_caching():
    from agentbench.metrics import CallUsage
    from agentbench.pricing import Pricing
    from agentbench.report import cost_breakdown

    pricing = Pricing(input=1.0, output=5.0, input_long=5.0, output_long=25.0, long_threshold=1000)
    big = _result("langgraph", "T01", True)
    big.metrics.calls = [CallUsage(input_tokens=2000, output_tokens=100, cache_read=1000)]
    small = _result("deepagents", "T01", True)
    small.metrics.calls = [CallUsage(input_tokens=500, output_tokens=100)]
    table = cost_breakdown({"langgraph": [big], "deepagents": [small]}, pricing)
    # flat 2000*1+100*5 = 2500; tiered 2000*5+100*25 = 12500 ; cached 1000*5+1000*0.5+2500
    assert "| langgraph | 0.0025 | 0.0125 | 0.0080 |" in table
    assert "| deepagents | 0.0010 | 0.0010 | 0.0010 |" in table
    assert "langgraph / deepagents" in table


def test_cost_breakdown_needs_per_call_usage():
    from agentbench.pricing import Pricing
    from agentbench.report import cost_breakdown

    p = Pricing(input=1, output=1, input_long=1, output_long=1, long_threshold=1)
    assert cost_breakdown({"langgraph": [_result("langgraph", "T01", True)]}, p) is None
