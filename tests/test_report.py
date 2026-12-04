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
