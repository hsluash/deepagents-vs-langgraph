from agentbench.rescore import rescore_file, rescore_results
from agentbench.runner import append_result, load_results
from agentbench.scoring import Check
from agentbench.tasks import Task
from tests.test_report import _result


def _task(*texts):
    return Task(
        id="T01",
        category="lookup",
        prompt="p",
        checks=[Check(kind="contains", text=t) for t in texts],
    )


def test_rescore_flips_outcome_when_checks_change():
    r = _result("langgraph", "T01", True)
    r.answer = "alpha"
    updated, changes = rescore_results([r], [_task("alpha", "beta")])
    assert not updated[0].success and updated[0].failed_checks == ['contains "beta"']
    assert updated[0].score == 0.5
    assert [(c.before, c.after) for c in changes] == [(True, False)]


def test_rescore_keeps_errors_failed_and_metrics_untouched():
    r = _result("langgraph", "T01", False)
    r.answer, r.error = "alpha", "step limit reached (40 model calls)"
    updated, changes = rescore_results([r], [_task("alpha")])
    assert not updated[0].success and not changes
    assert updated[0].metrics == r.metrics


def test_rescore_file_is_a_dry_run_unless_asked(tmp_path):
    path = tmp_path / "r.jsonl"
    r = _result("langgraph", "T01", True)
    r.answer = "alpha"
    append_result(path, r)
    assert len(rescore_file(path, [_task("alpha", "beta")])) == 1
    assert load_results(path)[0].success  # untouched
    rescore_file(path, [_task("alpha", "beta")], write=True)
    assert not load_results(path)[0].success
