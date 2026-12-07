"""Run one agent on benchmark tasks and record results as JSON lines (one line per run)."""

import logging
import time
from collections.abc import Sequence
from pathlib import Path

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.runnables import Runnable
from pydantic import BaseModel

from agentbench.errors import ErrorKind, classify_exception, classify_text
from agentbench.metrics import MetricsSnapshot, RunMetrics
from agentbench.scoring import score_answer
from agentbench.tasks import Task

log = logging.getLogger(__name__)


class RunResult(BaseModel):
    task_id: str
    category: str
    agent: str
    model: str
    repeat: int
    success: bool
    score: float  # fraction of required facts present
    failed_checks: list[str]
    answer: str
    error: str | None
    metrics: MetricsSnapshot
    error_kind: ErrorKind | None = None  # absent in older files; see `kind`

    @property
    def kind(self) -> ErrorKind | None:
        """Why the run errored. Older result lines have no stored kind, so it is derived from
        the error text."""
        return self.error_kind or classify_text(self.error)

    @property
    def infra_error(self) -> bool:
        """True only for provider failures (quota, network, auth, rejected request).

        Those say nothing about the agent, so such runs are retried on --resume and left out of
        the report. Step-limit hits, context overflows and crashes in an agent's own code are
        real failures and stay in the results.
        """
        return self.kind == "provider"


def final_text(messages: Sequence[AnyMessage]) -> str:
    """Text of the last AI message. Content may be a string or a list of content blocks."""
    for message in reversed(messages):
        if not isinstance(message, AIMessage):
            continue
        content = message.content
        if isinstance(content, str):
            return content
        parts = [b if isinstance(b, str) else b.get("text", "") for b in content]
        return "".join(parts)
    return ""


def run_task(
    agent: Runnable, agent_name: str, model_name: str, task: Task, max_steps: int, repeat: int = 0
) -> RunResult:
    """Run the agent once. Failures are recorded, never raised, so one task cannot stop a run."""
    # The step limit is enforced by counting model calls in the callback, so it is the same for
    # both agents. The graph recursion limit is only a generous safety net: deepagents uses more
    # graph steps per model call (middleware nodes) than the plain loop.
    metrics = RunMetrics(max_calls=max_steps)
    config = {"callbacks": [metrics], "recursion_limit": 10 * max_steps + 10}
    answer, error, kind = "", None, None
    start = time.perf_counter()
    try:
        state = agent.invoke({"messages": [HumanMessage(task.prompt)]}, config=config)
        answer = final_text(state["messages"])
    except Exception as exc:  # noqa: BLE001 - record any provider or tool failure
        kind = classify_exception(exc)
        if kind == "step_limit":
            error = f"step limit reached ({max_steps} model calls)"
        else:
            error = f"{type(exc).__name__}: {exc}"
    latency = time.perf_counter() - start

    score = score_answer(answer, task.checks)
    return RunResult(
        task_id=task.id,
        category=task.category,
        agent=agent_name,
        model=model_name,
        repeat=repeat,
        success=score.success and error is None,
        score=round(score.fraction, 3),
        failed_checks=score.failed,
        answer=answer,
        error=error,
        error_kind=kind,
        metrics=metrics.snapshot(latency),
    )


def load_results(path: Path) -> list[RunResult]:
    if not path.exists():
        return []
    lines = path.read_text("utf-8").splitlines()
    return [RunResult.model_validate_json(line) for line in lines if line.strip()]


def append_result(path: Path, result: RunResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(result.model_dump_json() + "\n")


def run_benchmark(
    agent: Runnable,
    agent_name: str,
    model_name: str,
    tasks: Sequence[Task],
    out: Path,
    max_steps: int,
    repeats: int = 1,
    resume: bool = False,
) -> list[RunResult]:
    """Run every task `repeats` times, appending each result to `out` as soon as it finishes.

    With resume=True, (task, repeat) pairs already in `out` are skipped, so a run interrupted by
    an API quota can be continued without repeating paid calls.
    """
    previous = load_results(out) if resume else []
    done = {(r.task_id, r.repeat) for r in previous if not r.infra_error}
    results: list[RunResult] = []
    for repeat in range(repeats):
        for task in tasks:
            if (task.id, repeat) in done:
                log.info("skip %s repeat %d (already in %s)", task.id, repeat, out)
                continue
            result = run_task(agent, agent_name, model_name, task, max_steps, repeat)
            append_result(out, result)
            results.append(result)
            log.info(
                "%s r%d %s: %s score=%.2f calls=%d tokens=%d %.1fs%s",
                task.id,
                repeat,
                agent_name,
                "PASS" if result.success else "FAIL",
                result.score,
                result.metrics.llm_calls,
                result.metrics.total_tokens,
                result.metrics.latency_s,
                f" error={result.error}" if result.error else "",
            )
    return results
