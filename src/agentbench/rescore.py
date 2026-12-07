"""Re-score saved answers against the current task checks, without calling any model.

Use it after tightening a check: every saved run is scored again from its stored answer, so
results stay comparable without paying for new runs. Run metrics are never touched.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from agentbench.runner import RunResult, load_results
from agentbench.scoring import score_answer
from agentbench.tasks import Task


@dataclass(frozen=True)
class Change:
    agent: str
    task_id: str
    repeat: int
    before: bool
    after: bool
    failed: list[str]


def rescore_results(
    results: Sequence[RunResult], tasks: Sequence[Task]
) -> tuple[list[RunResult], list[Change]]:
    """Return updated copies of `results` and the list of runs whose outcome changed."""
    by_id = {t.id: t for t in tasks}
    updated, changes = [], []
    for r in results:
        task = by_id.get(r.task_id)
        if task is None:
            updated.append(r)
            continue
        score = score_answer(r.answer, task.checks)
        success = score.success and r.error is None
        new = r.model_copy(
            update={
                "success": success,
                "score": round(score.fraction, 3),
                "failed_checks": score.failed,
            }
        )
        updated.append(new)
        if success != r.success:
            changes.append(Change(r.agent, r.task_id, r.repeat, r.success, success, score.failed))
    return updated, changes


def rescore_file(path: Path, tasks: Sequence[Task], write: bool = False) -> list[Change]:
    """Re-score one JSONL file. Rewrites it only when `write` is true."""
    updated, changes = rescore_results(load_results(path), tasks)
    if write:
        path.write_text("".join(r.model_dump_json() + "\n" for r in updated), "utf-8")
    return changes
