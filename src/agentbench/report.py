"""Turn result files into a markdown comparison. All numbers are computed, never typed."""

from collections import defaultdict
from collections.abc import Sequence
from itertools import groupby
from pathlib import Path
from statistics import mean

from agentbench.runner import RunResult, load_results

BASELINE = "langgraph"


def _by_agent(results: Sequence[RunResult]) -> dict[str, list[RunResult]]:
    grouped: dict[str, list[RunResult]] = defaultdict(list)
    for r in results:
        grouped[r.agent].append(r)
    return dict(sorted(grouped.items(), key=lambda kv: (kv[0] != BASELINE, kv[0])))


def _pct(values: Sequence[bool | float]) -> str:
    return f"{100 * mean(values):.0f}%" if values else "n/a"


def _num(values: Sequence[float], digits: int = 0) -> str:
    return f"{mean(values):,.{digits}f}" if values else "n/a"


def compress_trace(sequence: Sequence[str]) -> str:
    """['a','a','b'] -> 'a x2 -> b'. Keeps traces readable."""
    parts = []
    for name, group in groupby(sequence):
        n = len(list(group))
        parts.append(f"{name} x{n}" if n > 1 else name)
    return " -> ".join(parts) if parts else "(no tool calls)"


def summary_table(by_agent: dict[str, list[RunResult]]) -> str:
    rows = [
        "| Agent | Runs | Success | Facts found | LLM calls | Tool calls | Total tokens "
        "| Peak prompt (tokens) | Latency (s) | Errors |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for agent, rs in by_agent.items():
        rows.append(
            f"| {agent} | {len(rs)} | {_pct([r.success for r in rs])} | "
            f"{_pct([r.score for r in rs])} | {_num([r.metrics.llm_calls for r in rs], 1)} | "
            f"{_num([r.metrics.tool_calls for r in rs], 1)} | "
            f"{_num([r.metrics.total_tokens for r in rs])} | "
            f"{_num([r.metrics.max_input_tokens for r in rs])} | "
            f"{_num([r.metrics.latency_s for r in rs], 1)} | {sum(bool(r.error) for r in rs)} |"
        )
    return "\n".join(rows)


def category_table(by_agent: dict[str, list[RunResult]]) -> str:
    categories = sorted({r.category for rs in by_agent.values() for r in rs})
    header = "| Task group | " + " | ".join(by_agent) + " |"
    rows = [header, "|---|" + "---|" * len(by_agent)]
    for cat in categories:
        cells = []
        for rs in by_agent.values():
            subset = [r for r in rs if r.category == cat]
            ok = sum(r.success for r in subset)
            cells.append(f"{ok}/{len(subset)}" if subset else "n/a")
        rows.append(f"| {cat} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def task_table(by_agent: dict[str, list[RunResult]]) -> str:
    task_ids = sorted({r.task_id for rs in by_agent.values() for r in rs})
    header = "| Task | " + " | ".join(f"{a} (pass / calls / tokens)" for a in by_agent) + " |"
    rows = [header, "|---|" + "---|" * len(by_agent)]
    for tid in task_ids:
        cells = []
        for rs in by_agent.values():
            subset = [r for r in rs if r.task_id == tid]
            if not subset:
                cells.append("n/a")
                continue
            ok = sum(r.success for r in subset)
            calls = _num([r.metrics.llm_calls for r in subset], 1)
            tokens = _num([r.metrics.total_tokens for r in subset])
            cells.append(f"{ok}/{len(subset)} / {calls} / {tokens}")
        rows.append(f"| {tid} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def paired_summary(by_agent: dict[str, list[RunResult]], other: str) -> str | None:
    """Count (task, repeat) pairs where only one of the two agents succeeded."""
    if BASELINE not in by_agent or other not in by_agent:
        return None
    base = {(r.task_id, r.repeat): r.success for r in by_agent[BASELINE]}
    new = {(r.task_id, r.repeat): r.success for r in by_agent[other]}
    pairs = base.keys() & new.keys()
    only_new = sum(new[p] and not base[p] for p in pairs)
    only_base = sum(base[p] and not new[p] for p in pairs)
    both = sum(new[p] and base[p] for p in pairs)
    neither = len(pairs) - only_new - only_base - both
    return (
        f"Of {len(pairs)} matched (task, repeat) pairs: both succeeded {both}, "
        f"only {other} succeeded {only_new}, only {BASELINE} succeeded {only_base}, "
        f"neither {neither}."
    )


def example_traces(by_agent: dict[str, list[RunResult]], task_id: str) -> str:
    lines = []
    for agent, rs in by_agent.items():
        run = next((r for r in rs if r.task_id == task_id and r.repeat == 0), None)
        if run:
            lines.append(
                f"- **{agent}** ({'pass' if run.success else 'FAIL'}, "
                f"{run.metrics.llm_calls} LLM calls): {compress_trace(run.metrics.tool_sequence)}"
            )
    return "\n".join(lines)


def failures(by_agent: dict[str, list[RunResult]], limit: int = 12) -> str:
    lines = []
    for agent, rs in by_agent.items():
        for r in [r for r in rs if not r.success][:limit]:
            reason = r.error or "missing: " + "; ".join(r.failed_checks)
            lines.append(f"- {agent} {r.task_id} (repeat {r.repeat}): {reason[:200]}")
    return "\n".join(lines) or "No failures."


def build_report(results: Sequence[RunResult], trace_task: str = "T09") -> str:
    by_agent = _by_agent(results)
    if not by_agent:
        return "No results yet.\n"
    models = sorted({r.model for r in results})
    sections = [
        "# Results: plain LangGraph vs deepagents",
        *(
            [
                "> **Warning:** these results mix several models, so the comparison is not fair. "
                "Re-run both agents with one model."
            ]
            if len(models) > 1
            else []
        ),
        f"Generated from the saved run files. Model(s): {', '.join(models)}. "
        "Averages are per run. Success means every required fact is in the answer.",
        "## Overall\n" + summary_table(by_agent),
        "## Success by task group (passed / runs)\n" + category_table(by_agent),
        "## Per task (passed / mean LLM calls / mean tokens)\n" + task_table(by_agent),
    ]
    for other in by_agent:
        if other != BASELINE and (line := paired_summary(by_agent, other)):
            sections.append(f"## Paired comparison: {other} vs {BASELINE}\n{line}")
    if traces := example_traces(by_agent, trace_task):
        sections.append(f"## Example tool-call traces ({trace_task}, repeat 0)\n{traces}")
    sections.append("## Failures\n" + failures(by_agent))
    sections.append(
        "## How to read this\n"
        "- Few runs per task means small differences are noise. Look for large, consistent gaps.\n"
        "- Token totals count every call, including sub-agent calls.\n"
        "- Latency includes any client-side rate limiting; compare it only if both agents ran "
        "under the same throttle."
    )
    return "\n\n".join(sections) + "\n"


def write_report(result_files: Sequence[Path], out: Path, trace_task: str = "T09") -> str:
    results = [r for f in result_files for r in load_results(f)]
    text = build_report(results, trace_task)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, "utf-8")
    return text
