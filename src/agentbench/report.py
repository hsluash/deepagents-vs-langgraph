"""Turn result files into a markdown comparison. All numbers are computed, never typed."""

from collections import Counter, defaultdict
from collections.abc import Sequence
from itertools import groupby
from pathlib import Path
from statistics import mean

from agentbench.pricing import Pricing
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


def run_cost(r: RunResult, pricing: Pricing | None) -> float | None:
    """Estimated US$ for one run, or None when prices or per-call usage are missing
    (result files written before per-call usage was recorded)."""
    if pricing is None or not r.metrics.calls:
        return None
    return pricing.run_cost(r.metrics.calls)


def _cost(rs: Sequence[RunResult], pricing: Pricing | None) -> str:
    costs = [run_cost(r, pricing) for r in rs]
    if not costs or any(c is None for c in costs):
        return "n/a"
    return f"{mean(costs):.4f}"


def _cache_share(rs: Sequence[RunResult]) -> str:
    total = sum(r.metrics.input_tokens for r in rs)
    if not total or not any(r.metrics.calls for r in rs):
        return "n/a"
    return f"{100 * sum(r.metrics.cache_read_tokens for r in rs) / total:.0f}%"


def compress_trace(sequence: Sequence[str]) -> str:
    """['a','a','b'] -> 'a x2 -> b'. Keeps traces readable."""
    parts = []
    for name, group in groupby(sequence):
        n = len(list(group))
        parts.append(f"{name} x{n}" if n > 1 else name)
    return " -> ".join(parts) if parts else "(no tool calls)"


def summary_table(by_agent: dict[str, list[RunResult]], pricing: Pricing | None = None) -> str:
    rows = [
        "| Agent | Runs | Success | Facts found | LLM calls | Tool calls | Total tokens "
        "| Peak prompt (tokens) | Prompt read from cache | Est. cost per run ($) "
        "| Latency (s) | Errors |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for agent, rs in by_agent.items():
        rows.append(
            f"| {agent} | {len(rs)} | {_pct([r.success for r in rs])} | "
            f"{_pct([r.score for r in rs])} | {_num([r.metrics.llm_calls for r in rs], 1)} | "
            f"{_num([r.metrics.tool_calls for r in rs], 1)} | "
            f"{_num([r.metrics.total_tokens for r in rs])} | "
            f"{_num([r.metrics.max_input_tokens for r in rs])} | {_cache_share(rs)} | "
            f"{_cost(rs, pricing)} | "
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


def task_table(by_agent: dict[str, list[RunResult]], pricing: Pricing | None = None) -> str:
    task_ids = sorted({r.task_id for rs in by_agent.values() for r in rs})
    header = (
        "| Task | "
        + " | ".join(f"{a} (pass / calls / tokens / peak prompt / $)" for a in by_agent)
        + " |"
    )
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
            peak = _num([r.metrics.max_input_tokens for r in subset])
            cost = _cost(subset, pricing)
            cells.append(f"{ok}/{len(subset)} / {calls} / {tokens} / {peak} / {cost}")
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


def matched_only(by_agent: dict[str, list[RunResult]]) -> dict[str, list[RunResult]]:
    """Keep only (task, repeat) pairs that every agent completed, so averages compare like
    with like. Without this, an agent that skipped a hard task would look cheaper."""
    if len(by_agent) < 2:
        return by_agent
    keys = [{(r.task_id, r.repeat) for r in rs} for rs in by_agent.values()]
    shared = set.intersection(*keys)
    return {a: [r for r in rs if (r.task_id, r.repeat) in shared] for a, rs in by_agent.items()}


def tool_use_table(by_agent: dict[str, list[RunResult]]) -> str:
    totals = {a: Counter() for a in by_agent}
    for agent, rs in by_agent.items():
        for r in rs:
            totals[agent].update(r.metrics.tools_used)
    names = sorted({n for c in totals.values() for n in c})
    rows = ["| Tool | " + " | ".join(by_agent) + " |", "|---|" + "---|" * len(by_agent)]
    rows += [f"| {n} | " + " | ".join(str(totals[a][n]) for a in by_agent) + " |" for n in names]
    return "\n".join(rows)


def cost_breakdown(by_agent: dict[str, list[RunResult]], pricing: Pricing | None) -> str | None:
    """Mean cost per run in three steps (flat price, + long-prompt tier, + caching), so the gap
    between agents can be split into token volume, price tier and caching."""
    if pricing is None:
        return None
    steps = {}
    for agent, rs in by_agent.items():
        if not rs or not all(r.metrics.calls for r in rs):
            return None
        per_run = [pricing.run_steps(r.metrics.calls) for r in rs]
        steps[agent] = tuple(mean(s[i] for s in per_run) for i in range(3))
    rows = [
        "| Agent | Flat price, no cache ($) | + long-prompt price tier ($) "
        "| + prompt caching = estimate ($) |",
        "|---|---|---|---|",
    ]
    rows += [f"| {a} | " + " | ".join(f"{v:.4f}" for v in s) + " |" for a, s in steps.items()]
    base = steps.get(BASELINE)
    for agent, s in steps.items():
        if base and agent != BASELINE and all(s):
            ratios = " | ".join(f"{b / v:.1f}x" for b, v in zip(base, s, strict=True))
            rows.append(f"| **{BASELINE} / {agent}** | {ratios} |")
    return "\n".join(rows)


def error_table(everything: dict[str, list[RunResult]]) -> str | None:
    """Count errored runs by kind, so it is visible what was excluded and what was kept."""
    kinds = ("provider", "step_limit", "context_overflow", "agent")
    counts = {a: Counter(r.kind for r in rs if r.error) for a, rs in everything.items()}
    if not any(counts.values()):
        return None
    rows = [
        "| Agent | " + " | ".join(kinds) + " |",
        "|---|" + "---|" * len(kinds),
    ]
    rows += [f"| {a} | " + " | ".join(str(c[k]) for k in kinds) + " |" for a, c in counts.items()]
    return "\n".join(rows)


def build_report(
    all_results: Sequence[RunResult], trace_task: str = "T09", pricing: Pricing | None = None
) -> str:
    results = [r for r in all_results if not r.infra_error]
    skipped = len(all_results) - len(results)
    everything = _by_agent(results)
    if not everything:
        return "No results yet.\n"
    by_agent = matched_only(everything)
    unmatched = sum(len(rs) for rs in everything.values()) - sum(
        len(rs) for rs in by_agent.values()
    )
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
        *(
            [f"> {skipped} run(s) ended in provider errors (quota, network) and are excluded."]
            if skipped
            else []
        ),
        *(
            [
                f"> {unmatched} run(s) have no counterpart from the other agent (not run yet, or "
                "failed on a provider error) and are left out of every table below, so averages "
                "compare the same tasks."
            ]
            if unmatched
            else []
        ),
        "## Overall (tasks both agents completed)\n" + summary_table(by_agent, pricing),
        "## Success by task group (passed / runs)\n" + category_table(by_agent),
        "## Per task (passed / mean LLM calls / mean tokens / mean peak prompt / mean cost)\n"
        + task_table(by_agent, pricing),
    ]
    sections.append("## Tool use (total calls)\n" + tool_use_table(by_agent))
    if breakdown := cost_breakdown(by_agent, pricing):
        sections.append(
            "## Where the cost gap comes from (mean per run)\n"
            "Each column adds one pricing effect to the previous one, using the same recorded "
            "token counts.\n\n" + breakdown
        )
    if errors := error_table(everything):
        sections.append(
            "## Errored runs by kind (all runs)\n"
            "Only `provider` runs are excluded from the tables above; the other kinds are agent "
            "failures and are kept.\n\n" + errors
        )
    for other in by_agent:
        if other != BASELINE and (line := paired_summary(by_agent, other)):
            sections.append(f"## Paired comparison: {other} vs {BASELINE}\n{line}")
    if traces := example_traces(by_agent, trace_task):
        sections.append(f"## Example tool-call traces ({trace_task}, repeat 0)\n{traces}")
    sections.append("## Failures (all runs)\n" + failures(everything))
    sections.append(
        "## How to read this\n"
        "- Few runs per task means small differences are noise. Look for large, consistent gaps.\n"
        "- Token totals count every call, including sub-agent calls.\n"
        "- Cost is an estimate from recorded per-call usage and the prices in settings. Each "
        "call is priced on its own prompt size, so calls above the long-prompt threshold pay "
        "the higher rate. Older runs without per-call usage show n/a.\n"
        "- Latency includes any client-side rate limiting; compare it only if both agents ran "
        "under the same throttle."
    )
    return "\n\n".join(sections) + "\n"


def write_report(
    result_files: Sequence[Path],
    out: Path,
    trace_task: str = "T09",
    pricing: Pricing | None = None,
) -> str:
    results = [r for f in result_files for r in load_results(f)]
    text = build_report(results, trace_task, pricing)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, "utf-8")
    return text
