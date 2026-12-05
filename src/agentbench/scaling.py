"""Scaling view: how each agent's context and cost grow as the reports get longer.

Runs of one task at several report lengths are compared. A plain agent keeps every report it
reads in its prompt, so its peak prompt should grow with report length. deepagents moves any
tool result above its eviction limit into its filesystem, so its peak prompt should level off.
"""

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from statistics import mean

from agentbench.pricing import Pricing
from agentbench.report import BASELINE, run_cost
from agentbench.runner import RunResult, load_results

# Context windows of common model classes, to show which runs would not fit at all.
WINDOWS = (128_000, 200_000)

Point = tuple[int, RunResult]  # (approximate words per report, run)


def parse_point(spec: str) -> tuple[int, Path]:
    """'16000=results/realistic/langgraph.jsonl' -> (16000, Path(...))."""
    words, _, path = spec.partition("=")
    if not words.isdigit() or not path:
        raise ValueError(f"expected WORDS=FILE, got {spec!r}")
    return int(words), Path(path)


def load_points(specs: Sequence[str], task_id: str) -> list[Point]:
    points = []
    for spec in specs:
        words, path = parse_point(spec)
        points += [
            (words, r) for r in load_results(path) if r.task_id == task_id and not r.infra_error
        ]
    return points


def _group(points: Sequence[Point]) -> dict[tuple[int, str], list[RunResult]]:
    grouped: dict[tuple[int, str], list[RunResult]] = defaultdict(list)
    for words, r in points:
        grouped[(words, r.agent)].append(r)
    return dict(sorted(grouped.items(), key=lambda kv: (kv[0][0], kv[0][1] != BASELINE)))


def scaling_table(points: Sequence[Point], pricing: Pricing | None = None) -> str:
    windows = " | ".join(f"Fits {w // 1000}k window" for w in WINDOWS)
    rows = [
        f"| Words per report | Agent | Runs | Passed | Mean peak prompt (tokens) | Total tokens "
        f"| Est. cost per run ($) | {windows} |",
        "|---|---|---|---|---|---|---|" + "---|" * len(WINDOWS),
    ]
    for (words, agent), rs in _group(points).items():
        peak = mean(r.metrics.max_input_tokens for r in rs)
        largest = max(r.metrics.max_input_tokens for r in rs)  # one overflowing run is enough
        costs = [run_cost(r, pricing) for r in rs]
        cost = "n/a" if any(c is None for c in costs) else f"{mean(costs):.4f}"
        fits = " | ".join("yes" if largest <= w else "**no**" for w in WINDOWS)
        rows.append(
            f"| {words:,} | {agent} | {len(rs)} | {sum(r.success for r in rs)}/{len(rs)} | "
            f"{peak:,.0f} | {mean(r.metrics.total_tokens for r in rs):,.0f} | {cost} | {fits} |"
        )
    return "\n".join(rows)


def plot_scaling(points: Sequence[Point], out: Path, task_id: str, threshold: int) -> None:
    """Peak prompt vs report length, one line per agent. Needs matplotlib (the `plot` extra)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {BASELINE: "#257de0", "deepagents": "#f47230"}  # categorical slots 1 and 2
    text, muted, grid = "#1f1f1f", "#6b6b6b", "#e5e5e5"
    series: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for (words, agent), rs in _group(points).items():
        series[agent].append((words, mean(r.metrics.max_input_tokens for r in rs) / 1000))

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    for agent, xy in series.items():
        xs, ys = zip(*sorted(xy), strict=True)
        color = colors.get(agent, "#00b894")
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=7, label=agent)
        ax.annotate(
            f"{agent}  {ys[-1]:.0f}k",
            (xs[-1], ys[-1]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=text,
        )
    ax.axhline(threshold / 1000, color=muted, linewidth=1, linestyle="--")
    ax.annotate(
        f"{threshold // 1000}k: Haiku 5.5 price step (5x above)",
        (0, threshold / 1000),
        xycoords=("axes fraction", "data"),
        xytext=(4, 4),
        textcoords="offset points",
        fontsize=8,
        color=muted,
    )
    ax.set_title(
        f"Peak prompt size by report length ({task_id})", loc="left", fontsize=11, color=text
    )
    ax.set_xlabel("Words per report", color=muted, fontsize=9)
    ax.set_ylabel("Peak prompt (thousand tokens)", color=muted, fontsize=9)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=grid, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(grid)
    ax.tick_params(colors=muted, labelsize=8)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, 0.92))
    ax.set_xlim(right=max(x for xy in series.values() for x, _ in xy) * 1.22)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def write_scaling(
    specs: Sequence[str],
    task_id: str,
    out: Path,
    pricing: Pricing | None = None,
    plot: Path | None = None,
) -> str:
    points = load_points(specs, task_id)
    if not points:
        text = f"No runs of {task_id} in the given files.\n"
    else:
        text = (
            f"# Scaling: {task_id} at different report lengths\n\n"
            "Same task, same model, longer reports. Peak prompt is the largest prompt sent in "
            "one call (averaged over runs). A window column says whether every run's peak "
            "would fit a model with that context window.\n\n"
            + scaling_table(points, pricing)
            + "\n"
        )
        if plot:
            plot_scaling(points, plot, task_id, pricing.long_threshold if pricing else 100_000)
            text += f"\n![Peak prompt by report length]({plot.name})\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, "utf-8")
    return text
