"""Command line interface: `agentbench corpus | tasks | run | report | scaling | rescore`."""

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from agentbench.agents import AGENTS
from agentbench.corpus import load_companies, write_corpus
from agentbench.llm import build_llm
from agentbench.pricing import Pricing
from agentbench.prompts import build_system_prompt
from agentbench.report import write_report
from agentbench.rescore import rescore_file
from agentbench.runner import run_benchmark
from agentbench.scaling import write_scaling
from agentbench.settings import get_settings
from agentbench.tasks import build_tasks, select_tasks
from agentbench.tools import build_tools


def _cmd_corpus(args: argparse.Namespace) -> int:
    s = get_settings()
    companies = write_corpus(s.corpus_dir, s.seed, s.doc_words)
    print(f"Wrote {len(companies)} reports and facts.json to {s.corpus_dir}")
    return 0


def _cmd_tasks(args: argparse.Namespace) -> int:
    tasks = build_tasks(load_companies(get_settings().corpus_dir))
    for t in tasks:
        print(f"{t.id} [{t.category}] {t.prompt}")
        for c in t.checks:
            print(f"    expects: {c.describe()}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    s = get_settings()
    tasks = select_tasks(build_tasks(load_companies(s.corpus_dir)), args.task)
    agent = AGENTS[args.agent](
        build_llm(s), build_tools(s.corpus_dir), build_system_prompt(s.delegation_hint)
    )
    out = Path(args.out) if args.out else s.results_dir / f"{args.agent}.jsonl"
    results = run_benchmark(
        agent,
        args.agent,
        s.llm_model,
        tasks,
        out,
        max_steps=s.max_steps,
        repeats=args.repeats,
        resume=args.resume,
    )
    passed = sum(r.success for r in results)
    print(f"{passed}/{len(results)} tasks passed. Results appended to {out}")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    s = get_settings()
    files = [Path(f) for f in args.files] or sorted(s.results_dir.glob("*.jsonl"))
    out = Path(args.out)
    write_report(files, out, args.trace_task, Pricing.from_settings(s))
    print(f"Wrote {out} from {len(files)} result file(s)")
    return 0


def _cmd_scaling(args: argparse.Namespace) -> int:
    s = get_settings()
    plot = Path(args.plot) if args.plot else None
    write_scaling(args.point, args.task, Path(args.out), Pricing.from_settings(s), plot)
    print(f"Wrote {args.out}" + (f" and {plot}" if plot else ""))
    return 0


def _cmd_rescore(args: argparse.Namespace) -> int:
    s = get_settings()
    corpus = Path(args.corpus) if args.corpus else s.corpus_dir
    tasks = build_tasks(load_companies(corpus))
    total = 0
    for f in map(Path, args.files):
        changes = rescore_file(f, tasks, write=args.write)
        total += len(changes)
        for c in changes:
            outcome = "now passes" if c.after else "now FAILS"
            print(f"{f}: {c.agent} {c.task_id} repeat {c.repeat} {outcome} {c.failed}")
    verb = "Updated" if args.write else "Would change (dry run, use --write)"
    print(f"{verb}: {total} run(s) across {len(args.files)} file(s)")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agentbench", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("corpus", help="generate the synthetic reports").set_defaults(func=_cmd_corpus)
    sub.add_parser("tasks", help="print the benchmark tasks").set_defaults(func=_cmd_tasks)

    run = sub.add_parser("run", help="run one agent on the tasks")
    run.add_argument("--agent", choices=sorted(AGENTS), required=True)
    run.add_argument("--task", action="append", help="task id (repeatable); default: all")
    run.add_argument("--repeats", type=int, default=1, help="runs per task")
    run.add_argument("--out", help="JSONL output path (default: results/<agent>.jsonl)")
    run.add_argument("--resume", action="store_true", help="skip runs already in the output file")
    run.set_defaults(func=_cmd_run)

    rep = sub.add_parser("report", help="build the markdown comparison from result files")
    rep.add_argument("files", nargs="*", help="JSONL files (default: results/*.jsonl)")
    rep.add_argument("--out", default="results/RESULTS.md")
    rep.add_argument("--trace-task", default="T09", help="task whose tool traces are shown")
    rep.set_defaults(func=_cmd_report)

    sca = sub.add_parser("scaling", help="compare one task across report lengths")
    sca.add_argument("--task", required=True, help="task id, e.g. T06")
    sca.add_argument(
        "--point",
        action="append",
        required=True,
        help="WORDS=FILE, e.g. 16000=results/realistic/langgraph.jsonl (repeatable)",
    )
    sca.add_argument("--out", default="results/SCALING.md")
    sca.add_argument("--plot", help="PNG path for the chart (needs the plot extra)")
    sca.set_defaults(func=_cmd_scaling)

    res = sub.add_parser("rescore", help="re-score saved answers against the current checks")
    res.add_argument("files", nargs="+", help="JSONL result files")
    res.add_argument("--corpus", help="corpus directory the runs used (default: settings)")
    res.add_argument("--write", action="store_true", help="rewrite the files (default: dry run)")
    res.set_defaults(func=_cmd_rescore)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
