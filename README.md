# Agent harness comparison: plain LangGraph vs deepagents

**Question:** does the `deepagents` harness (planning tool, virtual filesystem, sub-agents) make an
agent measurably better than a plain LangGraph tool-calling agent on long, multi-document tasks?

**Method:** both agents get the *same* LLM, the *same* tools, the *same* system prompt and the same
step limit. Only the harness differs. Both run on the same 10 tasks with exact, computed answers,
and I report success rate, LLM calls, tokens, peak context size and latency.

## Status

| Stage | Content | State |
|---|---|---|
| 1 | Shared benchmark, plain LangGraph agent (the control group) | **done** |
| 2 | deepagents agent (same model, tools, prompt) | **done** |
| 3 | Run both, results table, traces, honest analysis | tooling **done**, runs and write-up pending |

Results are generated into `results/RESULTS.md` by `make report`. The write-up below is added after both agents have been run.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
make install                  # pip install -e ".[dev]"
cp .env.example .env          # add GOOGLE_API_KEY (Google AI Studio)
make test                     # 37 tests, no API key or network needed
make corpus                   # generate the 16 reports (deterministic)
make tasks                    # print the 10 tasks and their expected answers
make run-langgraph            # plain LangGraph agent -> results/langgraph.jsonl
make run-deepagents           # deepagents agent -> results/deepagents.jsonl
make report                   # comparison tables -> results/RESULTS.md
```

**Fair comparison:** run both agents with the same model and the same `--repeats`. Delete old
files in `results/` first, because `--resume` and `report` use whatever is saved there. `report`
warns if the files mix models.

Useful options: `agentbench run --agent langgraph --task T03 --repeats 3 --resume`.
`--resume` skips runs already saved, so a run cut short by an API quota can be continued.

**Free-tier API limits:** set `AGENTBENCH_REQUESTS_PER_SECOND=0.15` in `.env` to stay under about 9
requests a minute. Throttling adds waiting time, so use `0` on a paid key when comparing latency.

**Switching model provider:** the model is one config string, `AGENTBENCH_LLM_MODEL`, for example
`openai:gpt-4.1` after `pip install -e ".[openai]"` and setting `OPENAI_API_KEY`. No code changes.

## The two agents

| | Plain LangGraph (control) | deepagents (treatment) |
|---|---|---|
| Model, tools, prompt, step limit | identical | identical |
| Loop | explicit `StateGraph`: model, tools, repeat | `create_deep_agent` defaults |
| Virtual filesystem | no | yes (`read_file`, `write_file`, ...) |
| Sub-agents | no | yes (`task` tool) |
| Context management | none | summarisation, eviction of very large tool results |

The deepagents agent uses the library defaults and nothing else, so the result describes what a
user gets from `create_deep_agent(model, tools, system_prompt)`. In the installed version
(0.7.44) the default stack does **not** include a planning tool (`write_todos`), so this
comparison tests filesystem, sub-agents and context management, not planning.

## The benchmark

**Corpus.** 16 fictional companies in 3 sectors (6 Healthcare, 5 Energy, 5 Logistics). Each has a
long markdown annual report (about 1,500 words) with the real facts in fixed places: a "Financial
highlights" table, the CEO line and the headcount sentence. The rest is filler with look-alike
numbers and the names of other executives (CFO, COO, CTO), so skimming or guessing fails.

**Tools** (identical for every agent): `list_documents`, `search_documents` (keyword),
`read_document` (full report) and `calculate` (safe arithmetic).

**Tasks.** Ten tasks in three groups:

| Group | Tasks | Needs |
|---|---|---|
| lookup | T01, T02 | one report |
| single-sector | T03, T04, T06 | 5-6 reports plus arithmetic |
| all-companies | T05, T07, T08, T09, T10 | all 16 reports, long-horizon planning |

**Scoring.** Every task lists required facts (a name, a number within a tolerance, or a ranking
order). Success means every fact is in the final answer. This is plain code, so scoring is exact,
free and repeatable.

**Metrics per run:** success, fraction of facts found, LLM calls, tool calls, input and output
tokens, peak prompt size (largest single prompt), latency and which tools were used. They come from
LangChain callbacks, which also see calls made inside sub-agents.

## Design decisions and reasons

| Decision | Reason |
|---|---|
| Synthetic corpus, computed answers | Answers are exact, so no LLM judge is needed. The model cannot know them from training, and anyone can regenerate the same data from the seed. |
| Explicit `StateGraph` for the baseline | It shows exactly what a plain agent is (model node, tool node, loop) and stays stable across library versions. It has no planning, no filesystem and no sub-agents, which makes it a clean control. |
| Same LLM, tools, prompt, step limit | A fair comparison changes one thing: the harness. |
| `calculate` tool | LLMs are unreliable at arithmetic. Without it, both agents would fail on maths instead of on harness differences. |
| Callbacks for metrics | Sub-agent LLM calls do not appear in the parent's message list, so counting messages would undercount deepagents. |
| Failures are recorded, not raised | One quota error or step-limit hit must not lose the rest of the run. Results are written after each task. |
| LLM as a config string | The assignment asks for a model-agnostic setup. |
| Tests use a scripted fake model | The agent loop, scoring, metrics and resume logic are tested without an API key. |

## Known limits (stated up front)

- The corpus is synthetic and its reports are short next to real filings. Harness benefits that
  appear only at very long contexts may show up less here. The report length is configurable
  (`AGENTBENCH_DOC_WORDS`) so this can be tested.
- Ten tasks and a few repeats give an indicative result, not a statistical proof. Results from one
  model do not transfer automatically to another.
- A "contains" check cannot detect extra wrong names in an answer. The count checks in T08 and T10
  partly cover this.

## Layout

```
src/agentbench/
  settings.py      config (env: AGENTBENCH_*)
  llm.py           model factory
  corpus.py        synthetic reports and ground truth
  tools.py         the four shared tools
  tasks.py         ten tasks with computed expected answers
  scoring.py       exact answer checking
  metrics.py       callback-based run metrics
  agents/          langgraph_agent.py (baseline), deepagents_agent.py (treatment)
  runner.py        run, score, save JSONL, resume
  report.py        results tables, paired comparison, tool-call traces
  cli.py           agentbench corpus | tasks | run | report
tests/             37 tests
```
