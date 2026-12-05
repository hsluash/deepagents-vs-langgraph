# Agent harness comparison: plain LangGraph vs deepagents

**Question:** does the `deepagents` harness (virtual filesystem, eviction of large tool results,
sub-agents, planning, summarization, prompt caching) make an agent measurably better than a plain
LangGraph tool-calling agent on long, multi-document tasks? And if so, where?

**Method:** both agents get the *same* LLM, the *same* tools, the *same* system prompt and the same
step limit. Only the harness differs. Both run on the same 16 tasks with exact, computed answers,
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
make install                  # pip install -e ".[dev,anthropic,plot]"
cp .env.example .env          # add ANTHROPIC_API_KEY
make test                     # 58 tests, no API key or network needed
make corpus                   # generate the 16 reports (deterministic)
make tasks                    # print the 16 tasks and their expected answers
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

The deepagents agent is `create_deep_agent(model, tools, system_prompt)` with one addition: in the
installed version (0.7.44) the planning tool (`write_todos`) is not enabled by default, so it is
added through LangChain's `TodoListMiddleware`. Everything else is library defaults.

### What the harness adds, and what this repo tests

Checked against the installed deepagents 0.7.44 code. A plain LangGraph agent has none of these
unless you write them yourself.

| Harness feature | What it does | How it is tested here |
|---|---|---|
| Virtual filesystem | `ls`, `read_file`, `write_file`, `edit_file`, `glob`, `grep` as working memory outside the prompt | Realistic-size runs; tool-use table shows whether it was used |
| Eviction of large tool results | A result over about 20,000 tokens (about 80,000 characters) is saved to a file; only a short preview stays in the prompt | Realistic-size runs and the scaling view; `tests/test_eviction.py` checks the mechanism without an API |
| Anthropic prompt caching | Marks the repeated part of the prompt as cacheable on Claude models | Cached tokens and estimated cost are recorded per call and shown in the report |
| Sub-agents (`task`) | Runs a piece of work in a fresh context; only its result comes back | Optional delegation run (`AGENTBENCH_DELEGATION_HINT=true`) |
| Planning (`write_todos`) | A todo list the agent can keep and update | Available on every deepagents run; the tool-use table shows whether the model used it |
| Summarization | Compacts long histories near the context limit and saves the removed part | Not triggered: it starts near the model's 1M-token window. Covered by the smaller-window projection in the scaling view |
| Robustness helpers | Repairs dangling tool calls, handles refusals and unsupported content | Not benchmarked |
| Opt-in: human approval, file permissions, skills, memory files | Governance and reuse | Not used |

## The benchmark

**Corpus.** 16 fictional companies in 3 sectors (6 Healthcare, 5 Energy, 5 Logistics). Each has a
long markdown annual report (length set by `AGENTBENCH_DOC_WORDS`; the main run used 3,000
words, about 17,500 characters) with the real facts in fixed places: a "Financial
highlights" table, the CEO line and the headcount sentence. The rest is filler with look-alike
numbers and the names of other executives (CFO, COO, CTO), so skimming or guessing fails.

**Tools** (identical for every agent): `list_documents`, `search_documents` (keyword),
`read_document` (full report) and `calculate` (safe arithmetic).

**Tasks.** Sixteen tasks in five groups:

| Group | Tasks | Needs |
|---|---|---|
| lookup | T01, T02 | one report |
| single-sector | T03, T04, T06 | 5-6 reports plus arithmetic |
| all-companies | T05, T07, T08, T09, T10 | all 16 reports, long-horizon planning |
| planning | T14, T15, T16 | dependent steps: the answer to step 1 decides step 2 (find the top sector, then its weakest company, then its details), filters with conditions, per-sector picks followed by detail lookups |
| breadth | T11, T12, T13 | many independent parts (80-fact profile table, per-sector briefings, 16-company ranking). Natural to split across sub-agents |

**Scoring.** Every task lists required facts (a name, a number within a tolerance, or a ranking
order). Success means every fact is in the final answer. This is plain code, so scoring is exact,
free and repeatable.

**Metrics per run:** success, fraction of facts found, LLM calls, tool calls, input and output
tokens, peak prompt size (largest single prompt), prompt-cache reads and writes, latency and which
tools were used. They come from LangChain callbacks, which also see calls made inside sub-agents.
Token usage is also saved per call, so the report can estimate cost call by call. This matters on
Claude Haiku 5.5, which bills a whole call at five times the rate when its prompt is over 100,000
tokens. Prices are settings (`AGENTBENCH_PRICE_*`), not code.

## Experiments

| Run | Reports | Tasks | Purpose |
|---|---|---|---|
| Main | 3,000 words | all 16 | Broad comparison across task types |
| Realistic size | 16,000 words (about 97,000 characters, above the eviction limit) | T01, T06 | The case the harness is built for: tool results too large to keep in the prompt |
| Scaling | 3,000, 8,000, 16,000 words | T06 | How peak prompt and cost grow with report length |
| Delegation (optional) | 8,000 words | T14 | Whether sub-agents keep the main agent's context small |

```bash
# Realistic size (same terminal for every command, so the corpus setting holds)
export AGENTBENCH_DOC_WORDS=16000 AGENTBENCH_CORPUS_DIR=data/corpus_realistic
agentbench corpus
agentbench run --agent deepagents --task T01 --task T06 --repeats 2 --out results/realistic/deepagents.jsonl --resume
agentbench run --agent langgraph  --task T01 --task T06 --repeats 2 --out results/realistic/langgraph.jsonl --resume
agentbench report results/realistic/*.jsonl --out results/realistic/RESULTS.md

# Scaling view for one task across report lengths (table, plus a chart with the plot extra)
agentbench scaling --task T06 \
  --point 3000=results/langgraph.jsonl --point 3000=results/deepagents.jsonl \
  --point 8000=results/huge/langgraph.jsonl --point 8000=results/huge/deepagents.jsonl \
  --point 16000=results/realistic/langgraph.jsonl --point 16000=results/realistic/deepagents.jsonl \
  --out results/SCALING.md --plot results/scaling.png
```

The delegation run adds one line to the shared system prompt (see `prompts.py`). Both agents
would get it, but only deepagents has a tool that can act on it, so only deepagents is run.
Results go to their own folder so they never mix with runs that used the default prompt.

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

- The corpus is synthetic. Real annual reports (10-K filings) often run past 300,000 characters,
  so even the 16,000-word setting is modest. The report length is configurable
  (`AGENTBENCH_DOC_WORDS`).
- Claude Haiku 5.5 does not accept a temperature setting, so runs are not deterministic. Repeats
  are used to show consistency.
- Cost is an estimate from recorded token counts and the configured prices, not a bill.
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
  tasks.py         sixteen tasks with computed expected answers
  scoring.py       exact answer checking
  metrics.py       callback-based run metrics (per-call usage, cache tokens)
  pricing.py       cost estimate per call, from configured prices
  scaling.py       one task across report lengths: table and chart
  agents/          langgraph_agent.py (baseline), deepagents_agent.py (treatment)
  runner.py        run, score, save JSONL, resume
  report.py        results tables, paired comparison, tool-call traces
  cli.py           agentbench corpus | tasks | run | report | scaling
tests/             58 tests
```
