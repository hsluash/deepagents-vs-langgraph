# Agent harness comparison: plain LangGraph vs deepagents

[![CI](https://github.com/hsluash/deepagents-vs-langgraph/actions/workflows/ci.yml/badge.svg)](https://github.com/hsluash/deepagents-vs-langgraph/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**Question:** does the `deepagents` harness make an agent measurably better than a plain LangGraph
tool-calling agent on multi-document research tasks? And if so, where and why?

**Method:** both agents get the *same* model (Claude Haiku 5.5), the *same* tools, the *same*
system prompt and the same step limit. Only the harness differs. Answers are scored exactly by
code against a synthetic corpus with known facts. A third agent, a plain LangGraph loop with
basic context management (a paginated `read_document`), tests whether a simple hand-written fix
gets the same benefit.

## Summary

**Yes, the deepagents harness is measurably beneficial, through context management, once the
work involves realistically large documents.** Each report over about 80,000 characters is saved to
deepagents' virtual filesystem and searched with `grep` and `read_file`, instead of being carried
in every prompt as the plain LangGraph agent does. At the same 100% accuracy:

- **Context:** peak prompt **4× smaller on one sector (5 reports) and 17× smaller across all 16
  companies** (33k against 569k tokens).
- **Cost:** estimated **20× lower on T06 and 66× lower on T09**, helped by prompt caching (82-87% of deepagents'
  prompt tokens were read from cache). Averaged over T01 and T06 the gap is 18×; see
  [Where the cost gap comes from](#where-the-cost-gap-comes-from).
- **Headroom:** the plain agent needed a 569k-token prompt on the all-companies task. It only ran
  because Claude Haiku 5.5 has a 1M-token window; on a 128k or 200k model it would have failed
  outright. deepagents never exceeded 44k.

**Does a simple fix in plain LangGraph do the same?** Only partly. The plain agent is unmanaged:
its `read_document` returns a whole report, which stays in every later prompt. A third agent,
`langgraph_capped`, is the same loop with `read_document` returning 20,000-character pages. On
T06 it cut the plain agent's peak prompt by about 2× and its cost by about 1.5×, but deepagents
was still **13× cheaper** than the capped agent, with a 2× smaller peak prompt. The capped agent
paged through the reports and kept every page in its history, so it processed more tokens in
total than the unmanaged agent. Part of the remaining gap is prompt caching, which a plain agent
could also enable but did not here (see [Known limits](#known-limits)).

The benefit grows with the size of the work: none at 3,000 and 8,000 words per report, clear at
16,000. On small inputs the harness only adds overhead (about 10% more tokens), and Haiku 5.5 did
not use sub-agents or the planning tool.

| Task (16,000-word reports) | Agent | Passed | Peak prompt (tokens) | Est. cost per run | Latency |
|---|---|---|---|---|---|
| T06: one sector (Logistics), 5 reports | LangGraph | 2/2 | 178,916 | $0.181 | 13.4 s |
| | LangGraph, paginated reads | 2/2 | 97,465 | $0.121 | 23.2 s |
| | **deepagents** | 2/2 | **43,696** | **$0.009** | 26.2 s |
| T09: all 16 companies (one run each) | LangGraph | 1/1 | 568,865 | $0.577 | 43.9 s |
| | **deepagents** | 1/1 | **32,782** | **$0.009** | 29.2 s |

LangGraph's 569k-token prompt on T09 only worked because Haiku 5.5 has a 1M-token context window.
On a model with a 128k or 200k window, the same agent would have failed outright.

## The agents

```mermaid
flowchart LR
    subgraph LG["Plain LangGraph (control)"]
        direction TB
        Q1[Task] --> M1[Model]
        M1 -->|tool call| T1[Tools]
        T1 -->|full result, kept in every later prompt| M1
        M1 --> A1[Answer]
    end
    subgraph DA["deepagents (treatment)"]
        direction TB
        Q2[Task] --> M2[Model]
        M2 -->|tool call| T2[Tools]
        T2 -->|small result| M2
        T2 -->|"result over ~80k chars"| FS[(Virtual filesystem)]
        FS -->|preview + file path| M2
        M2 -->|grep / read_file| FS
        M2 -.->|task| SA[Sub-agent in a fresh context]
        M2 --> A2[Answer]
        PC[Prompt caching] -.- M2
    end
```

A third agent, **`langgraph_capped`** (basic context management), is the plain LangGraph loop
above with one change: `read_document` returns one page of up to 20,000 characters (about 5,000
tokens) and takes a `page` argument. Graph, model, prompt, other tools and step limit are the
same. It answers the question "would a developer's simple fix do the same job?"

| | Plain LangGraph (control) | deepagents (treatment) |
|---|---|---|
| Model, tools, prompt, step limit | identical | identical |
| Loop | explicit `StateGraph`: model, tools, repeat | `create_deep_agent` defaults |

The deepagents agent is `create_deep_agent(model, tools, system_prompt)` with one addition: in the
installed version (0.7.44) the planning tool (`write_todos`) is not enabled by default, so it is
added through LangChain's `TodoListMiddleware`. Everything else is library defaults.

### What the harness adds, and what the runs showed

Checked against the installed deepagents 0.7.44 code. A plain LangGraph agent has none of these
unless you write them yourself.

| Harness feature | What it does | Result |
|---|---|---|
| Eviction of large tool results | A result over about 20,000 tokens (about 80,000 characters) is saved to a file; only a short preview stays in the prompt | **Shown.** Peak prompt 4-17× smaller at 16,000 words, same accuracy. Mechanism also tested without an API in `tests/test_eviction.py` |
| Virtual filesystem | `ls`, `read_file`, `write_file`, `edit_file`, `delete`, `glob`, `grep` as working memory outside the prompt | **Shown.** Used to search the saved reports (36 `grep`, 8 `read_file` calls on T01 and T06) |
| Anthropic prompt caching | Marks the repeated part of the prompt as cacheable on Claude models | **Shown.** 82-87% of deepagents' prompt tokens were read from cache |
| Sub-agents (`task`) | Runs a piece of work in a fresh context; only its result comes back | **Not used.** Zero `task` calls, even with a prompt that invited delegation |
| Planning (`write_todos`) | A todo list the agent can keep and update | **Not used** in any run |
| Summarization | Compacts long histories near the context limit | **Not triggered.** It starts near the model's 1M-token window |
| Robustness helpers | Repairs dangling tool calls, handles refusals and unsupported content | Not benchmarked |
| Opt-in: human approval, file permissions, skills, memory files | Governance and reuse | Not used |

## Results

### Where the benefit starts

![Peak prompt size by report length for task T06](results/scaling.png)

Same task (T06, five Logistics reports), same model, longer reports. Up to 8,000 words per report the two
agents behave almost the same; deepagents is slightly larger because of its own instructions.
At 16,000 words each report crosses the eviction limit. LangGraph's prompt keeps growing (179k
tokens, past Haiku's 100k price step), while deepagents' drops to 44k. Full table:
[`results/SCALING.md`](results/SCALING.md).

### All experiments

| Experiment | Reports | Tasks | Accuracy | Peak prompt (LangGraph / deepagents) | Report |
|---|---|---|---|---|---|
| Main | 3,000 words | all 16 | 16/16 vs 16/16 | 81,819 / 87,178 (mean) | [`results/RESULTS.md`](results/RESULTS.md) |
| Probe | 4,000 words | T14 | pass vs pass | similar (289k / 310k total tokens) | [`results/long/RESULTS.md`](results/long/RESULTS.md) |
| Probe | 8,000 words | T06 | pass vs pass | 90,229 / 97,533 | [`results/huge/RESULTS.md`](results/huge/RESULTS.md) |
| Realistic size | 16,000 words | T01, T06 (×2) | 4/4 vs 4/4 | 107,780 / 25,886 (mean) | [`results/realistic/RESULTS.md`](results/realistic/RESULTS.md) |
| Basic context management | 16,000 words | T01, T06 (×2) | 4/4 (paginated LangGraph) | 53,584 (mean; LangGraph 107,780, deepagents 25,886) | [`results/realistic_capped/RESULTS.md`](results/realistic_capped/RESULTS.md) |
| Realistic, all companies | 16,000 words | T09 | 1/1 vs 1/1 | 568,865 / 32,782 | [`results/realistic_all/RESULTS.md`](results/realistic_all/RESULTS.md) |
| Delegation check | 3,000 words | T14 | deepagents pass | — / 113,035, no `task` calls | [`results/delegation/RESULTS.md`](results/delegation/RESULTS.md) |

### Where the cost gap comes from

The realistic-size cost gap is not one effect. `agentbench report` splits it into three steps
using the same recorded token counts (table in each `RESULTS.md`). At 16,000 words, T01 and T06:

| Step | langgraph / deepagents |
|---|---|
| Token volume only (flat price, no cache) | 1.2x |
| + long-prompt price tier (calls over 100K tokens cost 5x) | 5.6x |
| + prompt caching | 18.0x |

So most of the gap is a pricing effect of how large each prompt is, not of how many tokens were
processed. On a model without a price cliff the gap would likely be much smaller (not run).

The same split for the paginated LangGraph agent against deepagents, on T06:

| Step | langgraph_capped / deepagents |
|---|---|
| Token volume only (flat price, no cache) | 1.7x |
| + long-prompt price tier | 4.1x |
| + prompt caching | 13.3x |

Pagination kept most of the capped agent's calls under the 100K price step, but one of its two
T06 runs still peaked at 117,574 tokens. It also read more in total: 490k tokens per T06 run,
against 363k for the unmanaged agent and 277k for deepagents, because every page stays in the
history and is re-sent on each later call. On flat price it was the most expensive of the three
on T06.

### What the harness costs

- **More model calls.** deepagents searches the saved reports in small steps, so it made 8.2
  calls per run against LangGraph's 3.8 on the realistic tasks.
- **Latency varies.** On T06 deepagents was about twice as slow (26.2 s against 13.4 s), because
  it made many small search calls. On T09 it was faster (29.2 s against 43.9 s), because
  LangGraph's prompts were very large.
- **Overhead on small inputs.** On the main run deepagents used about 10% more tokens, because its
  own instructions add about 5,000 tokens to every call.

### Conclusion

**deepagents is beneficial where agent work is limited by context: many or large tool results.**
Its eviction, filesystem and prompt caching kept the model's working context nearly flat as the
work grew from one report to sixteen, while the plain agent's context grew with every report it
read. In practice that means one to two orders of magnitude lower cost on Haiku 5.5, and tasks
that stay within reach of smaller-window models where a plain loop would not fit.

**A basic hand-written fix does not close the gap.** Paginating `read_document` in plain
LangGraph recovered some of the context saving (peak prompt about 2× smaller) but little of the
cost saving (about 1.5×), because the pages still pile up in the history. What made the
difference was keeping large results *out of* the history (eviction to a filesystem, then
`grep` and `read_file`) plus prompt caching. A competent engineer could build those in LangGraph
too; this study shows that deepagents provides them by default, not that they cannot be built.

The benefit is specific, not universal. Accuracy tied in every experiment, because a strong
long-context model finds the facts with any of the agents. On small inputs the plain agent is
cheaper and simpler. Sub-agents and planning are available in the harness but this model did not
use them, so their value is not shown here.

### How the study developed

- The main run tied, and the tool counts showed why: deepagents never used its own tools. The
  question then became which conditions make them matter.
- The 4,000- and 8,000-word probes also tied. Their reports (about 24k and 48k characters) were
  still below the eviction limit, which is 20,000 *tokens* (about 80,000 characters), not
  characters.
- At 16,000 words (about 97,000 characters per report) eviction took effect, and the gap appeared.
- The question "would a plain agent with basic context management do the same?", led
  to the paginated `langgraph_capped` agent. It helped less than expected, which moved the
  conclusion from "context management helps" to "keeping results out of the history helps".
- `results/realistic_first/` holds the first T06 pair at 16,000 words, run before cache tokens
  were recorded. It shows the same pattern (179k against 43.5k tokens peak).
- `results/realistic/deepagents.jsonl` contains four runs that failed with `temperature is
  deprecated for this model`, from before the fix that stopped sending a temperature to Haiku
  5.5. The API rejected them before any tokens were used. The report excludes them and they were
  re-run.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
make install                  # pip install -e ".[dev,anthropic,plot]"
cp .env.example .env          # add ANTHROPIC_API_KEY
make test                     # 88 tests, no API key or network needed
make install-locked           # alternative: the exact versions the results were produced with
make corpus                   # generate the 16 reports (deterministic)
make tasks                    # print the 16 tasks and their expected answers
make run-langgraph            # plain LangGraph agent -> results/langgraph.jsonl
make run-deepagents           # deepagents agent -> results/deepagents.jsonl
make report                   # comparison tables -> results/RESULTS.md
```

**Fair comparison:** run both agents with the same model and the same `--repeats`. `report` warns
if the files mix models, and compares only tasks that both agents completed.

`--resume` skips runs already saved, so a run cut short by an API error can be continued. Runs that
failed with a provider error are retried; real agent failures are kept.

**Switching model provider:** the model is one config string, `AGENTBENCH_LLM_MODEL`, for example
`openai:gpt-4.1` after `pip install -e ".[openai]"` and setting `OPENAI_API_KEY`. No code changes.
For free API tiers, `AGENTBENCH_REQUESTS_PER_SECOND=0.15` throttles requests (compare latency only
between runs with the same throttle).

## The benchmark

**Corpus.** 16 fictional companies in 3 sectors (6 Healthcare, 5 Energy, 5 Logistics). Each has a
long markdown annual report (length set by `AGENTBENCH_DOC_WORDS`) with the real facts in fixed
places: a "Financial highlights" table, the CEO line and the headcount sentence. The rest is filler
with look-alike numbers and the names of other executives (CFO, COO, CTO), so skimming or guessing
fails. At 16,000 words the facts sit in the middle of the report, outside the preview deepagents
keeps, so it can only answer by searching the saved file.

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

## Reproducing the experiments

```bash
# Main run: 3,000-word reports (AGENTBENCH_DOC_WORDS=3000 in .env)
make corpus && make run-langgraph && make run-deepagents && make report

# Realistic size (same terminal for every command, so the corpus setting holds)
export AGENTBENCH_DOC_WORDS=16000 AGENTBENCH_CORPUS_DIR=data/corpus_realistic
agentbench corpus
agentbench run --agent deepagents --task T01 --task T06 --repeats 2 --out results/realistic/deepagents.jsonl --resume
agentbench run --agent langgraph  --task T01 --task T06 --repeats 2 --out results/realistic/langgraph.jsonl --resume
agentbench report results/realistic/*.jsonl --out results/realistic/RESULTS.md

# Engineered baseline: the plain loop with a paginated read_document (about 20,000 characters
# per call). Same tasks and repeats as above; this is the control for "would a simple output
# cap do the same job?". Cost of these four runs: about $0.25 (the two T06
# runs cost $0.04 and $0.20; the second crossed the 100K-token price step).
agentbench run --agent langgraph_capped --task T01 --task T06 --repeats 2 --out results/realistic_capped/langgraph_capped.jsonl --resume
agentbench report results/realistic/*.jsonl results/realistic_capped/*.jsonl --out results/realistic_capped/RESULTS.md

# Realistic size, all companies
agentbench run --agent deepagents --task T09 --out results/realistic_all/deepagents.jsonl
agentbench run --agent langgraph  --task T09 --out results/realistic_all/langgraph.jsonl
agentbench report results/realistic_all/*.jsonl --out results/realistic_all/RESULTS.md

# Scaling view for one task across report lengths (table, plus a chart with the plot extra)
agentbench scaling --task T06 \
  --point 3000=results/langgraph.jsonl --point 3000=results/deepagents.jsonl \
  --point 8000=results/huge/langgraph.jsonl --point 8000=results/huge/deepagents.jsonl \
  --point 16000=results/realistic/langgraph.jsonl --point 16000=results/realistic/deepagents.jsonl \
  --out results/SCALING.md --plot results/scaling.png
```

**Delegation check.** `AGENTBENCH_DELEGATION_HINT=true` adds one line to the shared system prompt
inviting the agent to delegate independent parts (see `prompts.py`). Both agents would get the
same prompt, but only deepagents has a tool that can act on it. Results go to their own folder, so
they never mix with runs that used the default prompt.

## Design decisions and reasons

| Decision | Reason |
|---|---|
| Synthetic corpus, computed answers | Answers are exact, so no LLM judge is needed. The model cannot know them from training, and anyone can regenerate the same data from the seed. |
| Explicit `StateGraph` for the baseline | It shows exactly what a plain agent is (model node, tool node, loop) and stays stable across library versions. It has no planning, no filesystem and no sub-agents, which makes it a clean control. |
| Same LLM, tools, prompt, step limit | A fair comparison changes one thing: the harness. The step limit counts model calls (40 by default, sub-agent calls included), not graph steps, because deepagents' middleware adds graph steps per call. |
| Report length as a setting | The harness features only switch on above certain sizes, so length is the variable that shows where the benefit starts. |
| Peak prompt and per-call cost as metrics | Accuracy tied everywhere. Context size and cost are where the harness differs, and Haiku 5.5 prices each call by its prompt size. |
| `calculate` tool | LLMs are unreliable at arithmetic. Without it, both agents would fail on maths instead of on harness differences. |
| Callbacks for metrics | Sub-agent LLM calls do not appear in the parent's message list, so counting messages would undercount deepagents. |
| Failures are recorded, not raised | One quota error or step-limit hit must not lose the rest of the run. Results are written after each task. |
| LLM as a config string | The setup stays model-agnostic. |
| Tests use a scripted fake model | The agent loop, scoring, metrics, eviction and resume logic are tested without an API key. |

## Known limits

- The main baseline is unmanaged by design (full reports returned into the prompt). The
  `langgraph_capped` agent tests one basic fix, pagination. Other techniques a LangGraph
  developer could add (summarisation, an external store or filesystem with search, selective
  retrieval) were not tested, so the study does not show that deepagents beats a well-engineered
  LangGraph agent, only that it beats an unmanaged one and a paginated one on cost and context size
  (accuracy tied).
- Prompt caching is a confound. deepagents enables it by default (82-87% of its prompt tokens
  were read from cache); neither LangGraph agent used it, though a plain agent could. In the
  T06 split above caching accounts for about 3× of the 13× gap between the capped agent and
  deepagents; the rest comes from smaller prompts.
- The capped runs were made after T06 gained its per-company wording, so they saw a slightly
  different T06 prompt from the other two agents. All three agents listed every company in
  their answers, so the extra instruction is unlikely to change how much they read, but the
  prompts are not identical.
- The all-companies result (T09) is a single run per agent. Treat it as an illustration.
- One model (Claude Haiku 5.5). A model with a smaller context window would likely make the plain
  agent fail on the larger tasks, but that was not run.
- Few runs per task (one or two at realistic size). The gaps are large and consistent, but this is
  an indicative result, not a statistical proof. Haiku 5.5 does not accept a temperature setting,
  so runs are not deterministic.
- The corpus is synthetic. Real annual reports (10-K filings) often run past 300,000 characters,
  so even the 16,000-word setting is modest.
- Cost is an estimate from recorded token counts and the configured prices, not a bill. The main
  run was made before per-call usage was recorded, so its cost shows as n/a.
- A "contains" check cannot detect extra wrong names in an answer. The count checks in T08, T10
  and T15 are weak too: they pass if the right number appears anywhere in the answer (for
  example in a numbered list). Every task also checks the names, so a wrong list still fails.
- T06 now asks for a per-company list and checks every headcount as well as the total, so a
  right total from wrong parts fails. The saved runs used the earlier total-only wording. Their
  answers were re-scored offline with `agentbench rescore` and all still pass, because every
  answer listed the companies anyway.
- Errors are classified (`errors.py`) as provider, step limit, context overflow or agent. Only
  provider errors (quota, network, auth, a rejected request) are excluded and retried; the rest
  count as failures, so a crash in an agent's own code cannot hide. Older result lines carry no
  stored kind and are classified from their error text. Every excluded run in `results/` is a
  rejected `temperature` request.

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
  agents/          langgraph_agent.py (baseline), deepagents_agent.py (treatment),
                   langgraph_capped.py (baseline with a paginated read_document)
  runner.py        run, score, save JSONL, resume
  errors.py        classify errors: provider / step_limit / context_overflow / agent
  rescore.py       re-score saved answers against the current checks, no model calls
  report.py        results tables, paired comparison, cost breakdown, tool-call traces
  cli.py           agentbench corpus | tasks | run | report | scaling | rescore
tests/             88 tests (CI runs them on Python 3.11 and 3.12, plus once from the lock file)
requirements.lock  exact versions behind the published results (deepagents 0.7.44)
.github/workflows/ CI: lint, format check, tests
results/           raw runs (.jsonl) and generated reports, one folder per experiment
LICENSE            MIT
```
