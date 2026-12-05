# Results: plain LangGraph vs deepagents

Generated from the saved run files. Model(s): anthropic:claude-haiku-5-5. Averages are per run. Success means every required fact is in the answer.

## Overall (tasks both agents completed)
| Agent | Runs | Success | Facts found | LLM calls | Tool calls | Total tokens | Peak prompt (tokens) | Prompt read from cache | Est. cost per run ($) | Latency (s) | Errors |
|---|---|---|---|---|---|---|---|---|---|---|---|
| langgraph | 1 | 100% | 100% | 5.0 | 8.0 | 185,941 | 90,229 | n/a | n/a | 11.3 | 0 |
| deepagents | 1 | 100% | 100% | 4.0 | 9.0 | 208,078 | 97,533 | n/a | n/a | 8.5 | 0 |

## Success by task group (passed / runs)
| Task group | langgraph | deepagents |
|---|---|---|
| single-sector | 1/1 | 1/1 |

## Per task (passed / mean LLM calls / mean tokens / mean peak prompt / mean cost)
| Task | langgraph (pass / calls / tokens / peak prompt / $) | deepagents (pass / calls / tokens / peak prompt / $) |
|---|---|---|
| T06 | 1/1 / 5.0 / 185,941 / 90,229 / n/a | 1/1 / 4.0 / 208,078 / 97,533 / n/a |

## Tool use (total calls)
| Tool | langgraph | deepagents |
|---|---|---|
| calculate | 1 | 1 |
| list_documents | 1 | 1 |
| read_document | 5 | 5 |
| search_documents | 1 | 2 |

## Paired comparison: deepagents vs langgraph
Of 1 matched (task, repeat) pairs: both succeeded 1, only deepagents succeeded 0, only langgraph succeeded 0, neither 0.

## Example tool-call traces (T06, repeat 0)
- **langgraph** (pass, 5 LLM calls): list_documents -> search_documents -> read_document x5 -> calculate
- **deepagents** (pass, 4 LLM calls): list_documents -> search_documents -> read_document x5 -> search_documents -> calculate

## Failures (all runs)
No failures.

## How to read this
- Few runs per task means small differences are noise. Look for large, consistent gaps.
- Token totals count every call, including sub-agent calls.
- Cost is an estimate from recorded per-call usage and the prices in settings. Each call is priced on its own prompt size, so calls above the long-prompt threshold pay the higher rate. Older runs without per-call usage show n/a.
- Latency includes any client-side rate limiting; compare it only if both agents ran under the same throttle.
