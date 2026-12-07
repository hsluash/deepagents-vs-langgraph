# Results: plain LangGraph vs deepagents

Generated from the saved run files. Model(s): anthropic:claude-haiku-5-5. Averages are per run. Success means every required fact is in the answer.

## Overall (tasks both agents completed)
| Agent | Runs | Success | Facts found | LLM calls | Tool calls | Total tokens | Peak prompt (tokens) | Prompt read from cache | Est. cost per run ($) | Latency (s) | Errors |
|---|---|---|---|---|---|---|---|---|---|---|---|
| langgraph | 1 | 100% | 100% | 4.0 | 29.0 | 1,142,282 | 568,865 | 0% | 0.5765 | 43.9 | 0 |
| deepagents | 1 | 100% | 100% | 10.0 | 33.0 | 186,043 | 32,782 | 82% | 0.0087 | 29.2 | 0 |

## Success by task group (passed / runs)
| Task group | langgraph | deepagents |
|---|---|---|
| all-companies | 1/1 | 1/1 |

## Per task (passed / mean LLM calls / mean tokens / mean peak prompt / mean cost)
| Task | langgraph (pass / calls / tokens / peak prompt / $) | deepagents (pass / calls / tokens / peak prompt / $) |
|---|---|---|
| T09 | 1/1 / 4.0 / 1,142,282 / 568,865 / 0.5765 | 1/1 / 10.0 / 186,043 / 32,782 / 0.0087 |

## Tool use (total calls)
| Tool | langgraph | deepagents |
|---|---|---|
| calculate | 12 | 6 |
| grep | 0 | 5 |
| list_documents | 1 | 1 |
| read_document | 16 | 16 |
| read_file | 0 | 2 |
| search_documents | 0 | 3 |

## Where the cost gap comes from (mean per run)
Each column adds one pricing effect to the previous one, using the same recorded token counts.

| Agent | Flat price, no cache ($) | + long-prompt price tier ($) | + prompt caching = estimate ($) |
|---|---|---|---|
| langgraph | 0.1159 | 0.5765 | 0.5765 |
| deepagents | 0.0211 | 0.0211 | 0.0087 |
| **langgraph / deepagents** | 5.5x | 27.3x | 66.4x |

## Paired comparison: deepagents vs langgraph
Of 1 matched (task, repeat) pairs: both succeeded 1, only deepagents succeeded 0, only langgraph succeeded 0, neither 0.

## Example tool-call traces (T09, repeat 0)
- **langgraph** (pass, 4 LLM calls): list_documents -> read_document x16 -> calculate x12
- **deepagents** (pass, 10 LLM calls): list_documents -> search_documents x3 -> read_document x6 -> grep -> read_file x2 -> grep x2 -> read_document x10 -> grep x2 -> calculate x6

## Failures (all runs)
No failures.

## How to read this
- Few runs per task means small differences are noise. Look for large, consistent gaps.
- Token totals count every call, including sub-agent calls.
- Cost is an estimate from recorded per-call usage and the prices in settings. Each call is priced on its own prompt size, so calls above the long-prompt threshold pay the higher rate. Older runs without per-call usage show n/a.
- Latency includes any client-side rate limiting; compare it only if both agents ran under the same throttle.
