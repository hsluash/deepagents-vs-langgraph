# Results: plain LangGraph vs deepagents

Generated from the saved run files. Model(s): anthropic:claude-haiku-5-5. Averages are per run. Success means every required fact is in the answer.

## Overall (tasks both agents completed)
| Agent | Runs | Success | Facts found | LLM calls | Tool calls | Total tokens | Peak prompt (tokens) | Prompt read from cache | Est. cost per run ($) | Latency (s) | Errors |
|---|---|---|---|---|---|---|---|---|---|---|---|
| deepagents | 1 | 100% | 100% | 5.0 | 23.0 | 300,828 | 113,035 | 62% | 0.0553 | 17.6 | 0 |

## Success by task group (passed / runs)
| Task group | deepagents |
|---|---|
| planning | 1/1 |

## Per task (passed / mean LLM calls / mean tokens / mean peak prompt / mean cost)
| Task | deepagents (pass / calls / tokens / peak prompt / $) |
|---|---|
| T14 | 1/1 / 5.0 / 300,828 / 113,035 / 0.0553 |

## Tool use (total calls)
| Tool | deepagents |
|---|---|
| calculate | 6 |
| list_documents | 1 |
| read_document | 16 |

## Where the cost gap comes from (mean per run)
Each column adds one pricing effect to the previous one, using the same recorded token counts.

| Agent | Flat price, no cache ($) | + long-prompt price tier ($) | + prompt caching = estimate ($) |
|---|---|---|---|
| deepagents | 0.0314 | 0.1252 | 0.0553 |

## Example tool-call traces (T14, repeat 0)
- **deepagents** (pass, 5 LLM calls): list_documents -> read_document x16 -> calculate x6

## Failures (all runs)
No failures.

## How to read this
- Few runs per task means small differences are noise. Look for large, consistent gaps.
- Token totals count every call, including sub-agent calls.
- Cost is an estimate from recorded per-call usage and the prices in settings. Each call is priced on its own prompt size, so calls above the long-prompt threshold pay the higher rate. Older runs without per-call usage show n/a.
- Latency includes any client-side rate limiting; compare it only if both agents ran under the same throttle.
