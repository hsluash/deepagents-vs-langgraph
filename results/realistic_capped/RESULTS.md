# Results: plain LangGraph vs deepagents

Generated from the saved run files. Model(s): anthropic:claude-haiku-5-5. Averages are per run. Success means every required fact is in the answer.

> 4 run(s) ended in provider errors (quota, network) and are excluded.

## Overall (tasks both agents completed)
| Agent | Runs | Success | Facts found | LLM calls | Tool calls | Total tokens | Peak prompt (tokens) | Prompt read from cache | Est. cost per run ($) | Latency (s) | Errors |
|---|---|---|---|---|---|---|---|---|---|---|---|
| langgraph | 4 | 100% | 100% | 3.8 | 5.2 | 201,074 | 107,780 | 0% | 0.0926 | 9.5 | 0 |
| deepagents | 4 | 100% | 100% | 8.2 | 16.5 | 157,036 | 25,886 | 86% | 0.0051 | 16.3 | 0 |
| langgraph_capped | 4 | 100% | 100% | 6.8 | 12.5 | 255,808 | 53,584 | 0% | 0.0615 | 14.7 | 0 |

## Success by task group (passed / runs)
| Task group | langgraph | deepagents | langgraph_capped |
|---|---|---|---|
| lookup | 2/2 | 2/2 | 2/2 |
| single-sector | 2/2 | 2/2 | 2/2 |

## Per task (passed / mean LLM calls / mean tokens / mean peak prompt / mean cost)
| Task | langgraph (pass / calls / tokens / peak prompt / $) | deepagents (pass / calls / tokens / peak prompt / $) | langgraph_capped (pass / calls / tokens / peak prompt / $) |
|---|---|---|---|
| T01 | 2/2 / 3.0 / 39,572 / 36,645 / 0.0042 | 2/2 / 5.0 / 37,317 / 8,076 / 0.0012 | 2/2 / 4.0 / 21,484 / 9,703 / 0.0024 |
| T06 | 2/2 / 4.5 / 362,576 / 178,916 / 0.1809 | 2/2 / 11.5 / 276,756 / 43,696 / 0.0091 | 2/2 / 9.5 / 490,132 / 97,465 / 0.1207 |

## Tool use (total calls)
| Tool | langgraph | deepagents | langgraph_capped |
|---|---|---|---|
| calculate | 2 | 2 | 2 |
| grep | 0 | 36 | 0 |
| list_documents | 2 | 2 | 2 |
| read_document | 12 | 12 | 27 |
| read_file | 0 | 8 | 0 |
| search_documents | 5 | 6 | 19 |

## Where the cost gap comes from (mean per run)
Each column adds one pricing effect to the previous one, using the same recorded token counts.

| Agent | Flat price, no cache ($) | + long-prompt price tier ($) | + prompt caching = estimate ($) |
|---|---|---|---|
| langgraph | 0.0204 | 0.0926 | 0.0926 |
| deepagents | 0.0167 | 0.0167 | 0.0051 |
| langgraph_capped | 0.0262 | 0.0615 | 0.0615 |
| **langgraph / deepagents** | 1.2x | 5.6x | 18.0x |
| **langgraph / langgraph_capped** | 0.8x | 1.5x | 1.5x |

## Paired comparison: deepagents vs langgraph
Of 4 matched (task, repeat) pairs: both succeeded 4, only deepagents succeeded 0, only langgraph succeeded 0, neither 0.

## Paired comparison: langgraph_capped vs langgraph
Of 4 matched (task, repeat) pairs: both succeeded 4, only langgraph_capped succeeded 0, only langgraph succeeded 0, neither 0.

## Failures (all runs)
No failures.

## How to read this
- Few runs per task means small differences are noise. Look for large, consistent gaps.
- Token totals count every call, including sub-agent calls.
- Cost is an estimate from recorded per-call usage and the prices in settings. Each call is priced on its own prompt size, so calls above the long-prompt threshold pay the higher rate. Older runs without per-call usage show n/a.
- Latency includes any client-side rate limiting; compare it only if both agents ran under the same throttle.
