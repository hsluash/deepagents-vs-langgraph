# Results: plain LangGraph vs deepagents

Generated from the saved run files. Model(s): anthropic:claude-haiku-5-5. Averages are per run. Success means every required fact is in the answer.

## Overall (tasks both agents completed)
| Agent | Runs | Success | Facts found | LLM calls | Tool calls | Total tokens | Peak prompt (tokens) | Prompt read from cache | Est. cost per run ($) | Latency (s) | Errors |
|---|---|---|---|---|---|---|---|---|---|---|---|
| langgraph | 16 | 100% | 100% | 3.9 | 18.6 | 158,453 | 81,819 | n/a | n/a | 11.8 | 0 |
| deepagents | 16 | 100% | 100% | 3.8 | 17.8 | 174,703 | 87,178 | n/a | n/a | 10.4 | 0 |

## Success by task group (passed / runs)
| Task group | langgraph | deepagents |
|---|---|---|
| all-companies | 5/5 | 5/5 |
| breadth | 3/3 | 3/3 |
| lookup | 2/2 | 2/2 |
| planning | 3/3 | 3/3 |
| single-sector | 3/3 | 3/3 |

## Per task (passed / mean LLM calls / mean tokens / mean peak prompt / mean cost)
| Task | langgraph (pass / calls / tokens / peak prompt / $) | deepagents (pass / calls / tokens / peak prompt / $) |
|---|---|---|
| T01 | 1/1 / 3.0 / 10,519 / 7,816 / n/a | 1/1 / 3.0 / 26,910 / 13,251 / n/a |
| T02 | 1/1 / 4.0 / 18,402 / 7,905 / n/a | 1/1 / 4.0 / 40,085 / 13,340 / n/a |
| T03 | 1/1 / 3.0 / 39,625 / 36,146 / n/a | 1/1 / 3.0 / 55,340 / 40,499 / n/a |
| T04 | 1/1 / 5.0 / 89,675 / 41,979 / n/a | 1/1 / 5.0 / 157,533 / 48,574 / n/a |
| T05 | 1/1 / 5.0 / 324,932 / 107,251 / n/a | 1/1 / 4.0 / 239,281 / 112,335 / n/a |
| T06 | 1/1 / 4.0 / 77,077 / 36,591 / n/a | 1/1 / 4.0 / 98,884 / 42,075 / n/a |
| T07 | 1/1 / 4.0 / 216,889 / 106,516 / n/a | 1/1 / 4.0 / 238,675 / 111,937 / n/a |
| T08 | 1/1 / 3.0 / 110,110 / 105,871 / n/a | 1/1 / 4.0 / 238,952 / 112,231 / n/a |
| T09 | 1/1 / 4.0 / 219,272 / 107,662 / n/a | 1/1 / 4.0 / 240,242 / 112,741 / n/a |
| T10 | 1/1 / 3.0 / 110,550 / 105,854 / n/a | 1/1 / 3.0 / 126,518 / 111,337 / n/a |
| T11 | 1/1 / 3.0 / 111,372 / 105,883 / n/a | 1/1 / 3.0 / 127,517 / 111,322 / n/a |
| T12 | 1/1 / 4.0 / 220,168 / 107,980 / n/a | 1/1 / 4.0 / 240,706 / 112,919 / n/a |
| T13 | 1/1 / 4.0 / 219,421 / 107,763 / n/a | 1/1 / 4.0 / 241,543 / 113,234 / n/a |
| T14 | 1/1 / 4.0 / 219,100 / 107,653 / n/a | 1/1 / 4.0 / 240,967 / 113,186 / n/a |
| T15 | 1/1 / 4.0 / 219,212 / 107,528 / n/a | 1/1 / 4.0 / 240,355 / 112,752 / n/a |
| T16 | 1/1 / 5.0 / 328,923 / 108,705 / n/a | 1/1 / 4.0 / 241,737 / 113,113 / n/a |

## Tool use (total calls)
| Tool | langgraph | deepagents |
|---|---|---|
| calculate | 84 | 71 |
| list_documents | 14 | 14 |
| read_document | 194 | 194 |
| search_documents | 6 | 6 |

## Paired comparison: deepagents vs langgraph
Of 16 matched (task, repeat) pairs: both succeeded 16, only deepagents succeeded 0, only langgraph succeeded 0, neither 0.

## Example tool-call traces (T09, repeat 0)
- **langgraph** (pass, 4 LLM calls): list_documents -> read_document x16 -> calculate x10
- **deepagents** (pass, 4 LLM calls): list_documents -> read_document x16 -> calculate x7

## Failures (all runs)
No failures.

## How to read this
- Few runs per task means small differences are noise. Look for large, consistent gaps.
- Token totals count every call, including sub-agent calls.
- Cost is an estimate from recorded per-call usage and the prices in settings. Each call is priced on its own prompt size, so calls above the long-prompt threshold pay the higher rate. Older runs without per-call usage show n/a.
- Latency includes any client-side rate limiting; compare it only if both agents ran under the same throttle.
