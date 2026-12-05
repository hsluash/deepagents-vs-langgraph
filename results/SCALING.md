# Scaling: T06 at different report lengths

Same task, same model, longer reports. Peak prompt is the largest prompt sent in one call (averaged over runs). A window column says whether every run's peak would fit a model with that context window.

| Words per report | Agent | Runs | Passed | Mean peak prompt (tokens) | Total tokens | Est. cost per run ($) | Fits 128k window | Fits 200k window |
|---|---|---|---|---|---|---|---|---|
| 3,000 | langgraph | 1 | 1/1 | 36,591 | 77,077 | n/a | yes | yes |
| 3,000 | deepagents | 1 | 1/1 | 42,075 | 98,884 | n/a | yes | yes |
| 8,000 | langgraph | 1 | 1/1 | 90,229 | 185,941 | n/a | yes | yes |
| 8,000 | deepagents | 1 | 1/1 | 97,533 | 208,078 | n/a | yes | yes |
| 16,000 | langgraph | 2 | 2/2 | 178,916 | 362,576 | 0.1809 | **no** | yes |
| 16,000 | deepagents | 2 | 2/2 | 43,696 | 276,756 | 0.0091 | yes | yes |

![Peak prompt by report length](scaling.png)
