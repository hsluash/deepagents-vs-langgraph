"""Agent registry. Every builder has the same signature, so the runner treats them identically."""

from collections.abc import Callable, Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool

from agentbench.agents.deepagents_agent import build_deepagents_agent
from agentbench.agents.langgraph_agent import build_langgraph_agent

AgentBuilder = Callable[[BaseChatModel, Sequence[BaseTool], str], Runnable]

AGENTS: dict[str, AgentBuilder] = {
    "langgraph": build_langgraph_agent,
    "deepagents": build_deepagents_agent,
}
