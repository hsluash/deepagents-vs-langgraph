"""Treatment: the same task run with the deepagents harness.

deepagents wraps a LangGraph agent with built-in capabilities (deepagents 0.7.44, checked
against the installed package):
- a virtual filesystem held in agent state (`ls`, `read_file`, `write_file`, `edit_file`,
  `delete`, `glob`, `grep`), so notes and large results can live outside the prompt;
- eviction: a tool result over about 20,000 tokens is saved to that filesystem and only a short
  preview stays in the prompt;
- sub-agents (`task` tool): a piece of work runs in a fresh context and returns a short result;
- summarization of long histories near the model's context limit;
- prompt caching on Anthropic models, and repair of dangling tool calls;
- a planning tool (`write_todos`), added here through `TodoListMiddleware` because 0.7.44 does
  not enable it by default.
The `execute` (shell) tool is not offered: it needs a sandbox backend, and the default backend
is in-memory state.

We pass exactly the same model, tools and system prompt as the baseline. deepagents adds its
own instructions for these capabilities after our prompt. Nothing else is customised, so the
measured difference is the harness itself.
"""

from collections.abc import Sequence

from deepagents import create_deep_agent
from langchain.agents.middleware import TodoListMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.graph.state import CompiledStateGraph


def build_deepagents_agent(
    model: BaseChatModel, tools: Sequence[BaseTool], system_prompt: str
) -> CompiledStateGraph:
    """deepagents defaults plus the `write_todos` planning tool (LangChain's
    `TodoListMiddleware`), which 0.7.44 does not enable by default."""
    return create_deep_agent(
        model=model,
        tools=list(tools),
        system_prompt=system_prompt,
        middleware=[TodoListMiddleware()],
    )
