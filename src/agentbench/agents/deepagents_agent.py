"""Treatment: the same task run with the deepagents harness.

deepagents wraps a LangGraph agent with built-in capabilities that are on by default
(deepagents 0.7.x, checked against the installed package):
- a virtual filesystem (`ls`, `read_file`, `write_file`, `edit_file`, `glob`, `grep`) held in
  agent state, so notes and large results can live outside the model's context window,
- sub-agents (`task` tool): a piece of work runs in a fresh context and returns a short result,
- context management: summarization of long histories and eviction of very large tool results,
- an `execute` tool, which only works on sandbox backends and just returns an error here.
- a planning tool (`write_todos`), added via `TodoListMiddleware` because 0.7.44 does not enable
  it by default.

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
    """deepagents with its planning tool enabled.

    deepagents 0.7.x does not ship `write_todos` by default, so it is added through LangChain's
    `TodoListMiddleware`, the same planning component deepagents is documented to use.
    """
    return create_deep_agent(
        model=model,
        tools=list(tools),
        system_prompt=system_prompt,
        middleware=[TodoListMiddleware()],
    )
