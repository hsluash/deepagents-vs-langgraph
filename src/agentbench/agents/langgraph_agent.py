"""Baseline: a plain LangGraph tool-calling agent, written out explicitly.

The graph is the classic loop:  START -> agent -> (tool calls?) -> tools -> agent -> ... -> END

It deliberately has NO planning tool, NO virtual filesystem, NO sub-agents, NO eviction of large
tool results and NO prompt caching. Those are the things the deepagents harness adds, so this is
the control group of the experiment. Every tool result stays in the message history.
"""

from collections.abc import Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition


def build_langgraph_agent(
    model: BaseChatModel, tools: Sequence[BaseTool], system_prompt: str
) -> CompiledStateGraph:
    llm_with_tools = model.bind_tools(list(tools))

    def call_model(state: MessagesState) -> dict:
        response = llm_with_tools.invoke([SystemMessage(system_prompt), *state["messages"]])
        return {"messages": [response]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", call_model)
    graph.add_node("tools", ToolNode(list(tools)))
    graph.add_edge(START, "agent")
    # tools_condition routes to "tools" when the last message has tool calls, otherwise END.
    graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile()
