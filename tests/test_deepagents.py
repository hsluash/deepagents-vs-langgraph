import pytest
from langchain_core.messages import AIMessage

from agentbench.agents import AGENTS
from agentbench.prompts import SYSTEM_PROMPT
from agentbench.runner import run_task
from agentbench.tasks import build_tasks
from agentbench.tools import build_tools
from tests.conftest import looping_model, scripted

USAGE = {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}


def _tool_call(name: str, args: dict, call_id: str) -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": call_id}], usage_metadata=USAGE
    )


def test_deepagents_agent_exposes_harness_tools(corpus_dir):
    model = scripted(AIMessage(content="ok"))
    agent = AGENTS["deepagents"](model, build_tools(corpus_dir), SYSTEM_PROMPT)
    assert agent is not None


def test_deepagents_run_is_scored_and_counts_filesystem_tool(corpus_dir, companies):
    task = build_tasks(companies)[0]
    c = companies[3]
    model = scripted(
        _tool_call("write_file", {"file_path": "/notes.md", "content": "plan"}, "1"),
        _tool_call("read_document", {"doc_id": c.doc_id}, "2"),
        AIMessage(content=f"CEO: {c.ceo}. HQ: {c.hq}.", usage_metadata=USAGE),
    )
    agent = AGENTS["deepagents"](model, build_tools(corpus_dir), SYSTEM_PROMPT)
    result = run_task(agent, "deepagents", "fake", task, max_steps=10)
    assert result.error is None
    assert result.success
    assert result.metrics.tools_used.get("write_file") == 1
    assert result.metrics.tools_used.get("read_document") == 1


def test_subagent_calls_are_counted_in_metrics(corpus_dir, companies):
    """The parent delegates with the `task` tool; the sub-agent's own LLM and tool calls must
    still show up in the metrics, otherwise deepagents would look cheaper than it is."""
    task = build_tasks(companies)[0]
    c = companies[3]
    model = scripted(
        _tool_call(
            "task",
            {"description": "Find the CEO and HQ", "subagent_type": "general-purpose"},
            "1",
        ),
        _tool_call("read_document", {"doc_id": c.doc_id}, "2"),  # sub-agent
        AIMessage(content=f"{c.ceo}, {c.hq}", usage_metadata=USAGE),  # sub-agent answers
        AIMessage(content=f"CEO: {c.ceo}. HQ: {c.hq}.", usage_metadata=USAGE),  # parent answers
    )
    agent = AGENTS["deepagents"](model, build_tools(corpus_dir), SYSTEM_PROMPT)
    result = run_task(agent, "deepagents", "fake", task, max_steps=10)
    assert result.error is None, result.error
    assert result.success
    assert result.metrics.llm_calls == 4
    assert result.metrics.tools_used.get("task") == 1
    assert result.metrics.tools_used.get("read_document") == 1


def test_deepagents_exposes_write_todos(corpus_dir, companies):
    task = build_tasks(companies)[0]
    c = companies[3]
    model = scripted(
        _tool_call(
            "write_todos", {"todos": [{"content": "read report", "status": "in_progress"}]}, "1"
        ),
        _tool_call("read_document", {"doc_id": c.doc_id}, "2"),
        AIMessage(content=f"CEO: {c.ceo}. HQ: {c.hq}.", usage_metadata=USAGE),
    )
    agent = AGENTS["deepagents"](model, build_tools(corpus_dir), SYSTEM_PROMPT)
    result = run_task(agent, "deepagents", "fake", task, max_steps=10)
    assert result.error is None and result.success
    assert result.metrics.tools_used.get("write_todos") == 1


@pytest.mark.parametrize("agent_name", ["langgraph", "deepagents"])
def test_step_limit_counts_model_calls_equally(corpus_dir, companies, agent_name):
    """Both agents stop after exactly max_steps model calls. A graph-step limit would not do
    this: deepagents spends extra graph steps on its middleware nodes."""
    task = build_tasks(companies)[0]
    model = looping_model({"name": "list_documents", "args": {}})
    agent = AGENTS[agent_name](model, build_tools(corpus_dir), SYSTEM_PROMPT)
    result = run_task(agent, agent_name, "fake", task, max_steps=6)
    assert result.error == "step limit reached (6 model calls)"
    assert result.metrics.llm_calls == 6
    assert not result.infra_error
