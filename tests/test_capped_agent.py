from langchain_core.messages import AIMessage

from agentbench.agents import AGENTS
from agentbench.agents.langgraph_capped import PAGE_CHARS, cap_read_document, paginate
from agentbench.prompts import SYSTEM_PROMPT
from agentbench.runner import run_task
from agentbench.tasks import build_tasks
from agentbench.tools import build_tools
from tests.conftest import scripted


def test_paginate_splits_and_labels_pages():
    text = "a" * 45
    first = paginate(text, 1, "doc", page_chars=20)
    assert first.startswith("[doc: page 1 of 3]\n") and first.endswith("a" * 20)
    assert paginate(text, 3, "doc", page_chars=20).endswith("a" * 5)
    assert "does not exist" in paginate(text, 4, "doc", page_chars=20)
    assert "does not exist" in paginate(text, 0, "doc", page_chars=20)


def test_capped_read_returns_a_bounded_page_and_keeps_other_tools(corpus_dir, companies):
    tools = build_tools(corpus_dir)
    capped = {t.name: t for t in cap_read_document(tools)}
    assert set(capped) == {t.name for t in tools}
    full = next(t for t in tools if t.name == "read_document").invoke(
        {"doc_id": companies[0].doc_id}
    )
    page = capped["read_document"].invoke({"doc_id": companies[0].doc_id})
    assert len(page) <= PAGE_CHARS + 100 and len(page) <= len(full) + 100
    assert [t for t in tools if t.name != "read_document"] == [
        t for t in cap_read_document(tools) if t.name != "read_document"
    ]
    assert "Unknown doc_id" in capped["read_document"].invoke({"doc_id": "nope"})


def test_every_page_together_equals_the_report(corpus_dir, companies):
    tools = build_tools(corpus_dir)
    doc_id = companies[0].doc_id
    full = next(t for t in tools if t.name == "read_document").invoke({"doc_id": doc_id})
    read = {t.name: t for t in cap_read_document(tools)}["read_document"]
    first = read.invoke({"doc_id": doc_id})
    pages = int(first.split("of ")[1].split("]")[0])
    body = ""
    for n in range(1, pages + 1):
        body += read.invoke({"doc_id": doc_id, "page": n}).split("\n", 1)[1]
    assert body == full


def test_capped_agent_runs_and_is_scored(corpus_dir, companies):
    task = build_tasks(companies)[0]
    c = companies[3]
    usage = {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}
    model = scripted(
        AIMessage(
            content="",
            tool_calls=[{"name": "read_document", "args": {"doc_id": c.doc_id}, "id": "1"}],
            usage_metadata=usage,
        ),
        AIMessage(content=f"CEO: {c.ceo}. HQ: {c.hq}.", usage_metadata=usage),
    )
    agent = AGENTS["langgraph_capped"](model, build_tools(corpus_dir), SYSTEM_PROMPT)
    result = run_task(agent, "langgraph_capped", "fake", task, max_steps=10)
    assert result.success
    assert result.metrics.tools_used == {"read_document": 1}  # counted once, not twice
