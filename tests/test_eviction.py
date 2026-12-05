"""The harness feature the realistic-size runs rely on, checked without an API.

With reports above deepagents' eviction limit (about 80,000 characters), deepagents should keep
only a short preview of `read_document` in the conversation and let the agent search the saved
copy. The plain LangGraph agent should keep the full report.
"""

from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from agentbench.agents import AGENTS
from agentbench.corpus import Company, load_companies, write_corpus
from agentbench.prompts import SYSTEM_PROMPT
from agentbench.tools import build_tools
from tests.conftest import scripted

USAGE = {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}
EVICTION_CHARS = 80_000  # deepagents 0.7.x: 20,000 tokens x 4 characters


@pytest.fixture(scope="module")
def big_corpus(tmp_path_factory) -> tuple[Path, Company]:
    path = tmp_path_factory.mktemp("big_corpus")
    write_corpus(path, seed=42, doc_words=16_000)
    return path, load_companies(path)[0]


def _read(doc_id: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": "read_document", "args": {"doc_id": doc_id}, "id": "r1"}],
        usage_metadata=USAGE,
    )


def _tool_messages(state) -> list[ToolMessage]:  # noqa: ANN001
    return [m for m in state["messages"] if isinstance(m, ToolMessage)]


def test_report_is_above_the_eviction_limit(big_corpus):
    path, company = big_corpus
    assert len((path / f"{company.doc_id}.md").read_text("utf-8")) > EVICTION_CHARS


def test_langgraph_keeps_the_full_report_in_context(big_corpus):
    path, company = big_corpus
    model = scripted(_read(company.doc_id), AIMessage(content="done", usage_metadata=USAGE))
    agent = AGENTS["langgraph"](model, build_tools(path), SYSTEM_PROMPT)
    state = agent.invoke({"messages": [("user", "Who is the CEO?")]})
    (result,) = _tool_messages(state)
    assert len(str(result.content)) > EVICTION_CHARS


def test_deepagents_evicts_the_report_and_greps_the_saved_copy(big_corpus):
    path, company = big_corpus
    grep = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "grep",
                "args": {"pattern": company.ceo, "path": "/", "output_mode": "content"},
                "id": "g1",
            }
        ],
        usage_metadata=USAGE,
    )
    model = scripted(
        _read(company.doc_id), grep, AIMessage(content=f"CEO: {company.ceo}", usage_metadata=USAGE)
    )
    agent = AGENTS["deepagents"](model, build_tools(path), SYSTEM_PROMPT)
    state = agent.invoke({"messages": [("user", "Who is the CEO?")]})
    read_result, grep_result = _tool_messages(state)

    # Only a preview and a file path stay in the conversation...
    assert len(str(read_result.content)) < 5_000
    assert "/large_tool_results/" in str(read_result.content)
    # ...and the fact can still be found by searching the saved copy.
    assert company.ceo in str(grep_result.content)
    assert "/large_tool_results/" in str(grep_result.content)
