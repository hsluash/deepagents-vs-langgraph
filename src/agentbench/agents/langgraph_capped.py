"""Engineered baseline: the same plain LangGraph loop, with a paginated `read_document`.

The main baseline (`langgraph`) is unmanaged: `read_document` returns a whole report, and every
result stays in all later prompts. That makes the comparison with deepagents partly a test of
whether anything manages context at all. This variant adds the simplest fix a developer would
write by hand, a cap on how much one tool call can return, and changes nothing else.

Everything is identical to `langgraph` (graph, model, system prompt, other tools, step limit)
except `read_document`, which returns one page of up to PAGE_CHARS characters and accepts a
`page` argument. The shared system prompt still says "read one full report"; it is not edited,
so the text stays identical for every agent, and the tool description explains the paging.
"""

from collections.abc import Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool, tool
from langgraph.graph.state import CompiledStateGraph

from agentbench.agents.langgraph_agent import build_langgraph_agent

PAGE_CHARS = 20_000  # about 5,000 tokens; the full-report tool returns about 97,000 characters


def paginate(text: str, page: int, doc_id: str, page_chars: int = PAGE_CHARS) -> str:
    """One page of `text` with a header that tells the model how many pages exist."""
    pages = max(1, -(-len(text) // page_chars))
    if not 1 <= page <= pages:
        return f"Page {page} does not exist for '{doc_id}'. It has {pages} page(s)."
    chunk = text[(page - 1) * page_chars : page * page_chars]
    return f"[{doc_id}: page {page} of {pages}]\n{chunk}"


def cap_read_document(tools: Sequence[BaseTool]) -> list[BaseTool]:
    """Replace `read_document` with a paginated version; leave every other tool untouched."""
    original = next(t for t in tools if t.name == "read_document")

    @tool
    def read_document(doc_id: str, page: int = 1) -> str:
        """Read one page of an annual report (reports are long, so they come in pages).

        Args:
            doc_id: Document id as returned by list_documents, for example "aster-health".
            page: Page number, starting at 1. The first line of the result says how many
                pages the report has.
        """
        # Call the plain function, not .invoke(): invoking the tool would be counted a second
        # time by the metrics callbacks.
        text = original.func(doc_id)
        if text.startswith("Unknown doc_id"):
            return text
        return paginate(text, page, doc_id.strip().removesuffix(".md"))

    return [read_document if t.name == "read_document" else t for t in tools]


def build_langgraph_capped_agent(
    model: BaseChatModel, tools: Sequence[BaseTool], system_prompt: str
) -> CompiledStateGraph:
    return build_langgraph_agent(model, cap_read_document(tools), system_prompt)
