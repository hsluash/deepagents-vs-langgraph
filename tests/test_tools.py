import pytest

from agentbench.tools import build_tools, safe_eval


@pytest.fixture
def tools(corpus_dir):
    return {t.name: t for t in build_tools(corpus_dir)}


def test_four_tools_exposed(tools):
    assert set(tools) == {"list_documents", "search_documents", "read_document", "calculate"}


def test_list_and_read(tools, companies):
    listing = tools["list_documents"].invoke({})
    assert all(c.doc_id in listing for c in companies)
    c = companies[0]
    assert c.ceo in tools["read_document"].invoke({"doc_id": c.doc_id})
    assert c.ceo in tools["read_document"].invoke({"doc_id": c.doc_id + ".md"})


def test_read_unknown_document_returns_message_not_exception(tools):
    assert "Unknown doc_id" in tools["read_document"].invoke({"doc_id": "nope"})


def test_search_finds_company(tools, companies):
    c = companies[2]
    assert c.doc_id in tools["search_documents"].invoke({"query": c.name})
    assert tools["search_documents"].invoke({"query": "zzzzqqq"}) == "No matches."


def test_calculate(tools):
    assert tools["calculate"].invoke({"expression": "(1,250.5 - 1000) / 1000 * 100"}) == "25.05"
    assert tools["calculate"].invoke({"expression": "1 / 0"}).startswith("Error")


@pytest.mark.parametrize("bad", ["__import__('os').system('ls')", "abs(-1)", "a + 1", "2 ** x"])
def test_safe_eval_rejects_non_arithmetic(bad):
    with pytest.raises((ValueError, SyntaxError)):
        safe_eval(bad)


def test_calculate_rejects_huge_powers(tools):
    assert "exponent" in tools["calculate"].invoke({"expression": "9**9**9"})
    assert tools["calculate"].invoke({"expression": "2**10"}) == "1024"
