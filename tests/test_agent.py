from langchain_core.messages import AIMessage

from agentbench.agents import AGENTS
from agentbench.prompts import SYSTEM_PROMPT
from agentbench.runner import final_text, load_results, run_benchmark, run_task
from agentbench.tasks import build_tasks
from agentbench.tools import build_tools
from tests.conftest import looping_model, scripted

USAGE = {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}


def _agent(model, corpus_dir):
    return AGENTS["langgraph"](model, build_tools(corpus_dir), SYSTEM_PROMPT)


def test_agent_calls_tool_then_answers_and_is_scored(corpus_dir, companies):
    task = build_tasks(companies)[0]  # T01: CEO and HQ of one company
    c = companies[3]
    model = scripted(
        AIMessage(
            content="",
            tool_calls=[{"name": "read_document", "args": {"doc_id": c.doc_id}, "id": "1"}],
            usage_metadata=USAGE,
        ),
        AIMessage(content=f"CEO: {c.ceo}. HQ: {c.hq}.", usage_metadata=USAGE),
    )
    result = run_task(_agent(model, corpus_dir), "langgraph", "fake", task, max_steps=10)
    assert result.success and result.error is None
    assert result.metrics.llm_calls == 2
    assert result.metrics.tool_calls == 1
    assert result.metrics.tools_used == {"read_document": 1}
    assert result.metrics.input_tokens == 200 and result.metrics.max_input_tokens == 100


def test_wrong_answer_is_recorded_as_failure(corpus_dir, companies):
    task = build_tasks(companies)[0]
    model = scripted(AIMessage(content="I do not know."))
    result = run_task(_agent(model, corpus_dir), "langgraph", "fake", task, max_steps=10)
    assert not result.success and result.score == 0.0 and result.failed_checks


def test_step_limit_is_recorded_not_raised(corpus_dir, companies):
    task = build_tasks(companies)[0]
    model = looping_model({"name": "list_documents", "args": {}})
    result = run_task(_agent(model, corpus_dir), "langgraph", "fake", task, max_steps=3)
    assert not result.success
    assert "step limit" in (result.error or "")
    assert result.metrics.llm_calls <= 4


def test_resume_skips_finished_runs(corpus_dir, companies, tmp_path):
    tasks = build_tasks(companies)[:2]
    out = tmp_path / "r.jsonl"

    def agent():
        replies = [AIMessage(content="x") for _ in range(4)]
        return _agent(scripted(*replies), corpus_dir)

    run_benchmark(agent(), "langgraph", "fake", tasks[:1], out, max_steps=5)
    new = run_benchmark(agent(), "langgraph", "fake", tasks, out, max_steps=5, resume=True)
    assert [r.task_id for r in new] == ["T02"]
    assert [r.task_id for r in load_results(out)] == ["T01", "T02"]


def test_final_text_handles_content_blocks():
    msg = AIMessage(content=[{"type": "text", "text": "hello "}, {"type": "text", "text": "world"}])
    assert final_text([msg]) == "hello world"
    assert final_text([]) == ""
