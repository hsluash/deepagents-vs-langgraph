import pytest

from agentbench.scoring import score_answer
from agentbench.tasks import build_tasks, select_tasks


def test_ten_tasks_with_unique_ids(companies):
    tasks = build_tasks(companies)
    assert [t.id for t in tasks] == [f"T{i:02d}" for i in range(1, 11)]
    assert all(t.checks for t in tasks)


def test_known_task_expectations_are_correct(companies):
    tasks = {t.id: t for t in build_tasks(companies)}
    c = companies[3]
    assert score_answer(f"{c.ceo} in {c.hq}", tasks["T01"].checks).success
    # T08: exactly the three decliners
    decliners = [c for c in companies if c.revenue[2024] < c.revenue[2023]]
    answer = ", ".join(c.name for c in decliners) + ". Total: 3"
    assert score_answer(answer, tasks["T08"].checks).success
    assert not score_answer("none declined", tasks["T08"].checks).success


def test_ranked_task_requires_correct_order(companies):
    task = next(t for t in build_tasks(companies) if t.id == "T04")
    names = task.checks[0].items
    assert len(names) == 3
    assert not score_answer(", ".join(reversed(names)), task.checks[:1]).success


def test_select_tasks(companies):
    tasks = build_tasks(companies)
    assert [t.id for t in select_tasks(tasks, ["t02", "T05"])] == ["T02", "T05"]
    assert len(select_tasks(tasks, None)) == 10
    with pytest.raises(ValueError):
        select_tasks(tasks, ["T99"])
