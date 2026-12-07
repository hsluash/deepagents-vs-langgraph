import pytest

from agentbench.scoring import score_answer
from agentbench.tasks import build_tasks, select_tasks


def test_sixteen_tasks_with_unique_ids(companies):
    tasks = build_tasks(companies)
    assert [t.id for t in tasks] == [f"T{i:02d}" for i in range(1, 17)]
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
    assert len(select_tasks(tasks, None)) == 16
    with pytest.raises(ValueError):
        select_tasks(tasks, ["T99"])


def test_breadth_tasks_score_a_perfect_answer_and_catch_a_swap(companies):
    tasks = {t.id: t for t in build_tasks(companies)}
    assert {tasks[i].category for i in ("T11", "T12", "T13")} == {"breadth"}

    rows = [
        f"| {c.name} | {c.ceo} | {c.hq} | {c.founded} | {c.employees:,} | {c.revenue[2024]:,.1f} |"
        for c in companies
    ]
    assert score_answer("\n".join(rows), tasks["T11"].checks).success
    rows[0], rows[1] = rows[0].replace(companies[0].ceo, companies[1].ceo), rows[1]
    assert not score_answer("\n".join(rows), tasks["T11"].checks).success

    ranked = sorted(companies, key=lambda c: c.net_income[2024] / c.revenue[2024], reverse=True)
    lines = [
        f"{i}. {c.name}: {c.net_income[2024] / c.revenue[2024] * 100:.1f}%"
        for i, c in enumerate(ranked, 1)
    ]
    assert score_answer("\n".join(lines), tasks["T13"].checks).success
    assert not score_answer("\n".join(reversed(lines)), tasks["T13"].checks).success


def test_planning_tasks_are_solvable_and_reject_wrong_chain(companies):
    tasks = {t.id: t for t in build_tasks(companies)}
    assert {tasks[i].category for i in ("T14", "T15", "T16")} == {"planning"}
    # Every check of every planning task must be satisfiable by the right facts, so a perfect
    # answer scores 100%. Build one from the expected values.
    for tid in ("T14", "T15"):
        parts = []
        for c in tasks[tid].checks:
            parts.append(c.text if c.kind == "contains" else str(c.value))
        assert score_answer(" ".join(parts), tasks[tid].checks).success
    assert not score_answer("I could not determine it.", tasks["T14"].checks).success
    t16 = tasks["T16"].checks
    line = {
        c.text: f"{c.text}: {', '.join(c.items)} {c.numbers[0][0]} {c.numbers[1][0]}" for c in t16
    }
    assert score_answer("\n".join(line.values()), t16).success


def test_t06_needs_every_logistics_headcount_not_just_the_total(companies):
    from agentbench.scoring import score_answer

    task = next(t for t in build_tasks(companies) if t.id == "T06")
    logistics = [c for c in companies if c.sector == "Logistics"]
    total = sum(c.employees for c in logistics)
    rows = [f"- {c.name}: {c.employees:,}" for c in logistics]
    assert score_answer("\n".join(rows) + f"\nTotal: {total:,}", task.checks).success
    assert not score_answer(f"Total: {total:,}", task.checks).success  # total alone fails
    wrong = rows[:-1] + [f"- {logistics[-1].name}: {logistics[-1].employees + 50:,}"]
    assert not score_answer("\n".join(wrong) + f"\nTotal: {total:,}", task.checks).success
