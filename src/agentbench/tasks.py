"""Benchmark tasks. Expected answers are computed from the ground-truth facts, never typed."""

from collections.abc import Sequence
from itertools import product

from pydantic import BaseModel

from agentbench.corpus import SECTORS, Company
from agentbench.scoring import Check


class Task(BaseModel):
    id: str
    category: str  # lookup | single-sector | all-companies | breadth | planning
    prompt: str
    checks: list[Check]


def _contains(*texts: str) -> list[Check]:
    return [Check(kind="contains", text=t) for t in texts]


def _number(value: float, tolerance: float) -> Check:
    return Check(kind="number", value=round(value, 1), tolerance=tolerance)


def _sector(companies: Sequence[Company], sector: str) -> list[Company]:
    return [c for c in companies if c.sector == sector]


def _growth_pct(c: Company) -> float:
    return (c.revenue[2024] / c.revenue[2022] - 1) * 100


def _margin_pct(c: Company) -> float:
    return c.net_income[2024] / c.revenue[2024] * 100


def _rd_pct(c: Company) -> float:
    return c.rd_expense[2024] / c.revenue[2024] * 100


def _pick_veterans(companies: Sequence[Company]) -> tuple[int, int, list[Company]]:
    """Find thresholds that select a list of 2 to 6 companies, so the task is neither empty
    nor trivial. Deterministic for a given corpus."""
    years = [2000, 1990, 2010, 1980, 1970, 1960]
    staffs = [5000, 10000, 15000, 20000, 30000, 40000]
    for year, staff in product(years, staffs):
        match = [c for c in companies if c.founded < year and c.employees > staff]
        if 2 <= len(match) <= 6:
            return year, staff, match
    raise ValueError("No threshold combination selects 2-6 companies; change the seed.")


def _breadth_tasks(companies: Sequence[Company]) -> list[Task]:
    """Tasks with many independent parts. Natural to split across sub-agents (for example one
    per sector); a plain agent has to carry every report in a single context.
    Success is strict (all facts); the 'facts found' score shows partial progress."""
    profile_checks = [
        Check(
            kind="row",
            text=c.name,
            items=[c.ceo, c.hq],
            numbers=[(c.founded, 0.0), (c.employees, 0.5), (c.revenue[2024], 0.15)],
        )
        for c in companies
    ]
    profile = Task(
        id="T11",
        category="breadth",
        prompt="Build a markdown table with one row per company (all 16) with these columns: "
        "company, CEO, headquarters city, year founded, employees at the end of 2024, "
        "2024 revenue in US$ millions. Put each company on its own line.",
        checks=profile_checks,
    )

    briefing_checks = []
    for sector in SECTORS:
        group = _sector(companies, sector)
        best = max(group, key=lambda c: c.net_income[2024])
        briefing_checks.append(
            Check(
                kind="row",
                text=sector,
                items=[best.name, best.ceo],
                numbers=[
                    (round(sum(c.revenue[2024] for c in group), 1), 0.3),
                    (sum(c.employees for c in group), 0.5),
                ],
            )
        )
    briefings = Task(
        id="T12",
        category="breadth",
        prompt="Write a one-line briefing for each sector (Healthcare, Energy, Logistics). Start "
        "each line with the sector name and include: total 2024 revenue (US$ millions), total "
        "employees at the end of 2024, the company with the highest 2024 net income, and that "
        "company's Chief Executive Officer.",
        checks=briefing_checks,
    )

    ranked = sorted(companies, key=_margin_pct, reverse=True)
    ranking = Task(
        id="T13",
        category="breadth",
        prompt="Rank all 16 companies by 2024 net margin (net income divided by revenue, as a "
        "percentage), highest first. Put each company on its own line with its margin to one "
        "decimal place.",
        checks=[
            Check(kind="ordered", items=[c.name for c in ranked]),
            *[
                Check(kind="row", text=c.name, numbers=[(round(_margin_pct(c), 1), 0.2)])
                for c in ranked
            ],
        ],
    )
    return [profile, briefings, ranking]


def _pick_growers(companies: Sequence[Company]) -> tuple[float, list[Company]]:
    """Companies whose revenue rose every year and whose 2024 R&D intensity is above a threshold
    chosen so that 3 to 6 companies qualify."""
    growers = [c for c in companies if c.revenue[2022] < c.revenue[2023] < c.revenue[2024]]
    for threshold in (float(t) for t in range(25, 2, -1)):
        match = [c for c in growers if _rd_pct(c) > threshold]
        if 3 <= len(match) <= 6:
            return threshold, match
    raise ValueError("No R&D threshold selects 3-6 growing companies; change the seed.")


def _planning_tasks(companies: Sequence[Company]) -> list[Task]:
    """Dependent multi-step questions: each step needs the result of the previous one, so the
    agent has to plan, keep track of intermediate results and not skip a step."""
    sector_totals = {s: sum(c.revenue[2024] for c in _sector(companies, s)) for s in SECTORS}
    top_sector = max(sector_totals, key=sector_totals.get)
    target = min(_sector(companies, top_sector), key=_margin_pct)
    chain = Task(
        id="T14",
        category="planning",
        prompt="Step 1: find the sector with the highest total 2024 revenue. Step 2: in that "
        "sector, find the company with the lowest 2024 net margin (net income divided by "
        "revenue). Step 3: for that company report its Chief Executive Officer, headquarters "
        "city, employees at the end of 2024, and revenue growth from 2022 to 2024 as a "
        "percentage. State the sector and company name too.",
        checks=[
            *_contains(top_sector, target.name, target.ceo, target.hq),
            _number(target.employees, 0.5),
            _number(_growth_pct(target), 0.2),
        ],
    )

    threshold, group = _pick_growers(companies)
    biggest = max(group, key=lambda c: c.employees)
    filtered = Task(
        id="T15",
        category="planning",
        prompt="Consider only companies whose revenue rose in both 2023 and 2024 (each year "
        f"higher than the year before) and whose 2024 R&D intensity (R&D expense divided by "
        f"revenue) is above {threshold:g}%. Among those, which has the most employees? Give its "
        "name, Chief Executive Officer, 2024 net income, and say how many companies met the "
        "conditions.",
        checks=[
            *_contains(biggest.name, biggest.ceo),
            _number(biggest.net_income[2024], 0.15),
            _number(len(group), 0.0),
        ],
    )

    picks = [max(_sector(companies, s), key=_margin_pct) for s in SECTORS]
    diligence = Task(
        id="T16",
        category="planning",
        prompt="Prepare a due-diligence list. For each sector (Healthcare, Energy, Logistics) "
        "pick the company with the highest 2024 net margin. Then, on one line per sector "
        "starting with the sector name, give that company's name, Chief Executive Officer, "
        "headquarters city, revenue growth from 2022 to 2024 (percentage) and 2024 R&D "
        "intensity (percentage).",
        checks=[
            Check(
                kind="row",
                text=sector,
                items=[c.name, c.ceo, c.hq],
                numbers=[(round(_growth_pct(c), 1), 0.2), (round(_rd_pct(c), 1), 0.2)],
            )
            for sector, c in zip(SECTORS, picks, strict=True)
        ],
    )
    return [chain, filtered, diligence]


def build_tasks(companies: Sequence[Company]) -> list[Task]:
    """Sixteen tasks: lookups, sector comparisons, whole-corpus, breadth and planning tasks."""
    health, energy, logistics = (_sector(companies, s) for s in SECTORS)
    tasks: list[Task] = []

    # T01-T02: warm-up questions about one company
    c = companies[3]
    tasks.append(
        Task(
            id="T01",
            category="lookup",
            prompt=f"Who is the Chief Executive Officer of {c.name}, and in which city is it "
            "headquartered?",
            checks=_contains(c.ceo, c.hq),
        )
    )
    c = companies[7]
    tasks.append(
        Task(
            id="T02",
            category="lookup",
            prompt=f"By what percentage did {c.name}'s revenue grow from 2022 to 2024?",
            checks=[_number(_growth_pct(c), 0.2)],
        )
    )

    # T03-T04: compare companies inside one sector
    top = max(energy, key=lambda x: x.revenue[2024])
    tasks.append(
        Task(
            id="T03",
            category="single-sector",
            prompt="Which Energy company had the highest 2024 revenue, and what was it?",
            checks=[*_contains(top.name), _number(top.revenue[2024], 0.15)],
        )
    )
    ranked = sorted(health, key=_margin_pct, reverse=True)[:3]
    tasks.append(
        Task(
            id="T04",
            category="single-sector",
            prompt="Among Healthcare companies, rank the top three by 2024 net margin "
            "(net income divided by revenue, as a percentage). Give each margin.",
            checks=[
                Check(kind="ordered", items=[c.name for c in ranked]),
                *[_number(_margin_pct(c), 0.2) for c in ranked],
            ],
        )
    )

    # T05: the whole corpus, one metric
    best = max(companies, key=_rd_pct)
    tasks.append(
        Task(
            id="T05",
            category="all-companies",
            prompt="Across all companies, which has the highest research and development "
            "intensity in 2024 (R&D expense divided by revenue)? Give the percentage.",
            checks=[*_contains(best.name), _number(_rd_pct(best), 0.2)],
        )
    )

    # T06: sum over a sector
    tasks.append(
        Task(
            id="T06",
            category="single-sector",
            prompt="List the number of employees at the end of 2024 for each Logistics company, "
            "one per line, then give the total across all Logistics companies.",
            checks=[
                *(Check(kind="row", text=c.name, numbers=[(c.employees, 0.5)]) for c in logistics),
                _number(sum(c.employees for c in logistics), 0.5),
            ],
        )
    )

    # T07-T10: need most or all reports
    tasks.append(
        Task(
            id="T07",
            category="all-companies",
            prompt="Give the total 2024 revenue for each sector (Healthcare, Energy, "
            "Logistics), summed over all companies in that sector.",
            checks=[
                _number(sum(c.revenue[2024] for c in _sector(companies, s)), 0.3) for s in SECTORS
            ],
        )
    )
    decliners = [c for c in companies if c.revenue[2024] < c.revenue[2023]]
    tasks.append(
        Task(
            id="T08",
            category="all-companies",
            prompt="Which companies had lower revenue in 2024 than in 2023? List every one of "
            "them and say how many there are.",
            checks=[*_contains(*[c.name for c in decliners]), _number(len(decliners), 0.0)],
        )
    )
    checks: list[Check] = []
    for sector_companies in (health, energy, logistics):
        leader = max(sector_companies, key=_growth_pct)
        checks += _contains(leader.name, leader.ceo)
    tasks.append(
        Task(
            id="T09",
            category="all-companies",
            prompt="For each sector (Healthcare, Energy, Logistics), which company had the "
            "highest revenue growth from 2022 to 2024, and who is its Chief Executive Officer?",
            checks=checks,
        )
    )
    year, staff, veterans = _pick_veterans(companies)
    tasks.append(
        Task(
            id="T10",
            category="all-companies",
            prompt=f"List every company founded before {year} that had more than {staff:,} "
            "employees at the end of 2024, and say how many there are.",
            checks=[*_contains(*[c.name for c in veterans]), _number(len(veterans), 0.0)],
        )
    )
    tasks += _breadth_tasks(companies)
    tasks += _planning_tasks(companies)
    return tasks


def select_tasks(tasks: Sequence[Task], ids: Sequence[str] | None) -> list[Task]:
    if not ids:
        return list(tasks)
    wanted = {i.upper() for i in ids}
    unknown = wanted - {t.id for t in tasks}
    if unknown:
        raise ValueError(f"Unknown task ids: {sorted(unknown)}")
    return [t for t in tasks if t.id in wanted]
