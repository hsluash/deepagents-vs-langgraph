"""Deterministic synthetic corpus of company annual reports.

Why synthetic: the answers are known exactly, so scoring needs no LLM judge, runs are
reproducible for anyone with the same seed, and the model cannot answer from memory.

Each report is long prose with the real facts placed in specific sections, plus look-alike
numbers and other executives' names as distractors, so the agent has to read carefully.
"""

import json
import random
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

YEARS = (2022, 2023, 2024)
SECTORS = ("Healthcare", "Energy", "Logistics")

_PREFIXES = [
    "Aster", "Borea", "Cobalt", "Delta", "Ember", "Fjord", "Granite", "Helio",
    "Ionic", "Juniper", "Kestrel", "Lumen", "Meridian", "Nimbus", "Orion", "Pinnacle",
]  # fmt: skip
_SUFFIXES = {
    "Healthcare": ["Therapeutics", "Biosciences", "Health", "Diagnostics"],
    "Energy": ["Energy", "Power", "Renewables", "Fuels"],
    "Logistics": ["Logistics", "Freight", "Shipping", "Transit"],
}
_FIRST = [
    "Anika", "Rohan", "Mei", "Lars", "Sofia", "Tomas", "Priya", "Jonas", "Elena", "Kofi",
    "Hana", "Marco", "Ingrid", "Samir", "Lucia", "Viktor", "Nadia", "Oscar", "Yuki", "Felix",
]  # fmt: skip
_LAST = [
    "Brandt", "Okafor", "Lindqvist", "Moreau", "Tanaka", "Haddad", "Novak", "Silva", "Keller",
    "Ivanova", "Reyes", "Hoffmann", "Dubois", "Kowalski", "Mehta", "Larsen", "Costa", "Weber",
]  # fmt: skip
_CITIES = [
    "Zurich", "Singapore", "Rotterdam", "Austin", "Pune", "Gothenburg", "Calgary", "Lisbon",
    "Osaka", "Denver", "Hamburg", "Dublin", "Nairobi", "Montreal", "Seoul", "Antwerp",
    "Perth", "Oslo", "Bologna", "Leeds",
]  # fmt: skip


class Company(BaseModel):
    doc_id: str
    name: str
    sector: str
    hq: str
    ceo: str
    founded: int
    employees: int
    revenue: dict[int, float]  # US$ millions
    net_income: dict[int, float]
    rd_expense: dict[int, float]


def _person(rng: random.Random) -> str:
    return f"{rng.choice(_FIRST)} {rng.choice(_LAST)}"


def generate_companies(seed: int = 42) -> list[Company]:
    """Create 16 companies (6 Healthcare, 5 Energy, 5 Logistics) with consistent finances."""
    rng = random.Random(seed)
    sectors = [SECTORS[0]] * 6 + [SECTORS[1]] * 5 + [SECTORS[2]] * 5
    prefixes = rng.sample(_PREFIXES, k=len(_PREFIXES))
    decliners = set(rng.sample(range(len(prefixes)), k=3))  # revenue falls in 2024
    used_people: set[str] = set()

    def unique_person() -> str:
        while (p := _person(rng)) in used_people:
            pass
        used_people.add(p)
        return p

    companies: list[Company] = []
    for i, (prefix, sector) in enumerate(zip(prefixes, sectors, strict=True)):
        name = f"{prefix} {rng.choice(_SUFFIXES[sector])}"
        base = rng.uniform(300, 9000)
        g23 = rng.uniform(0.0, 0.25)
        g24 = rng.uniform(-0.15, -0.03) if i in decliners else rng.uniform(0.0, 0.30)
        revenue = {2022: base, 2023: base * (1 + g23)}
        revenue[2024] = revenue[2023] * (1 + g24)
        revenue = {y: round(v, 1) for y, v in revenue.items()}
        net_income = {y: round(revenue[y] * rng.uniform(-0.05, 0.25), 1) for y in YEARS}
        rd_expense = {y: round(revenue[y] * rng.uniform(0.02, 0.25), 1) for y in YEARS}
        companies.append(
            Company(
                doc_id=name.lower().replace(" ", "-"),
                name=name,
                sector=sector,
                hq=rng.choice(_CITIES),
                ceo=unique_person(),
                founded=rng.randint(1950, 2018),
                employees=int(revenue[2024] * rng.uniform(1.5, 6.0)),
                revenue=revenue,
                net_income=net_income,
                rd_expense=rd_expense,
            )
        )
    return companies


# --- report rendering ---------------------------------------------------------------------

_TEMPLATES = {
    "overview": [
        "{name} serves {n} customers across {m} regions through {k} regional offices.",
        "Over the past decade we opened {k} new facilities and closed {m} older sites.",
        "Our {m} operating divisions share a common technology platform built over {k} years.",
        "In 2024 we ran {n} pilot programmes and graduated {k} of them into regular operations.",
        "Customer satisfaction surveys reached {n} respondents and scored us {k} out of 100.",
    ],
    "leadership": [
        "Our Chief Financial Officer, {p1}, joined the board in {y} after {k} years in audit.",
        "Our Chief Operating Officer, {p2}, oversees {m} regional teams and {n} contractors.",
        "The board met {k} times during the year and approved {m} major initiatives.",
        "Our Chief Technology Officer, {p3}, launched {k} internal platforms in 2024.",
        "Former chair {p1} retired in {y}, and the board now has {m} independent directors.",
    ],
    "people": [
        "We run {k} training programmes, and {n} staff completed at least one in 2024.",
        "Voluntary turnover was {k} percent, down from {m} percent two years earlier.",
        "Our graduate scheme welcomed {n} trainees across {m} locations.",
        "Employee surveys had a response rate of {k} percent in 2024.",
    ],
    "finance": [
        "We spent {n} thousand hours on internal audit and compliance work in 2024.",
        "Capital expenditure was directed to {m} projects, the largest of which took {k} months.",
        "We renegotiated {k} supplier contracts and consolidated {m} vendors during the year.",
        "Treasury reviewed {m} currency exposures and hedged {k} of them.",
    ],
    "discussion": [
        "Demand in our {m} largest markets grew unevenly, with {k} of them above plan.",
        "Operational reviews identified {n} process improvements, of which {k} were completed.",
        "Seasonality remained a factor and affected {m} quarters of the {k} we track.",
        "We invested in {k} new analytics tools and retired {m} legacy systems.",
        "Supply conditions eased in {k} categories but stayed tight in {m} others.",
    ],
    "risk": [
        "Regulatory change in {m} jurisdictions could raise our compliance costs by {k} percent.",
        "We depend on {k} key suppliers, and the loss of {m} of them would be disruptive.",
        "Cybersecurity incidents affected {m} peers last year; we recorded {k} minor events.",
        "Currency swings in {m} markets may reduce reported results by up to {k} percent.",
    ],
    "outlook": [
        "In 2025 we plan to open {k} new sites and expand into {m} further regions.",
        "Management expects to complete {n} planned projects and review {k} more.",
        "Our five-year plan targets {m} strategic priorities and {k} measurable milestones.",
    ],
}


def _paragraph(section: str, c: Company, rng: random.Random, others: Sequence[str]) -> str:
    sentences = []
    for _ in range(rng.randint(4, 6)):
        template = rng.choice(_TEMPLATES[section])
        sentences.append(
            template.format(
                name=c.name,
                n=rng.randint(40, 950),
                m=rng.randint(3, 28),
                k=rng.randint(2, 97),
                y=rng.randint(2005, 2023),
                p1=others[0],
                p2=others[1],
                p3=others[2],
            )
        )
    return " ".join(sentences)


def _fmt(x: float) -> str:
    return f"{x:,.1f}"


def render_report(c: Company, seed: int, doc_words: int) -> str:
    """Render one company's annual report as markdown."""
    rng = random.Random(f"{seed}-{c.doc_id}")
    others: list[str] = []  # other executives named in the report (distractors)
    while len(others) < 3:
        person = _person(rng)
        if person != c.ceo and person not in others:
            others.append(person)
    sections = ["overview", "leadership", "people", "finance", "discussion", "risk", "outlook"]
    body: dict[str, list[str]] = {s: [] for s in sections}

    def words() -> int:
        return sum(len(p.split()) for ps in body.values() for p in ps)

    target = max(doc_words - 250, 200)  # leave room for the fixed fact text
    i = 0
    while words() < target:
        section = sections[i % len(sections)]
        body[section].append(_paragraph(section, c, rng, others))
        i += 1

    def text(section: str) -> str:
        return "\n\n".join(body[section])

    table = "\n".join(
        [
            "| Metric (US$ millions) | 2022 | 2023 | 2024 |",
            "|---|---|---|---|",
            "| Revenue | " + " | ".join(_fmt(c.revenue[y]) for y in YEARS) + " |",
            "| Net income | " + " | ".join(_fmt(c.net_income[y]) for y in YEARS) + " |",
            "| Research and development expense | "
            + " | ".join(_fmt(c.rd_expense[y]) for y in YEARS)
            + " |",
        ]
    )
    return f"""# {c.name} - Annual Report 2024

## Company overview
{c.name} is a {c.sector.lower()} company founded in {c.founded} and headquartered in {c.hq}.

{text("overview")}

## Leadership
Our Chief Executive Officer is {c.ceo}.

{text("leadership")}

## Our people
At the end of 2024 we employed {c.employees:,} people.

{text("people")}

## Financial highlights
All figures are in US$ millions.

{table}

{text("finance")}

## Management discussion
{text("discussion")}

## Risk factors
{text("risk")}

## Outlook
{text("outlook")}
"""


# --- persistence --------------------------------------------------------------------------

FACTS_FILE = "facts.json"


def write_corpus(corpus_dir: Path, seed: int = 42, doc_words: int = 1500) -> list[Company]:
    """Write one markdown report per company plus facts.json (ground truth for scoring)."""
    corpus_dir.mkdir(parents=True, exist_ok=True)
    companies = generate_companies(seed)
    for c in companies:
        (corpus_dir / f"{c.doc_id}.md").write_text(render_report(c, seed, doc_words), "utf-8")
    facts = [c.model_dump(mode="json") for c in companies]
    (corpus_dir / FACTS_FILE).write_text(json.dumps(facts, indent=2), "utf-8")
    return companies


def load_companies(corpus_dir: Path) -> list[Company]:
    path = corpus_dir / FACTS_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `agentbench corpus` first.")
    return [Company.model_validate(d) for d in json.loads(path.read_text("utf-8"))]
