from agentbench.corpus import SECTORS, generate_companies, render_report


def test_generation_is_deterministic():
    assert generate_companies(42) == generate_companies(42)
    assert generate_companies(42) != generate_companies(7)


def test_shape_and_uniqueness():
    companies = generate_companies(42)
    assert len(companies) == 16
    assert len({c.name for c in companies}) == 16
    assert len({c.ceo for c in companies}) == 16
    counts = {s: sum(c.sector == s for c in companies) for s in SECTORS}
    assert counts == {"Healthcare": 6, "Energy": 5, "Logistics": 5}


def test_exactly_three_companies_decline_in_2024():
    companies = generate_companies(42)
    assert sum(c.revenue[2024] < c.revenue[2023] for c in companies) == 3


def test_report_contains_the_facts_and_respects_length():
    c = generate_companies(42)[0]
    text = render_report(c, seed=42, doc_words=1500)
    assert c.ceo in text
    assert f"{c.employees:,}" in text
    assert f"{c.revenue[2024]:,.1f}" in text
    assert 1100 <= len(text.split()) <= 2200
    assert render_report(c, 42, 1500) == text  # reproducible
