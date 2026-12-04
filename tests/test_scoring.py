from agentbench.scoring import Check, extract_numbers, score_answer


def test_extract_numbers_handles_commas_and_decimals():
    assert extract_numbers("Revenue was $1,234.5 million, up 12.3%.") == [1234.5, 12.3]
    assert extract_numbers("In 2024.") == [2024.0]


def test_contains_is_case_and_markdown_insensitive():
    s = score_answer("The CEO is **Anika Brandt**.", [Check(kind="contains", text="anika brandt")])
    assert s.success


def test_number_tolerance():
    checks = [Check(kind="number", value=100.0, tolerance=0.2)]
    assert score_answer("about 100.1", checks).success
    assert not score_answer("about 100.5", checks).success


def test_ordered_requires_order():
    check = Check(kind="ordered", items=["Alpha", "Beta", "Gamma"])
    assert score_answer("Alpha, then Beta, then Gamma", [check]).success
    assert not score_answer("Beta, Alpha, Gamma", [check]).success
    assert not score_answer("Alpha and Beta only", [check]).success


def test_partial_score_lists_failures():
    checks = [Check(kind="contains", text="x"), Check(kind="contains", text="y")]
    s = score_answer("x", checks)
    assert (s.passed, s.total, s.fraction, s.success) == (1, 2, 0.5, False)
    assert s.failed == ['contains "y"']


def test_empty_answer_fails():
    assert not score_answer("", [Check(kind="contains", text="x")]).success
