"""Deterministic answer checking. No LLM judge: every task has exact, known expected facts."""

import re
from typing import Literal

from pydantic import BaseModel

_NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")


class Check(BaseModel):
    """One required fact in the final answer."""

    kind: Literal["contains", "number", "ordered"]
    text: str = ""  # for "contains"
    value: float = 0.0  # for "number"
    tolerance: float = 0.0  # for "number"
    items: list[str] = []  # for "ordered": must appear in this order

    def describe(self) -> str:
        if self.kind == "contains":
            return f'contains "{self.text}"'
        if self.kind == "number":
            return f"number {self.value} (+/-{self.tolerance})"
        return "in order: " + " > ".join(self.items)


class Score(BaseModel):
    passed: int
    total: int
    failed: list[str]

    @property
    def fraction(self) -> float:
        return self.passed / self.total if self.total else 0.0

    @property
    def success(self) -> bool:
        return self.total > 0 and self.passed == self.total


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("*", "").replace("`", "")).casefold()


def extract_numbers(text: str) -> list[float]:
    numbers = []
    for raw in _NUMBER.findall(text):
        cleaned = raw.replace(",", "").rstrip(".")
        try:
            numbers.append(float(cleaned))
        except ValueError:
            continue
    return numbers


def _passes(check: Check, answer: str, normalised: str) -> bool:
    if check.kind == "contains":
        return _normalise(check.text) in normalised
    if check.kind == "number":
        return any(abs(n - check.value) <= check.tolerance for n in extract_numbers(answer))
    position = -1
    for item in check.items:
        found = normalised.find(_normalise(item), position + 1)
        if found < 0:
            return False
        position = found
    return True


def score_answer(answer: str, checks: list[Check]) -> Score:
    normalised = _normalise(answer)
    failed = [c.describe() for c in checks if not _passes(c, answer, normalised)]
    return Score(passed=len(checks) - len(failed), total=len(checks), failed=failed)
