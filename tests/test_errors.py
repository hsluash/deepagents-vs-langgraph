import anthropic
import httpx
import pytest
from langchain_core.exceptions import (
    ContextOverflowError,
    ModelRateLimitError,
    ModelRefusalError,
)
from langgraph.errors import GraphRecursionError

from agentbench.errors import classify_exception, classify_text
from agentbench.metrics import StepLimitReached
from tests.test_report import _result


@pytest.mark.parametrize(
    ("exc", "kind"),
    [
        (StepLimitReached("step limit"), "step_limit"),
        (GraphRecursionError("recursion"), "step_limit"),
        (ContextOverflowError("too long"), "context_overflow"),
        (ModelRateLimitError("429"), "provider"),
        (ModelRefusalError("no"), "agent"),
        (httpx.ConnectError("down"), "provider"),
        (KeyError("bug in agent code"), "agent"),
        (ValueError("bad state"), "agent"),
    ],
)
def test_exceptions_are_classified(exc, kind):
    assert classify_exception(exc) == kind


def test_sdk_errors_are_provider_errors():
    request = httpx.Request("POST", "https://api.example.com")
    exc = anthropic.APIConnectionError(request=request)
    assert classify_exception(exc) == "provider"


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        (None, None),
        ("step limit reached (40 model calls)", "step_limit"),
        ("AnthropicInvalidRequestError: 400 `temperature` is deprecated", "provider"),
        ("GoogleRateLimitError: 429 RESOURCE_EXHAUSTED", "provider"),
        ("BadRequestError: prompt is too long: 250000 tokens", "context_overflow"),
        ("KeyError: 'messages'", "agent"),
    ],
)
def test_old_result_text_is_classified(text, kind):
    assert classify_text(text) == kind


def test_only_provider_errors_are_excluded_and_retried(tmp_path):
    crash = _result("langgraph", "T01", False)
    crash.error = "KeyError: 'messages'"
    overflow = _result("langgraph", "T02", False)
    overflow.error_kind = "context_overflow"
    overflow.error = "prompt too long"
    assert not crash.infra_error and not overflow.infra_error
    assert crash.kind == "agent" and overflow.kind == "context_overflow"
