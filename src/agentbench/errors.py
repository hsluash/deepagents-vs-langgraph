"""Classify why a run ended in an error, so only real provider failures are excluded.

Four kinds:

- ``provider``: quota, network, auth, rejected request. Says nothing about the agent, so the run
  is left out of the report and retried on ``--resume``.
- ``step_limit``: the agent used all its model calls. A genuine agent failure.
- ``context_overflow``: the prompt no longer fits the model's window. A genuine agent failure
  (the harness let the context grow too far), so it stays in the results.
- ``agent``: anything else, including a crash in an agent's own code. Kept, so a bug cannot
  hide behind the "provider error" label.
"""

from typing import Literal

from langchain_core.exceptions import ContextOverflowError, ModelError, ModelRefusalError
from langgraph.errors import GraphRecursionError

from agentbench.metrics import StepLimitReached

ErrorKind = Literal["provider", "step_limit", "context_overflow", "agent"]

# Class-name fragments of provider SDK errors, used to classify result lines written before
# the error kind was recorded (only the "ClassName: message" text survives in those).
_PROVIDER_NAMES = (
    "RateLimit",
    "Authentication",
    "PermissionDenied",
    "Connection",
    "Timeout",
    "InvalidRequest",
    "BadRequest",
    "InternalServer",
    "ServiceUnavailable",
    "ResourceExhausted",
    "APIError",
    "APIStatus",
    "ModelAPI",
    "NotFound",
    "Overloaded",
)
_OVERFLOW_PHRASES = ("prompt is too long", "context length", "context window", "too many tokens")


def classify_exception(exc: BaseException) -> ErrorKind:
    """Classify a live exception."""
    if isinstance(exc, StepLimitReached | GraphRecursionError):
        return "step_limit"
    if isinstance(exc, ContextOverflowError):
        return "context_overflow"
    if isinstance(exc, ModelRefusalError):
        return "agent"
    if isinstance(exc, ModelError):
        return "provider"
    return "provider" if _is_sdk_error(exc) else "agent"


def _is_sdk_error(exc: BaseException) -> bool:
    """True for provider SDK and HTTP errors, without requiring any SDK to be installed."""
    for cls in type(exc).__mro__:
        module = cls.__module__.split(".")[0]
        if module in {"anthropic", "openai", "httpx", "google", "httpcore"} and (
            cls.__name__.endswith(("Error", "Exception"))
        ):
            return True
    return False


def classify_text(error: str | None) -> ErrorKind | None:
    """Classify a stored error message (older result files carry no kind)."""
    if error is None:
        return None
    if error.startswith("step limit"):
        return "step_limit"
    name, _, message = error.partition(":")
    lowered = message.lower()
    if any(p in lowered for p in _OVERFLOW_PHRASES) or "ContextOverflow" in name:
        return "context_overflow"
    if any(p in name for p in _PROVIDER_NAMES):
        return "provider"
    return "agent"
