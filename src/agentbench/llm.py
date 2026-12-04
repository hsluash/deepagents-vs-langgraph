"""LLM factory. The model is a config string, so providers can be swapped without code changes."""

from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.rate_limiters import InMemoryRateLimiter

from agentbench.settings import Settings


def build_llm(settings: Settings) -> BaseChatModel:
    """Create the chat model used by every agent, so only the harness differs between them."""
    kwargs: dict[str, Any] = {
        "temperature": settings.temperature,
        "max_retries": settings.max_retries,
    }
    if settings.requests_per_second > 0:
        kwargs["rate_limiter"] = InMemoryRateLimiter(
            requests_per_second=settings.requests_per_second, max_bucket_size=1
        )
    return init_chat_model(settings.llm_model, **kwargs)
