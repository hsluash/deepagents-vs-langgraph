"""LLM factory. The model is a config string, so providers can be swapped without code changes."""

import os
from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.rate_limiters import InMemoryRateLimiter

from agentbench.settings import Settings


def build_llm(settings: Settings) -> BaseChatModel:
    """Create the chat model used by every agent, so only the harness differs between them."""
    kwargs: dict[str, Any] = {"max_retries": settings.max_retries}
    if settings.temperature is not None:
        kwargs["temperature"] = settings.temperature
    if settings.requests_per_second > 0:
        kwargs["rate_limiter"] = InMemoryRateLimiter(
            requests_per_second=settings.requests_per_second, max_bucket_size=1
        )
    if settings.llm_base_url:
        kwargs["base_url"] = settings.llm_base_url
    if settings.llm_api_key_env:
        key = os.environ.get(settings.llm_api_key_env)
        if not key:
            raise RuntimeError(f"Environment variable {settings.llm_api_key_env} is not set.")
        kwargs["api_key"] = key
    return init_chat_model(settings.llm_model, **kwargs)
