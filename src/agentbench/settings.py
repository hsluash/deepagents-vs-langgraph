"""Central configuration. Every value can be overridden with an AGENTBENCH_* env variable."""

from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="AGENTBENCH_", extra="ignore")

    # LLM (model-agnostic: any "<provider>:<model>" string LangChain understands)
    llm_model: str = "anthropic:claude-haiku-5-5"
    # Unset by default: some models (e.g. Claude Haiku 5.5) reject the temperature parameter.
    temperature: float | None = None
    max_retries: int = 6
    requests_per_second: float = 0.0  # 0 = no client-side throttling

    # For OpenAI-compatible providers (NVIDIA NIM, and others): where to send requests and which
    # environment variable holds the key. Leave empty for Google, Anthropic and OpenAI itself.
    llm_base_url: str | None = None
    llm_api_key_env: str | None = None

    # Agent limit: maximum model calls per task (sub-agent calls included). Enforced by counting
    # calls, so it is the same for every agent.
    max_steps: int = 40

    # Synthetic corpus
    corpus_dir: Path = Path("data/corpus")
    seed: int = 42
    doc_words: int = 1500  # approximate length of each company report

    results_dir: Path = Path("results")

    # Optional extra line in the shared system prompt that invites delegation of independent
    # sub-tasks. Off by default. Both agents get the same prompt; only deepagents has a tool
    # that can act on it (`task`), so the line is a no-op for the plain LangGraph agent.
    delegation_hint: bool = False

    # Prices in US$ per million tokens, used only to estimate cost in the report.
    # Defaults: Claude Haiku 5.5, which bills the whole call at a higher rate when the prompt is
    # over 100,000 tokens. Cached tokens are priced as multiples of the input price.
    price_input: float = 0.10
    price_output: float = 0.50
    price_input_long: float = 0.50
    price_output_long: float = 2.50
    long_prompt_threshold: int = 100_000
    cache_read_multiplier: float = 0.10
    cache_write_multiplier: float = 1.25


@lru_cache
def get_settings() -> Settings:
    # Provider SDKs (e.g. GOOGLE_API_KEY) read plain environment variables,
    # so copy .env into os.environ first. Existing environment values win.
    load_dotenv(override=False)
    return Settings()
