"""Central configuration. Every value can be overridden with an AGENTBENCH_* env variable."""

from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="AGENTBENCH_", extra="ignore")

    # LLM (model-agnostic: any "<provider>:<model>" string LangChain understands)
    llm_model: str = "google_genai:gemini-3.5-flash-lite"
    temperature: float = 0.0
    max_retries: int = 6
    requests_per_second: float = 0.0  # 0 = no client-side throttling

    # Agent limits: maximum LLM calls per task. Same limit for every agent.
    max_steps: int = 40

    # Synthetic corpus
    corpus_dir: Path = Path("data/corpus")
    seed: int = 42
    doc_words: int = 1500  # approximate length of each company report

    results_dir: Path = Path("results")


@lru_cache
def get_settings() -> Settings:
    # Provider SDKs (e.g. GOOGLE_API_KEY) read plain environment variables,
    # so copy .env into os.environ first. Existing environment values win.
    load_dotenv(override=False)
    return Settings()
