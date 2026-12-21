"""All settings in one place. Values come from environment variables or .env.

The only secret is ANTHROPIC_API_KEY. It is read from your local .env file and is
never written to logs, traces, API responses or the repository.
"""
from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent
KNOWLEDGE_BASES = ("dishtv", "techchefz")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", extra="ignore")

    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_database: str = "dishbot"

    anthropic_api_key: SecretStr = SecretStr("")
    llm_provider: str = "anthropic"
    llm_model: str = "claude-haiku-5-5"  # cheapest suitable model (see README for prices)
    max_output_tokens: int = 300
    llm_timeout: float = 60.0
    llm_max_retries: int = 2  # our own bounded retries (temporary errors only)

    # Standard prices in USD per 1M tokens. Check platform.claude.com/docs/en/about-claude/pricing
    llm_input_price: float = 0.10
    llm_cached_price: float = 0.01
    llm_output_price: float = 0.50
    llm_cache_write_price: float = 0.125  # 5-minute cache creation (per 1M tokens)
    llm_cache_write_1h_price: float = 0.20
    anthropic_data_approved: bool = False
    live_test_budget_usd: float = 0.10

    embedding_provider: str = "huggingface"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dimensions: int = 384
    embedding_max_tokens: int = 512
    embedding_device: str = "cpu"
    embedding_normalize: bool = True
    embedding_query_instruction: str = "Represent this sentence for searching relevant passages: "
    embedding_revision: str = "main"
    embedding_local_only: bool = False

    chunk_size: int = 384
    chunk_overlap: int = 64
    similarity_top_k: int = 3

    history_turns: int = 6  # recent turns kept in state and sent to the LLM
    issue_repeat_threshold: int = 2  # same unresolved issue this many times -> escalate

    vector_store_path: str = "storage"
    workflow_timeout: float = 120.0

    phoenix_enabled: bool = False
    phoenix_collector_endpoint: str = "http://localhost:6006"
    phoenix_project_name: str = "dishbot"

    @property
    def storage_dir(self) -> Path:
        path = Path(self.vector_store_path)
        return path if path.is_absolute() else BASE_DIR / path

    @property
    def has_api_key(self) -> bool:
        return bool(self.anthropic_api_key.get_secret_value())


@lru_cache
def get_settings() -> Settings:
    return Settings()
