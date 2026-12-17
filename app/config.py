"""Application settings, read from the environment and an optional .env file."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    database_url: str = "postgresql+asyncpg://newsdeck:newsdeck@localhost:5432/newsdeck"

    aws_region: str = "us-east-1"
    aws_profile: str = ""
    llm_provider: Literal["bedrock", "fake"] = "bedrock"
    bedrock_primary_model_id: str = ""
    bedrock_backup_model_id: str = ""
    bedrock_embed_model_id: str = "amazon.titan-embed-text-v2:0"
    embed_provider: Literal["bedrock", "local", "fake"] = "bedrock"
    llm_max_concurrency: int = 4
    llm_max_tokens: int = 4096
    llm_timeout_seconds: float = 60.0

    newsapi_key: str = ""
    feeds_path: Path = ROOT / "config" / "feeds.yaml"
    ingest_user_agent: str = "news-ingest-bot/1.0"
    ingest_concurrency: int = 10
    ingest_timeout_seconds: float = 15.0
    ingest_max_per_feed: int = 20
    ingest_min_words: int = 150

    output_dir: Path = ROOT / "output"

    @property
    def effective_embed_provider(self) -> str:
        """Offline mode must never reach AWS, so the fake LLM implies fake embeddings."""
        if self.llm_provider == "fake" and self.embed_provider == "bedrock":
            return "fake"
        return self.embed_provider


@lru_cache
def get_settings() -> Settings:
    return Settings()
