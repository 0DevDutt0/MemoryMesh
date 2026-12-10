from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    llm_provider: str = "groq"
    groq_api_key: str = ""
    groq_model_tier1: str = "llama-3.1-8b-instant"
    mistral_api_key: str = ""
    mistral_model_tier2: str = "mistral-small-latest"

    db_path: str = "memorymesh.db"

    embedding_model: str = "BAAI/bge-large-en-v1.5"
    embedding_dim: int = 1024
    adopt_legacy_embeddings: bool = False

    compress_age_days: float = Field(default=7.0, ge=0)
    compress_cluster_size: int = Field(default=20, ge=3, le=100)
    compress_max_per_night: int = Field(default=500, ge=0)

    decay_rate: float = Field(default=0.1, ge=0)
    decay_run_interval_hours: float = Field(default=6.0, gt=0)

    api_host: str = "127.0.0.1"
    api_port: int = 8000
    log_level: str = "INFO"


settings = Settings()
