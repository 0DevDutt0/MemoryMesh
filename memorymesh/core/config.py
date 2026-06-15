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

    compress_age_days: float = 7.0
    compress_cluster_size: int = 20
    compress_max_per_night: int = 500

    decay_rate: float = 0.1
    decay_run_interval_hours: float = 6.0

    api_host: str = "0.0.0.0"
    api_port: int = 8000
    log_level: str = "INFO"


settings = Settings()
