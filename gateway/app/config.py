from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://tomato:tomato_secret@postgres:5432/tomato"
    redis_url: str = "redis://redis:6379/0"

    openai_api_key: str = ""
    gemini_api_key: str = ""

    enable_eval_hooks: bool = False
    log_level: str = "INFO"
    usd_to_inr: float = 84.0

    cache_similarity_threshold: float = 0.92
    cache_ttl_seconds: int = 3600
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"


settings = Settings()
