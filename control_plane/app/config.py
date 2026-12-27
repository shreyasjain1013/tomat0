from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://tomato:tomato_secret@postgres:5432/tomato"
    redis_url: str = "redis://redis:6379/0"
    gateway_url: str = "http://gateway:8000"
    usd_to_inr: float = 84.0


settings = Settings()
