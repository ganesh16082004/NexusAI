from typing import Literal
from pydantic import field_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    DATABASE_URL: str = "postgresql+psycopg2://raguser:ragpass@localhost:5432/ragdb"
    EMBEDDING_PROVIDER: Literal["openai", "gemini", "mock"] = "gemini"
    LLM_PROVIDER: Literal["openai", "gemini"] = "gemini"
    GEMINI_API_KEY: str = ""
    GEMINI_CHAT_MODEL: str = "gemini-flash-latest"
    GEMINI_EMBEDDING_MODEL: str = "gemini-embedding-2"
    OPENAI_API_KEY: str = ""
    OPENAI_CHAT_MODEL: str = "gpt-4o-mini"
    OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    TOP_K: int = 5
    HYBRID_VECTOR_WEIGHT: float = 0.7
    HYBRID_KEYWORD_WEIGHT: float = 0.3
    APP_HOST: str = "0.0.0.0"
    APP_PORT: int = 8000

    @field_validator("DATABASE_URL", mode="before")
    @classmethod
    def select_postgresql_driver(cls, value):
        # SQLAlchemy 2.1 changed the default PostgreSQL driver to psycopg 3.
        # This project installs psycopg2-binary; retain compatibility with existing Compose and .env URLs.
        if isinstance(value, str) and value.startswith("postgresql://"):
            return "postgresql+psycopg2://" + value.removeprefix("postgresql://")
        return value

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()
