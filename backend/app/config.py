"""Application configuration loaded from environment variables."""

from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "IrisVision AI API"
    APP_VERSION: str = "2.1.0"
    DATABASE_URL: str = "postgresql+psycopg://irisvision_app:irisvision_app_secret@localhost:5432/irisvision"
    JWT_SECRET_KEY: str = "change-me-in-production-use-long-random-secret"
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRE_HOURS: int = 8
    COOKIE_NAME: str = "irisvision_token"
    COOKIE_SECURE: bool = False
    CORS_ORIGINS: str = "http://localhost:5173,http://localhost:3000,http://localhost:8080"

    STORAGE_DIR: Path = PROJECT_ROOT / "storage"
    MODEL_PATH: Path = PROJECT_ROOT / "experiments" / "mobilenetv2_scratch" / "outputs" / "best_mobilenetv2.pt"
    AI_TIMEOUT_SECONDS: int = 30
    MAX_UPLOAD_BYTES: int = 10 * 1024 * 1024  # 10 MB (FR-IMG-01)
    MIN_RECOMMENDED_PX: int = 512  # FR-IMG-06


settings = Settings()
