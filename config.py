"""Configuration settings for the MedVision AI application."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


class Config:
    """Application configuration loaded from environment variables with safe defaults."""

    SECRET_KEY: str = os.getenv("FLASK_SECRET_KEY", "medvision-dev-secret-key-change-in-prod")
    DATA_DIR: Path = Path(os.getenv("MEDVISION_DATA_DIR", BASE_DIR / "data"))
    DATABASE_PATH: Path = Path(os.getenv("MEDVISION_DB_PATH", DATA_DIR / "medvision.db"))
    UPLOAD_FOLDER: Path = Path(os.getenv("MEDVISION_UPLOAD_DIR", BASE_DIR / "static" / "uploads"))
    ENHANCED_FOLDER: Path = Path(os.getenv("MEDVISION_ENHANCED_DIR", BASE_DIR / "static" / "enhanced"))
    HEATMAP_FOLDER: Path = Path(os.getenv("MEDVISION_HEATMAP_DIR", BASE_DIR / "static" / "heatmaps"))

    MAX_CONTENT_LENGTH: int = int(os.getenv("MEDVISION_MAX_UPLOAD_MB", "16")) * 1024 * 1024
    ALLOWED_EXTENSIONS: tuple[str, ...] = ("png", "jpg", "jpeg", "bmp", "webp")

    MODEL_WEIGHTS_PATH: str | None = os.getenv("MEDVISION_MODEL_WEIGHTS") or None
    ALLOW_PRETRAINED_DOWNLOAD: bool = os.getenv("MEDVISION_ALLOW_WEIGHT_DOWNLOAD", "false").lower() == "true"

    OPENAI_API_KEY: str | None = os.getenv("OPENAI_API_KEY") or None
    OPENAI_MODEL: str = os.getenv("MEDVISION_OPENAI_MODEL", "gpt-4o-mini")
    OPENAI_BASE_URL: str | None = os.getenv("OPENAI_BASE_URL") or None

    AUTO_SEED_DEMO: bool = os.getenv("MEDVISION_AUTO_SEED_DEMO", "true").lower() == "true"

    @classmethod
    def ensure_directories(cls) -> None:
        """Create required runtime directories if they do not exist."""
        for directory in (cls.DATA_DIR, cls.UPLOAD_FOLDER, cls.ENHANCED_FOLDER, cls.HEATMAP_FOLDER):
            directory.mkdir(parents=True, exist_ok=True)
