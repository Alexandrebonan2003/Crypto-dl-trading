"""Application settings loaded from environment / .env file."""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.config.paths import PATHS


class Settings(BaseSettings):
    """Runtime settings resolved from environment variables or a .env file.

    All fields have safe defaults so the project works without any .env file.
    """

    binance_api_key: str = Field(default="", description="Binance API key (read-only)")
    binance_api_secret: str = Field(default="", description="Binance API secret")
    mlflow_tracking_uri: str = Field(
        default_factory=lambda: f"file://{PATHS.MLRUNS}",
        description="MLflow tracking URI",
    )
    log_level: str = Field(default="INFO", description="Loguru log level")
    telegram_bot_token: str = Field(
        default="",
        description="Telegram bot token for monitoring alerts (disabled if empty)",
    )
    telegram_chat_id: str = Field(
        default="",
        description="Telegram chat ID to receive alerts (disabled if empty)",
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )
