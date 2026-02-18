"""NEPSE HFT System — Configuration via Pydantic Settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


_ROOT = Path(__file__).resolve().parent.parent


class NaasaXSettings(BaseSettings):
    """Naasa X broker portal credentials."""

    model_config = SettingsConfigDict(env_file=str(_ROOT / ".env"), extra="ignore")

    client_code: str = Field("demo", alias="NAASA_CLIENT_CODE")
    password: SecretStr = Field(SecretStr("demo"), alias="NAASA_PASSWORD")
    url: str = Field("https://x.naasasecurities.com.np", alias="NAASA_URL")

    @property
    def is_live(self) -> bool:
        """True if real credentials are configured (not demo/empty)."""
        code = self.client_code.strip()
        pwd = self.password.get_secret_value().strip()
        return bool(code) and code != "demo" and bool(pwd) and pwd != "demo"


class DatabaseSettings(BaseSettings):
    """TimescaleDB connection settings."""

    model_config = SettingsConfigDict(env_file=str(_ROOT / ".env"), extra="ignore")

    host: str = Field("localhost", alias="TSDB_HOST")
    port: int = Field(5432, alias="TSDB_PORT")
    db: str = Field("nepse", alias="TSDB_DB")
    user: str = Field("nepse_bot", alias="TSDB_USER")
    password: SecretStr = Field(SecretStr("nepse_dev_pass"), alias="TSDB_PASSWORD")

    @property
    def dsn(self) -> str:
        return (
            f"postgresql://{self.user}:{self.password.get_secret_value()}"
            f"@{self.host}:{self.port}/{self.db}"
        )


class RedisSettings(BaseSettings):
    """Redis connection settings."""

    model_config = SettingsConfigDict(env_file=str(_ROOT / ".env"), extra="ignore")

    url: str = Field("redis://localhost:6379/0", alias="REDIS_URL")


class RabbitMQSettings(BaseSettings):
    """RabbitMQ connection settings."""

    model_config = SettingsConfigDict(env_file=str(_ROOT / ".env"), extra="ignore")

    url: str = Field(
        "amqp://nepse:rabbit_dev_pass@localhost:5672/",
        alias="RABBITMQ_URL",
    )
    host: str = Field("localhost", alias="RABBITMQ_HOST")
    port: int = Field(5672, alias="RABBITMQ_PORT")


class RiskSettings(BaseSettings):
    """Risk engine parameters — hard limits."""

    model_config = SettingsConfigDict(env_file=str(_ROOT / ".env"), extra="ignore")

    max_portfolio_value: float = Field(1_000_000.0, alias="MAX_PORTFOLIO_VALUE")
    max_portfolio_exposure: float = Field(0.80, alias="MAX_PORTFOLIO_EXPOSURE")
    max_single_stock_pct: float = Field(0.15, alias="MAX_SINGLE_STOCK_PCT")
    max_position_pct: float = Field(0.15, alias="MAX_POSITION_PCT")
    max_drawdown_pct: float = Field(10.0, alias="MAX_DRAWDOWN_PCT")
    max_sector_pct: float = Field(0.30, alias="MAX_SECTOR_PCT")
    stop_loss_pct: float = Field(0.08, alias="STOP_LOSS_PCT")


class SentimentSettings(BaseSettings):
    """FinBERT model settings."""

    model_config = SettingsConfigDict(env_file=str(_ROOT / ".env"), extra="ignore")

    model_name: str = Field("ProsusAI/finbert", alias="FINBERT_MODEL")


class LogSettings(BaseSettings):
    """Logging configuration."""

    model_config = SettingsConfigDict(env_file=str(_ROOT / ".env"), extra="ignore")

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field("INFO", alias="LOG_LEVEL")
    file: str = Field("logs/nepse_hft.log", alias="LOG_FILE")


class Settings(BaseSettings):
    """Root settings container — loads everything from .env."""

    model_config = SettingsConfigDict(
        env_file=str(_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    naasax: NaasaXSettings = Field(default_factory=NaasaXSettings)
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    redis: RedisSettings = Field(default_factory=RedisSettings)
    rabbitmq: RabbitMQSettings = Field(default_factory=RabbitMQSettings)
    risk: RiskSettings = Field(default_factory=RiskSettings)
    sentiment: SentimentSettings = Field(default_factory=SentimentSettings)
    log: LogSettings = Field(default_factory=LogSettings)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Lazily construct and return the global Settings singleton."""
    return Settings()
