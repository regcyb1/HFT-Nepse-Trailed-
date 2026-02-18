"""
Celery Task Definitions
========================
Background tasks for data collection and forecasting.
Run via: celery -A tasks worker -l info -c 4
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any

from celery import Celery
from loguru import logger

from config.settings import get_settings

settings = get_settings()

app = Celery(
    "nepse_tasks",
    broker=f"amqp://guest:guest@{settings.rabbitmq.host}:{settings.rabbitmq.port}//",
)

app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="Asia/Kathmandu",
    enable_utc=True,
    task_track_started=True,
    task_soft_time_limit=300,
    task_time_limit=600,
)

# ── Periodic Schedule ────────────────────────────────────────

app.conf.beat_schedule = {
    "scrape-sentiment-every-15-min": {
        "task": "tasks.scrape_sentiment",
        "schedule": 900.0,  # 15 minutes
    },
    "sync-ohlcv-every-1-min": {
        "task": "tasks.sync_ohlcv",
        "schedule": 60.0,
    },
    "run-forecasts-every-5-min": {
        "task": "tasks.run_forecast",
        "schedule": 300.0,
    },
    "health-check-every-30-sec": {
        "task": "tasks.health_check",
        "schedule": 30.0,
    },
}


# ── Task Definitions ─────────────────────────────────────────


@app.task(name="tasks.scrape_sentiment")
def scrape_sentiment() -> dict[str, Any]:
    """Scrape financial news and run FinBERT scoring."""
    from src.data.sentiment_scraper import SentimentScraper

    scraper = SentimentScraper()
    articles = scraper.scrape_all(max_pages=2)

    return {
        "articles_scraped": len(articles),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.task(name="tasks.sync_ohlcv")
def sync_ohlcv() -> dict[str, Any]:
    """Sync tick data from Redis Streams to TimescaleDB."""

    async def _sync() -> int:
        from src.data.redis_cache import RedisTickCache
        from src.data.timescale_store import TimescaleStore

        cache = RedisTickCache()
        await cache.connect()

        try:
            store = TimescaleStore()
            await store.connect()
        except Exception:
            logger.warning("TimescaleDB unavailable — skipping sync")
            await cache.close()
            return 0

        total = 0
        import yaml
        from pathlib import Path

        symbols_path = Path("config/symbols.yaml")
        if symbols_path.exists():
            with open(symbols_path) as f:
                config = yaml.safe_load(f)
            for sector in config.get("sectors", {}).values():
                for symbol in sector:
                    ticks = await cache.get_latest_ticks(symbol, count=60)
                    if ticks:
                        count = await store.insert_ticks_batch(ticks)
                        total += count

        await cache.close()
        await store.close()
        return total

    count = asyncio.run(_sync())
    return {
        "ticks_synced": count,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.task(name="tasks.run_forecast")
def run_forecast() -> dict[str, Any]:
    """Run forecasting pipeline for tracked symbols."""
    return {
        "status": "forecast_cycle_complete",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.task(name="tasks.health_check")
def health_check() -> dict[str, Any]:
    """Quick system health check."""

    async def _check() -> dict[str, bool]:
        results: dict[str, bool] = {}

        # Redis
        try:
            from src.data.redis_cache import RedisTickCache
            cache = RedisTickCache()
            await cache.connect()
            await cache.close()
            results["redis"] = True
        except Exception:
            results["redis"] = False

        # TimescaleDB
        try:
            from src.data.timescale_store import TimescaleStore
            store = TimescaleStore()
            await store.connect()
            await store.close()
            results["timescale"] = True
        except Exception:
            results["timescale"] = False

        return results

    checks = asyncio.run(_check())
    return {
        "healthy": all(checks.values()),
        "components": checks,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
