"""
TimescaleDB OHLCV Store
=======================
Persistent storage for historical tick and candle data.
Uses psycopg3 async driver with TimescaleDB hypertables.
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any

import psycopg
from loguru import logger
from psycopg.rows import dict_row

from config.settings import get_settings


class TimescaleStore:
    """Async interface to TimescaleDB for OHLCV persistence."""

    def __init__(self, dsn: str | None = None) -> None:
        self._dsn = dsn or get_settings().database.dsn
        self._conn: psycopg.AsyncConnection | None = None

    # ── Connection ───────────────────────────────────────────

    async def connect(self) -> None:
        self._conn = await psycopg.AsyncConnection.connect(
            self._dsn, row_factory=dict_row
        )
        logger.info("✅ TimescaleDB connected")

    async def close(self) -> None:
        if self._conn:
            await self._conn.close()

    # ── Tick Ingestion ───────────────────────────────────────

    async def insert_tick(
        self,
        symbol: str,
        timestamp: datetime,
        open_: float,
        high: float,
        low: float,
        close: float,
        volume: int,
    ) -> None:
        """Insert a single 1s tick into ohlcv_1s."""
        assert self._conn
        async with self._conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO ohlcv_1s (time, symbol, open, high, low, close, volume)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT DO NOTHING
                """,
                (timestamp, symbol, open_, high, low, close, volume),
            )
        await self._conn.commit()

    async def insert_ticks_batch(
        self, ticks: list[dict[str, Any]]
    ) -> int:
        """
        Batch insert ticks using COPY for maximum throughput.

        Args:
            ticks: List of dicts with keys: symbol, timestamp, open, high, low, close, volume

        Returns:
            Number of rows inserted
        """
        if not ticks:
            return 0

        assert self._conn
        async with self._conn.cursor() as cur:
            async with cur.copy(
                "COPY ohlcv_1s (time, symbol, open, high, low, close, volume) "
                "FROM STDIN"
            ) as copy:
                for t in ticks:
                    await copy.write_row(
                        (
                            t["timestamp"],
                            t["symbol"],
                            t["open"],
                            t["high"],
                            t["low"],
                            t["close"],
                            t["volume"],
                        )
                    )
        await self._conn.commit()
        return len(ticks)

    # ── Querying ─────────────────────────────────────────────

    async def get_ohlcv(
        self,
        symbol: str,
        interval: str = "1d",
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """
        Query candle data from continuous aggregates.

        Args:
            symbol: Stock ticker
            interval: "1s", "1m", "5m", "1h", "1d"
            limit: Max rows to return

        Returns:
            List of OHLCV dicts, oldest first
        """
        table_map = {
            "1s": "ohlcv_1s",
            "1m": "ohlcv_1m",
            "5m": "ohlcv_5m",
            "1h": "ohlcv_1h",
            "1d": "ohlcv_1d",
        }
        table = table_map.get(interval)
        if not table:
            raise ValueError(f"Unknown interval: {interval}")

        time_col = "time" if interval == "1s" else "bucket"

        assert self._conn
        async with self._conn.cursor() as cur:
            await cur.execute(
                f"""
                SELECT {time_col} AS time, symbol, open, high, low, close, volume
                FROM {table}
                WHERE symbol = %s
                ORDER BY {time_col} DESC
                LIMIT %s
                """,
                (symbol, limit),
            )
            rows = await cur.fetchall()

        rows.reverse()  # oldest first
        return rows  # type: ignore[return-value]

    async def get_latest_close(self, symbol: str) -> float | None:
        """Get the most recent daily close for a symbol."""
        data = await self.get_ohlcv(symbol, interval="1d", limit=1)
        if data:
            return float(data[0]["close"])
        return None

    # ── Sentiment Storage ────────────────────────────────────

    async def insert_sentiment(
        self,
        symbol: str,
        source: str,
        headline: str,
        score: float,
        label: str,
        herd_flag: bool = False,
        timestamp: datetime | None = None,
    ) -> None:
        """Store a sentiment score in the sentiment_scores table."""
        assert self._conn
        ts = timestamp or datetime.utcnow()
        async with self._conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO sentiment_scores
                    (time, symbol, source, headline, score, label, herd_flag)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                (ts, symbol, source, headline, score, label, herd_flag),
            )
        await self._conn.commit()

    # ── Trade Log ────────────────────────────────────────────

    async def log_trade(
        self,
        symbol: str,
        side: str,
        quantity: int,
        price: float,
        strategy: str,
    ) -> int:
        """Insert a trade record and return its ID."""
        assert self._conn
        async with self._conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO trades (symbol, side, quantity, price, strategy)
                VALUES (%s, %s, %s, %s, %s)
                RETURNING id
                """,
                (symbol, side, quantity, price, strategy),
            )
            row = await cur.fetchone()
        await self._conn.commit()
        return row["id"] if row else -1  # type: ignore[index]


# ── CLI Test ─────────────────────────────────────────────────


async def _test() -> None:
    store = TimescaleStore()
    await store.connect()

    data = await store.get_ohlcv("NABIL", interval="1d", limit=5)
    logger.info(f"NABIL daily candles: {len(data)} rows")

    await store.close()


if __name__ == "__main__":
    asyncio.run(_test())
