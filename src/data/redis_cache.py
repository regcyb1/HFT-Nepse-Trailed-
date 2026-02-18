"""
Redis Tick Cache
================
Ultra-fast caching layer for 1-second OHLCV ticks using Redis Streams.
Provides a consumer-group model so multiple downstream services
(forecasting, strategy) can read independently.
"""

from __future__ import annotations

import asyncio
from typing import Any

import orjson
import redis.asyncio as aioredis
from loguru import logger

from config.settings import get_settings


class RedisTickCache:
    """
    Manages the real-time tick pipeline:
    - Redis Streams for ordered 1s ticks
    - Redis Hash for latest LTP snapshot per symbol
    """

    # Stream and key prefixes
    TICK_STREAM = "nepse:ticks:{symbol}"
    LTP_HASH = "nepse:ltp"
    MARKET_STATUS_KEY = "nepse:market_status"

    # Retention: keep last 24h of ticks per stream (approx count)
    MAX_STREAM_LEN = 86_400  # 1 tick/sec × 24h

    def __init__(self, redis_url: str | None = None) -> None:
        url = redis_url or get_settings().redis.url
        self._redis = aioredis.from_url(url, decode_responses=False)
        self._connected = False

    # ── Connection Management ────────────────────────────────

    async def connect(self) -> None:
        """Verify Redis connectivity."""
        await self._redis.ping()
        self._connected = True
        logger.info("✅ Redis connected")

    async def close(self) -> None:
        """Close the Redis connection pool."""
        await self._redis.aclose()
        self._connected = False

    # ── Tick Ingestion ───────────────────────────────────────

    async def push_tick(self, tick: Any) -> str:
        """
        Push a Tick to the appropriate Redis Stream and update LTP.

        Args:
            tick: A Tick dataclass (from ws_interceptor)

        Returns:
            The Redis Stream entry ID
        """
        stream_key = self.TICK_STREAM.format(symbol=tick.symbol)
        tick_data = {
            b"data": orjson.dumps(tick.to_dict()),
        }

        # XADD with max length cap (approximate trim)
        entry_id: bytes = await self._redis.xadd(
            stream_key,
            tick_data,
            maxlen=self.MAX_STREAM_LEN,
            approximate=True,
        )

        # Update latest LTP hash
        await self._redis.hset(
            self.LTP_HASH,
            tick.symbol,
            orjson.dumps(
                {
                    "close": tick.close,
                    "volume": tick.volume,
                    "timestamp": tick.timestamp.isoformat(),
                }
            ),
        )

        return entry_id.decode() if isinstance(entry_id, bytes) else str(entry_id)

    # ── Tick Retrieval ───────────────────────────────────────

    async def get_latest_ticks(
        self, symbol: str, count: int = 100
    ) -> list[dict[str, Any]]:
        """
        Read the most recent N ticks for a symbol from the stream.
        """
        stream_key = self.TICK_STREAM.format(symbol=symbol)

        # XREVRANGE: newest first
        entries = await self._redis.xrevrange(stream_key, count=count)
        ticks = []
        for _entry_id, data in entries:
            raw = data.get(b"data")
            if raw:
                ticks.append(orjson.loads(raw))
        ticks.reverse()  # Return in chronological order
        return ticks

    async def get_ltp(self, symbol: str) -> dict[str, Any] | None:
        """Get the latest traded price for a symbol."""
        raw = await self._redis.hget(self.LTP_HASH, symbol)
        if raw:
            return orjson.loads(raw)
        return None

    async def get_all_ltps(self) -> dict[str, dict[str, Any]]:
        """Get LTP for all symbols."""
        raw_map = await self._redis.hgetall(self.LTP_HASH)
        return {
            k.decode() if isinstance(k, bytes) else k: orjson.loads(v)
            for k, v in raw_map.items()
        }

    # ── Consumer Group Support ───────────────────────────────

    async def create_consumer_group(
        self, symbol: str, group_name: str
    ) -> None:
        """Create a consumer group for a symbol's tick stream."""
        stream_key = self.TICK_STREAM.format(symbol=symbol)
        try:
            await self._redis.xgroup_create(
                stream_key, group_name, id="0", mkstream=True
            )
            logger.debug(f"Consumer group '{group_name}' created for {symbol}")
        except aioredis.ResponseError as e:
            if "BUSYGROUP" in str(e):
                logger.debug(f"Consumer group '{group_name}' already exists")
            else:
                raise

    async def read_group(
        self,
        symbol: str,
        group_name: str,
        consumer_name: str,
        count: int = 10,
        block_ms: int = 1000,
    ) -> list[dict[str, Any]]:
        """
        Read ticks as a consumer in a group (for distributed processing).
        """
        stream_key = self.TICK_STREAM.format(symbol=symbol)
        entries = await self._redis.xreadgroup(
            group_name,
            consumer_name,
            {stream_key: ">"},
            count=count,
            block=block_ms,
        )

        ticks = []
        if entries:
            for _stream, messages in entries:
                for msg_id, data in messages:
                    raw = data.get(b"data")
                    if raw:
                        ticks.append(orjson.loads(raw))
                    # Acknowledge the message
                    await self._redis.xack(stream_key, group_name, msg_id)
        return ticks

    # ── Market Status ────────────────────────────────────────

    async def set_market_status(self, status: dict[str, Any]) -> None:
        """Cache current market status (open/close/pre-open)."""
        await self._redis.set(
            self.MARKET_STATUS_KEY,
            orjson.dumps(status),
            ex=300,  # 5 minute TTL
        )

    async def get_market_status(self) -> dict[str, Any] | None:
        raw = await self._redis.get(self.MARKET_STATUS_KEY)
        if raw:
            return orjson.loads(raw)
        return None


# ── CLI Test ─────────────────────────────────────────────────


async def _test() -> None:
    cache = RedisTickCache()
    await cache.connect()

    status = await cache.get_market_status()
    ltps = await cache.get_all_ltps()
    logger.info(f"Market status: {status}")
    logger.info(f"LTPs cached: {len(ltps)}")

    await cache.close()


if __name__ == "__main__":
    asyncio.run(_test())
