"""
WebSocket Interceptor
=====================
Intercepts the wss:// connection that Naasa X uses for its
1-second granularity real-time charts. Normalises raw frames
into Tick dataclasses and pushes them to Redis Streams.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

import orjson
from loguru import logger
from playwright.async_api import Page, WebSocket

from src.data.redis_cache import RedisTickCache


@dataclass(frozen=True, slots=True)
class Tick:
    """Normalised 1-second OHLCV tick from the NaasaX stream."""

    symbol: str
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int = 0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["timestamp"] = self.timestamp.isoformat()
        return d


@dataclass
class InterceptorStats:
    """Runtime statistics for monitoring."""

    ticks_received: int = 0
    frames_parsed: int = 0
    frames_failed: int = 0
    last_tick_at: datetime | None = None
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class WebSocketInterceptor:
    """
    Attaches to a Playwright Page, intercepts all wss:// frames,
    parses OHLC data, and pushes normalised Ticks to Redis.
    """

    def __init__(
        self,
        page: Page,
        redis_cache: RedisTickCache | None = None,
        on_tick: Callable[[Tick], None] | None = None,
    ) -> None:
        self._page = page
        self._redis = redis_cache
        self._on_tick = on_tick
        self._websockets: list[WebSocket] = []
        self._stats = InterceptorStats()
        self._running = False

    # ── Public API ───────────────────────────────────────────

    async def start(self) -> None:
        """Begin intercepting WebSocket connections on the page."""
        self._running = True
        self._page.on("websocket", self._on_websocket_created)
        logger.info("🎯 WebSocket interceptor armed — waiting for connections")

    async def stop(self) -> None:
        """Stop intercepting and detach listeners."""
        self._running = False
        logger.info(
            f"🛑 Interceptor stopped | "
            f"Ticks: {self._stats.ticks_received} | "
            f"Parsed: {self._stats.frames_parsed} | "
            f"Failed: {self._stats.frames_failed}"
        )

    @property
    def stats(self) -> InterceptorStats:
        return self._stats

    # ── WebSocket Event Handlers ─────────────────────────────

    def _on_websocket_created(self, ws: WebSocket) -> None:
        """Called when Playwright detects a new WebSocket connection."""
        url = ws.url
        logger.info(f"🔌 WebSocket opened: {url}")
        self._websockets.append(ws)

        ws.on("framereceived", self._on_frame_received)
        ws.on("close", lambda _: logger.info(f"🔌 WebSocket closed: {url}"))

    def _on_frame_received(self, payload: Any) -> None:
        """Process each incoming WebSocket frame."""
        if not self._running:
            return

        try:
            data = self._parse_frame(payload)
            if data is None:
                return

            self._stats.frames_parsed += 1

            ticks = self._extract_ticks(data)
            for tick in ticks:
                self._stats.ticks_received += 1
                self._stats.last_tick_at = tick.timestamp

                # Push to Redis
                if self._redis:
                    asyncio.get_event_loop().create_task(
                        self._redis.push_tick(tick)
                    )

                # Callback
                if self._on_tick:
                    self._on_tick(tick)

                logger.debug(
                    f"📊 {tick.symbol} | "
                    f"O:{tick.open:.2f} H:{tick.high:.2f} "
                    f"L:{tick.low:.2f} C:{tick.close:.2f} "
                    f"V:{tick.volume}"
                )

        except Exception as exc:
            self._stats.frames_failed += 1
            logger.trace(f"Frame parse error: {exc}")

    # ── Frame Parsing ────────────────────────────────────────

    @staticmethod
    def _parse_frame(payload: Any) -> dict | list | None:
        """
        Attempt to parse a WebSocket frame payload.
        NaasaX may use JSON, MessagePack, or Socket.IO encoding.
        """
        raw: str | bytes = payload if isinstance(payload, (str, bytes)) else str(payload)

        # Handle Socket.IO prefix (e.g., "42[...]")
        if isinstance(raw, str):
            # Strip Socket.IO message type prefix
            stripped = raw.lstrip("0123456789")
            if stripped.startswith("[") or stripped.startswith("{"):
                raw = stripped

        try:
            if isinstance(raw, bytes):
                return orjson.loads(raw)
            return json.loads(raw)
        except (json.JSONDecodeError, orjson.JSONDecodeError):
            return None

    @staticmethod
    def _extract_ticks(data: dict | list) -> list[Tick]:
        """
        Extract Tick objects from parsed WebSocket data.
        Handles multiple possible NaasaX payload formats.
        """
        ticks: list[Tick] = []

        # Format 1: Direct OHLC object
        if isinstance(data, dict) and all(
            k in data for k in ("symbol", "close")
        ):
            ticks.append(WebSocketInterceptor._dict_to_tick(data))
            return ticks

        # Format 2: Array of events [event_name, payload]
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict) and "symbol" in item:
                    try:
                        ticks.append(
                            WebSocketInterceptor._dict_to_tick(item)
                        )
                    except (KeyError, ValueError):
                        continue
                elif isinstance(item, list):
                    for sub in item:
                        if isinstance(sub, dict) and "symbol" in sub:
                            try:
                                ticks.append(
                                    WebSocketInterceptor._dict_to_tick(sub)
                                )
                            except (KeyError, ValueError):
                                continue

        # Format 3: Nested under a data key
        if isinstance(data, dict):
            for key in ("data", "payload", "ticks", "quotes", "d"):
                nested = data.get(key)
                if isinstance(nested, list):
                    for item in nested:
                        if isinstance(item, dict) and "symbol" in item:
                            try:
                                ticks.append(
                                    WebSocketInterceptor._dict_to_tick(item)
                                )
                            except (KeyError, ValueError):
                                continue
                elif isinstance(nested, dict) and "symbol" in nested:
                    try:
                        ticks.append(
                            WebSocketInterceptor._dict_to_tick(nested)
                        )
                    except (KeyError, ValueError):
                        pass

        return ticks

    @staticmethod
    def _dict_to_tick(d: dict[str, Any]) -> Tick:
        """Convert a raw dict to a normalised Tick."""
        # Resolve timestamp
        ts_raw = d.get("timestamp") or d.get("time") or d.get("t")
        if isinstance(ts_raw, (int, float)):
            # Unix timestamp (seconds or milliseconds)
            if ts_raw > 1e12:
                ts_raw = ts_raw / 1000
            ts = datetime.fromtimestamp(ts_raw, tz=timezone.utc)
        elif isinstance(ts_raw, str):
            ts = datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
        else:
            ts = datetime.now(timezone.utc)

        return Tick(
            symbol=str(d.get("symbol") or d.get("s", "UNKNOWN")).upper(),
            timestamp=ts,
            open=float(d.get("open") or d.get("o", 0)),
            high=float(d.get("high") or d.get("h", 0)),
            low=float(d.get("low") or d.get("l", 0)),
            close=float(d.get("close") or d.get("c") or d.get("ltp", 0)),
            volume=int(d.get("volume") or d.get("v", 0)),
        )


# ── Standalone test ──────────────────────────────────────────


async def _test_interceptor() -> None:
    """Quick test: login, attach interceptor, listen for 30 seconds."""
    from src.headless.auth import NaasaXAuth

    auth = NaasaXAuth()
    try:
        page = await auth.login()

        interceptor = WebSocketInterceptor(
            page=page,
            on_tick=lambda t: print(f"  TICK → {t.symbol}: {t.close}"),
        )
        await interceptor.start()

        logger.info("⏳ Listening for 30 seconds...")
        await asyncio.sleep(30)

        await interceptor.stop()
        logger.info(f"Stats: {interceptor.stats}")

    finally:
        await auth.close()


if __name__ == "__main__":
    asyncio.run(_test_interceptor())
