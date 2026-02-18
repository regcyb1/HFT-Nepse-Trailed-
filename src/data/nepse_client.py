"""
NEPSE Data Client
=================
Unified wrapper around nepse_scraper and NepseAPI-Unofficial
for general market data. Provides LTP, Market Status, Company
Info, and historical OHLCV with rate limiting.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any

import requests
from loguru import logger


@dataclass
class MarketStatus:
    """Current NEPSE market status."""

    is_open: bool
    status: str  # "OPEN", "PRE_OPEN", "CLOSE", "HALT"
    as_of: str


@dataclass
class StockQuote:
    """Latest quote for a stock."""

    symbol: str
    ltp: float
    change: float
    change_pct: float
    high: float
    low: float
    open: float
    volume: int
    prev_close: float


class NepseClient:
    """
    Aggregated NEPSE data client using publicly available endpoints.
    Rate-limited to 1 request per 3 seconds.
    """

    # Known unofficial API base URLs
    BASE_URLS = [
        "https://nepse-data-api.herokuapp.com/api",
        "https://nepalstock.onrender.com/api",
    ]

    MIN_REQUEST_INTERVAL = 3.0  # seconds between requests

    def __init__(self) -> None:
        self._session = requests.Session()
        self._session.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36"
                ),
                "Accept": "application/json",
            }
        )
        self._last_request_time = 0.0
        self._base_url_idx = 0

    # ── Rate Limiting ────────────────────────────────────────

    def _rate_limit(self) -> None:
        """Enforce minimum interval between requests."""
        elapsed = time.monotonic() - self._last_request_time
        if elapsed < self.MIN_REQUEST_INTERVAL:
            time.sleep(self.MIN_REQUEST_INTERVAL - elapsed)
        self._last_request_time = time.monotonic()

    def _get(self, path: str, **kwargs: Any) -> dict | list | None:
        """Rate-limited GET with automatic fallback to alternate base URLs."""
        self._rate_limit()

        for i in range(len(self.BASE_URLS)):
            idx = (self._base_url_idx + i) % len(self.BASE_URLS)
            url = f"{self.BASE_URLS[idx]}{path}"
            try:
                resp = self._session.get(url, timeout=10, **kwargs)
                if resp.ok:
                    self._base_url_idx = idx
                    return resp.json()
                logger.debug(f"HTTP {resp.status_code} from {url}")
            except requests.RequestException as exc:
                logger.debug(f"Request failed: {url} — {exc}")
                continue

        logger.warning(f"All base URLs failed for {path}")
        return None

    # ── Market Status ────────────────────────────────────────

    def get_market_status(self) -> MarketStatus:
        """Check if NEPSE market is currently open."""
        data = self._get("/market-status")
        if data and isinstance(data, dict):
            return MarketStatus(
                is_open=data.get("isOpen", False),
                status=data.get("status", "UNKNOWN"),
                as_of=data.get("asOf", ""),
            )
        return MarketStatus(is_open=False, status="UNKNOWN", as_of="")

    # ── Stock Quotes ─────────────────────────────────────────

    def get_quote(self, symbol: str) -> StockQuote | None:
        """Get latest quote for a single stock."""
        data = self._get(f"/security/{symbol}")
        if data and isinstance(data, dict):
            return StockQuote(
                symbol=symbol,
                ltp=float(data.get("lastTradedPrice", 0)),
                change=float(data.get("change", 0)),
                change_pct=float(data.get("percentageChange", 0)),
                high=float(data.get("highPrice", 0)),
                low=float(data.get("lowPrice", 0)),
                open=float(data.get("openPrice", 0)),
                volume=int(data.get("totalTradeQuantity", 0)),
                prev_close=float(data.get("previousClose", 0)),
            )
        return None

    def get_top_gainers(self, count: int = 10) -> list[dict[str, Any]]:
        """Get top gaining stocks for today."""
        data = self._get(f"/top-gainers?count={count}")
        return data if isinstance(data, list) else []

    def get_top_losers(self, count: int = 10) -> list[dict[str, Any]]:
        """Get top losing stocks for today."""
        data = self._get(f"/top-losers?count={count}")
        return data if isinstance(data, list) else []

    def get_top_volume(self, count: int = 10) -> list[dict[str, Any]]:
        """Get top stocks by volume."""
        data = self._get(f"/top-volume?count={count}")
        return data if isinstance(data, list) else []

    # ── Index Data ───────────────────────────────────────────

    def get_nepse_index(self) -> dict[str, Any]:
        """Get current NEPSE index value."""
        data = self._get("/index")
        return data if isinstance(data, dict) else {}

    def get_sector_indices(self) -> list[dict[str, Any]]:
        """Get all sector sub-indices."""
        data = self._get("/sector-indices")
        return data if isinstance(data, list) else []

    # ── Floorsheet ───────────────────────────────────────────

    def get_floorsheet(
        self, symbol: str | None = None, page: int = 1
    ) -> list[dict[str, Any]]:
        """
        Get floorsheet data (broker-level transaction details).
        Essential for the LadderClimb strategy.
        """
        path = f"/floorsheet?page={page}"
        if symbol:
            path = f"/floorsheet/{symbol}?page={page}"
        data = self._get(path)
        return data if isinstance(data, list) else []

    # ── Company Info ─────────────────────────────────────────

    def get_company_info(self, symbol: str) -> dict[str, Any]:
        """Get detailed company info (EPS, P/E, Book Value, etc.)."""
        data = self._get(f"/company/{symbol}")
        return data if isinstance(data, dict) else {}

    def get_all_symbols(self) -> list[str]:
        """Get list of all traded symbols."""
        data = self._get("/securities")
        if isinstance(data, list):
            return [s.get("symbol", "") for s in data if "symbol" in s]
        return []

    # ── Cross-verification ───────────────────────────────────

    def verify_price(
        self, symbol: str, ws_price: float, tolerance: float = 0.02
    ) -> bool:
        """
        Cross-verify a WebSocket price against the NEPSE API.
        Used to detect stale or malformed WebSocket data.
        """
        quote = self.get_quote(symbol)
        if not quote:
            return True  # Can't verify, trust the WS price

        diff = abs(ws_price - quote.ltp) / quote.ltp if quote.ltp > 0 else 0
        if diff > tolerance:
            logger.warning(
                f"⚠️ Price mismatch for {symbol}: "
                f"WS={ws_price:.2f}, API={quote.ltp:.2f} "
                f"(diff={diff:.1%})"
            )
            return False
        return True


# ── CLI Test ─────────────────────────────────────────────────


def _test() -> None:
    client = NepseClient()

    status = client.get_market_status()
    logger.info(f"Market: {status}")

    quote = client.get_quote("NABIL")
    if quote:
        logger.info(f"NABIL: LTP={quote.ltp}, Change={quote.change_pct}%")

    index = client.get_nepse_index()
    logger.info(f"Index: {index}")


if __name__ == "__main__":
    _test()
