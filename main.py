"""
Main Trading Orchestrator
==========================
Top-level entry point that wires all components together
and runs the trading loop on market open.
"""

from __future__ import annotations

import asyncio
import signal
import sys
from datetime import datetime, timezone
from typing import Any

from loguru import logger

from config.settings import get_settings


class TradingOrchestrator:
    """
    Central coordinator that runs the full trading pipeline:
    1. Authenticate with NaasaX
    2. Start WebSocket interception
    3. Run forecasting engine
    4. Execute strategy signals
    5. Monitor risk in real-time
    """

    def __init__(self, dry_run: bool = True) -> None:
        self._settings = get_settings()
        self._dry_run = dry_run
        self._running = False
        self._components: dict[str, Any] = {}

    async def initialize(self) -> None:
        """Initialize all system components."""
        logger.info("🚀 Initializing NEPSE Trading System...")

        # ── Data Layer ───────────────────────────────────
        from src.data.redis_cache import RedisTickCache
        from src.data.timescale_store import TimescaleStore
        from src.data.nepse_client import NepseClient

        redis_cache = RedisTickCache()
        await redis_cache.connect()
        self._components["redis"] = redis_cache

        try:
            ts_store = TimescaleStore()
            await ts_store.connect()
            self._components["timescale"] = ts_store
        except Exception as exc:
            logger.warning(f"TimescaleDB unavailable: {exc}")

        self._components["nepse_client"] = NepseClient()
        logger.info("✅ Data layer initialized")

        # ── Strategy Layer ───────────────────────────────
        from src.strategy.circuit_breaker import CircuitBreaker
        from src.strategy.trend_burst import TrendBurstStrategy
        from src.strategy.value_swing import ValueSwingStrategy
        from src.strategy.ladder_climb import LadderClimbStrategy

        self._components["circuit_breaker"] = CircuitBreaker()
        self._components["strategies"] = {
            "trend_burst": TrendBurstStrategy(),
            "value_swing": ValueSwingStrategy(),
            "ladder_climb": LadderClimbStrategy(),
        }
        logger.info("✅ Strategy layer initialized")

        # ── Execution Layer ──────────────────────────────
        from src.execution.order_manager import OrderManager
        from src.execution.soft_risk import SoftRiskEngine
        from src.execution.coordinator import ExecutionCoordinator

        order_manager = OrderManager()
        self._components["order_manager"] = order_manager
        self._components["coordinator"] = ExecutionCoordinator(
            order_manager=order_manager,
            soft_risk=SoftRiskEngine(),
            circuit_breaker=self._components["circuit_breaker"],
            dry_run=self._dry_run,
        )
        logger.info("✅ Execution layer initialized")

        # ── Risk Engine ──────────────────────────────────
        from src.risk.engine import create_risk_engine

        risk_engine = create_risk_engine(
            initial_capital=self._settings.risk.max_portfolio_value,
            max_position_pct=self._settings.risk.max_position_pct,
            max_drawdown_limit=self._settings.risk.max_drawdown_pct,
        )
        self._components["risk_engine"] = risk_engine
        logger.info("✅ Risk engine initialized")

        # ── Headless Layer (if live) ─────────────────────
        if not self._dry_run:
            from src.headless.auth import NaasaXAuth
            from src.headless.ws_interceptor import WebSocketInterceptor

            auth = NaasaXAuth(self._settings.naasax)
            page = await auth.login()
            self._components["auth"] = auth
            self._components["page"] = page

            ws_interceptor = WebSocketInterceptor(
                page=page, redis=redis_cache
            )
            self._components["ws_interceptor"] = ws_interceptor
            logger.info("✅ Headless layer initialized")

        logger.info("🎯 System initialization complete")

    async def run(self) -> None:
        """Main trading loop."""
        self._running = True

        # Set up graceful shutdown
        loop = asyncio.get_event_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(
                sig, lambda: asyncio.create_task(self.shutdown())
            )

        logger.info(
            f"📊 Trading system running "
            f"({'DRY RUN' if self._dry_run else 'LIVE'})"
        )

        while self._running:
            try:
                # Check market status
                nepse_client = self._components.get("nepse_client")
                if nepse_client:
                    status = nepse_client.get_market_status()
                    if not status.is_open:
                        logger.debug(f"Market status: {status.status}")
                        await asyncio.sleep(60)
                        continue

                # Run one cycle
                await self._trading_cycle()

                # Sleep between cycles
                await asyncio.sleep(1)  # 1-second tick

            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.error(f"Trading cycle error: {exc}")
                await asyncio.sleep(5)

    async def _trading_cycle(self) -> None:
        """Execute one trading cycle."""
        redis = self._components.get("redis")
        coordinator = self._components.get("coordinator")
        cb = self._components.get("circuit_breaker")

        if not all([redis, coordinator, cb]):
            return

        # Skip if market is halted
        if cb.is_market_halted:
            logger.warning("Market halted — skipping cycle")
            return

        # Get all LTPs
        ltps = await redis.get_all_ltps()

        if not ltps:
            return

        # Update risk engine with latest prices
        risk_engine = self._components.get("risk_engine")
        if risk_engine:
            prices = {
                sym: data.get("close", 0) for sym, data in ltps.items()
            }
            risk_engine.tick_update(prices)

            # Check risk limits
            metrics = risk_engine.get_metrics()
            if metrics.get("max_drawdown_pct", 0) > self._settings.risk.max_drawdown_pct:
                logger.critical("🚨 Max drawdown exceeded — pausing trading")
                return

    async def shutdown(self) -> None:
        """Graceful shutdown."""
        logger.info("🛑 Shutting down trading system...")
        self._running = False

        # Close connections
        redis = self._components.get("redis")
        if redis:
            await redis.close()

        ts = self._components.get("timescale")
        if ts:
            await ts.close()

        auth = self._components.get("auth")
        if auth:
            await auth.close()

        logger.info("✅ Shutdown complete")

    def status(self) -> dict[str, Any]:
        """System status summary."""
        coordinator = self._components.get("coordinator")
        risk_engine = self._components.get("risk_engine")

        return {
            "running": self._running,
            "dry_run": self._dry_run,
            "execution": coordinator.summary() if coordinator else {},
            "risk": risk_engine.get_metrics() if risk_engine else {},
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }


# ═══════════════════════════════════════════════════════════
# Entry Point
# ═══════════════════════════════════════════════════════════


async def main() -> None:
    """Main entry point."""
    dry_run = "--live" not in sys.argv

    if not dry_run:
        logger.warning("⚠️ LIVE TRADING MODE — Real orders will be placed!")
        await asyncio.sleep(3)  # Safety pause

    orchestrator = TradingOrchestrator(dry_run=dry_run)
    await orchestrator.initialize()
    await orchestrator.run()


if __name__ == "__main__":
    # Configure logging
    logger.remove()
    logger.add(
        sys.stderr,
        level="INFO",
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> — "
            "<level>{message}</level>"
        ),
    )
    logger.add(
        "logs/trading_{time:YYYY-MM-DD}.log",
        rotation="1 day",
        retention="30 days",
        level="DEBUG",
    )

    asyncio.run(main())
