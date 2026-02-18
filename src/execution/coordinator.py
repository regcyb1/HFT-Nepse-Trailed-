"""
Execution Coordinator
=====================
Ties together: DOMExecutor, OrderManager, SoftRiskEngine,
and CircuitBreaker into a single execution pipeline.

Flow:
  Signal → CircuitBreaker gate → SoftRisk assessment →
  OrderManager create → DOMExecutor place → OrderManager update
"""

from __future__ import annotations

import asyncio
from typing import Any

from loguru import logger

from src.execution.order_manager import Order, OrderManager, OrderSide, OrderState
from src.execution.soft_risk import RiskLevel, SoftRiskEngine
from src.strategy.circuit_breaker import CircuitBreaker
from src.strategy.trend_burst import StrategySignal


class ExecutionCoordinator:
    """
    Central execution pipeline that validates, risk-checks,
    and submits orders.
    """

    def __init__(
        self,
        order_manager: OrderManager | None = None,
        soft_risk: SoftRiskEngine | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        dom_executor: Any | None = None,
        dry_run: bool = True,
    ):
        self.order_manager = order_manager or OrderManager()
        self.soft_risk = soft_risk or SoftRiskEngine()
        self.circuit_breaker = circuit_breaker or CircuitBreaker()
        self.dom_executor = dom_executor
        self.dry_run = dry_run

        self._trade_count = 0
        self._daily_max_trades = 20  # Safety limit

    async def execute_signal(
        self,
        signal: StrategySignal,
        portfolio_value: float = 0.0,
        current_position_value: float = 0.0,
        avg_daily_volume: int = 0,
    ) -> Order | None:
        """
        Full execution pipeline for a strategy signal.

        Returns:
            Created Order if executed, None if blocked
        """
        if signal.action in ("NO_SIGNAL", "HOLD"):
            return None

        symbol = signal.symbol
        side = OrderSide.BUY if signal.action == "ENTER_LONG" else OrderSide.SELL
        price = signal.price
        base_qty = int(
            (portfolio_value * signal.quantity_pct) / price
        ) if portfolio_value > 0 and price > 0 else 10

        # ── Gate 1: Circuit Breaker ──────────────────────
        blocked, reason = self.circuit_breaker.should_block_order(
            symbol, side.value
        )
        if blocked:
            logger.warning(f"🚫 Order blocked by circuit breaker: {reason}")
            return None

        # ── Gate 2: Daily Trade Limit ────────────────────
        if self._trade_count >= self._daily_max_trades:
            logger.warning("🚫 Daily trade limit reached")
            return None

        # ── Gate 3: Soft Risk Assessment ─────────────────
        current_ltp = price  # In production, fetch from Redis
        assessment = self.soft_risk.assess(
            symbol=symbol,
            side=side.value,
            target_price=price,
            quantity=base_qty,
            current_ltp=current_ltp,
            avg_daily_volume=avg_daily_volume,
            portfolio_value=portfolio_value,
            current_position_value=current_position_value,
        )

        if assessment.risk_level == RiskLevel.RED:
            logger.error(f"🔴 Order rejected by risk engine: {assessment.reason}")
            return None

        final_qty = assessment.adjusted_quantity
        final_price = assessment.adjusted_price

        if final_qty <= 0:
            return None

        # ── Create Order ─────────────────────────────────
        order = self.order_manager.create_order(
            symbol=symbol,
            side=side,
            quantity=final_qty,
            price=final_price,
            strategy=signal.strategy,
            stop_loss=signal.stop_loss,
            take_profit=signal.take_profit,
        )

        # ── Execute ──────────────────────────────────────
        if self.dry_run:
            logger.info(
                f"📝 DRY RUN: {side.value} {final_qty} {symbol} "
                f"@ {final_price:.2f} [strategy={signal.strategy}]"
            )
            self.order_manager.transition(
                order.id, OrderState.SUBMITTED
            )
            # Simulate fill
            self.order_manager.transition(
                order.id, OrderState.FILLED,
                filled_quantity=final_qty,
                filled_price=final_price,
            )
        else:
            # Live execution via DOM
            if self.dom_executor:
                try:
                    self.order_manager.transition(
                        order.id, OrderState.SUBMITTED
                    )
                    from src.headless.dom_executor import OrderSide as DOMSide
                    dom_side = DOMSide.BUY if side == OrderSide.BUY else DOMSide.SELL
                    result = await self.dom_executor.place_order(
                        symbol, dom_side, final_qty, final_price
                    )
                    if result.success:
                        self.order_manager.transition(
                            order.id, OrderState.FILLED,
                            filled_quantity=final_qty,
                            filled_price=final_price,
                        )
                    else:
                        self.order_manager.transition(
                            order.id, OrderState.REJECTED
                        )
                except Exception as exc:
                    logger.error(f"DOM execution failed: {exc}")
                    self.order_manager.transition(
                        order.id, OrderState.REJECTED
                    )
            else:
                logger.warning("No DOM executor configured — order stays PENDING")

        self._trade_count += 1
        return order

    def reset_daily(self) -> None:
        """Reset daily counters."""
        self._trade_count = 0
        self.circuit_breaker.reset_daily()
        logger.info("🔄 Execution coordinator reset for new day")

    def summary(self) -> dict[str, Any]:
        """Execution summary."""
        return {
            "trades_today": self._trade_count,
            "daily_limit": self._daily_max_trades,
            "dry_run": self.dry_run,
            "order_book": self.order_manager.summary(),
        }
