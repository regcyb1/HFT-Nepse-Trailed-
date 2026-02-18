"""
Python Risk Engine Fallback
============================
Pure-Python fallback for the Rust risk engine.
Used when the Rust binary is not compiled or unavailable.
Same API surface as the Rust RiskEngine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from loguru import logger

# Try importing the Rust engine first
try:
    from nepse_risk_engine import RiskEngine as RustRiskEngine, Position as RustPosition
    RUST_AVAILABLE = True
    logger.info("⚡ Rust risk engine available")
except ImportError:
    RUST_AVAILABLE = False
    logger.info("🐍 Using Python risk engine fallback")


@dataclass
class Position:
    """Python-side position representation."""

    symbol: str
    quantity: int = 0
    avg_price: float = 0.0
    current_price: float = 0.0
    unrealized_pnl: float = 0.0
    realized_pnl: float = 0.0

    @property
    def market_value(self) -> float:
        return self.quantity * self.current_price

    @property
    def cost_basis(self) -> float:
        return self.quantity * self.avg_price


class PythonRiskEngine:
    """Pure Python implementation matching the Rust API."""

    def __init__(
        self,
        initial_capital: float = 1_000_000.0,
        max_position_pct: float = 0.15,
        max_drawdown_limit: float = 10.0,
        max_total_exposure: float = 0.90,
    ) -> None:
        self.positions: dict[str, Position] = {}
        self.portfolio_peak = initial_capital
        self.portfolio_value = initial_capital
        self.max_drawdown = 0.0
        self.max_drawdown_pct = 0.0
        self.total_realized_pnl = 0.0
        self.initial_capital = initial_capital
        self.max_position_pct = max_position_pct
        self.max_drawdown_limit = max_drawdown_limit
        self.max_total_exposure = max_total_exposure

    def update_position(
        self, symbol: str, quantity: int, price: float, is_buy: bool
    ) -> None:
        if symbol not in self.positions:
            self.positions[symbol] = Position(symbol=symbol)

        pos = self.positions[symbol]

        if is_buy:
            new_total = pos.quantity + quantity
            if new_total > 0:
                pos.avg_price = (
                    pos.avg_price * pos.quantity + price * quantity
                ) / new_total
            pos.quantity = new_total
        else:
            pnl = (price - pos.avg_price) * quantity
            pos.realized_pnl += pnl
            self.total_realized_pnl += pnl
            pos.quantity -= quantity

        if pos.quantity == 0:
            del self.positions[symbol]

    def tick_update(self, prices: dict[str, float]) -> None:
        total = self.initial_capital + self.total_realized_pnl
        total_unrealized = 0.0

        for symbol, pos in self.positions.items():
            if symbol in prices:
                pos.current_price = prices[symbol]
                pos.unrealized_pnl = (
                    pos.current_price - pos.avg_price
                ) * pos.quantity
                total_unrealized += pos.unrealized_pnl

        total += total_unrealized
        self.portfolio_value = total

        if total > self.portfolio_peak:
            self.portfolio_peak = total

        drawdown = self.portfolio_peak - total
        if drawdown > self.max_drawdown:
            self.max_drawdown = drawdown
            self.max_drawdown_pct = (drawdown / self.portfolio_peak) * 100.0

    def check_order(
        self, symbol: str, quantity: int, price: float
    ) -> tuple[bool, str]:
        order_value = quantity * price
        position_pct = order_value / self.portfolio_value if self.portfolio_value > 0 else 1.0

        if position_pct > self.max_position_pct:
            return (
                False,
                f"Position {position_pct*100:.1f}% exceeds max {self.max_position_pct*100:.1f}%",
            )

        current_dd = (
            (self.portfolio_peak - self.portfolio_value)
            / self.portfolio_peak
            * 100.0
            if self.portfolio_peak > 0
            else 0.0
        )
        if current_dd >= self.max_drawdown_limit:
            return (
                False,
                f"Drawdown {current_dd:.1f}% exceeds limit {self.max_drawdown_limit:.1f}%",
            )

        gross = sum(abs(p.market_value) for p in self.positions.values()) + order_value
        exposure_pct = gross / self.portfolio_value if self.portfolio_value > 0 else 1.0
        if exposure_pct > self.max_total_exposure:
            return (
                False,
                f"Gross exposure {exposure_pct*100:.1f}% exceeds max {self.max_total_exposure*100:.1f}%",
            )

        return (True, "OK")

    def get_metrics(self) -> dict[str, float]:
        gross = sum(abs(p.market_value) for p in self.positions.values())
        net = sum(p.quantity * p.current_price for p in self.positions.values())
        total_unrealized = sum(p.unrealized_pnl for p in self.positions.values())

        return {
            "portfolio_value": self.portfolio_value,
            "initial_capital": self.initial_capital,
            "total_realized_pnl": self.total_realized_pnl,
            "total_unrealized_pnl": total_unrealized,
            "total_pnl": self.total_realized_pnl + total_unrealized,
            "gross_exposure": gross,
            "net_exposure": net,
            "max_drawdown": self.max_drawdown,
            "max_drawdown_pct": self.max_drawdown_pct,
            "portfolio_peak": self.portfolio_peak,
            "num_positions": float(len(self.positions)),
        }

    def get_positions(self) -> list[Position]:
        return list(self.positions.values())


# ── Factory ──────────────────────────────────────────────────

def create_risk_engine(
    initial_capital: float = 1_000_000.0,
    max_position_pct: float = 0.15,
    max_drawdown_limit: float = 10.0,
    max_total_exposure: float = 0.90,
    force_python: bool = False,
) -> PythonRiskEngine | Any:
    """
    Factory: return Rust engine if available, else Python fallback.
    """
    if RUST_AVAILABLE and not force_python:
        logger.info("⚡ Using Rust risk engine")
        return RustRiskEngine(
            initial_capital, max_position_pct,
            max_drawdown_limit, max_total_exposure,
        )
    logger.info("🐍 Using Python risk engine")
    return PythonRiskEngine(
        initial_capital, max_position_pct,
        max_drawdown_limit, max_total_exposure,
    )
