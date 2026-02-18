"""
Soft Risk Level Engine
======================
NEPSE-specific slippage and fill management.
"Soft" levels are buffer zones around target prices
where the system adjusts order parameters.

Risk Level tiers:
- GREEN:  Slippage < 0.3% — execute at market
- YELLOW: Slippage 0.3-1.0% — reduce quantity, use limit
- RED:    Slippage > 1.0% — reject order
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from loguru import logger


class RiskLevel(str, Enum):
    GREEN = "GREEN"
    YELLOW = "YELLOW"
    RED = "RED"


@dataclass
class SlippageAssessment:
    """Result of slippage analysis for an order."""

    symbol: str
    risk_level: RiskLevel
    estimated_slippage_pct: float
    adjusted_quantity: int
    adjusted_price: float
    use_limit_order: bool
    max_loss_amount: float = 0.0
    reason: str = ""


class SoftRiskEngine:
    """
    Real-time slippage assessment for order execution.
    Uses current order book depth and recent trade data
    to estimate fill quality.
    """

    def __init__(
        self,
        green_threshold: float = 0.003,   # 0.3%
        yellow_threshold: float = 0.010,  # 1.0%
        max_position_pct: float = 0.15,   # 15% of portfolio
        max_single_order_pct: float = 0.05,  # 5% of portfolio per order
    ):
        self.green_threshold = green_threshold
        self.yellow_threshold = yellow_threshold
        self.max_position_pct = max_position_pct
        self.max_single_order_pct = max_single_order_pct

    def assess(
        self,
        symbol: str,
        side: str,
        target_price: float,
        quantity: int,
        current_ltp: float,
        avg_daily_volume: int = 0,
        portfolio_value: float = 0.0,
        current_position_value: float = 0.0,
    ) -> SlippageAssessment:
        """
        Assess slippage risk for a proposed order.

        Returns:
            SlippageAssessment with risk level and adjustments
        """
        if target_price <= 0 or current_ltp <= 0:
            return SlippageAssessment(
                symbol=symbol,
                risk_level=RiskLevel.RED,
                estimated_slippage_pct=0.0,
                adjusted_quantity=0,
                adjusted_price=0.0,
                use_limit_order=True,
                reason="Invalid price data",
            )

        # ── Estimate slippage ────────────────────────────
        price_gap_pct = abs(target_price - current_ltp) / current_ltp

        # Volume impact: large orders relative to daily volume
        # increase expected slippage
        volume_impact = 0.0
        if avg_daily_volume > 0:
            volume_ratio = quantity / avg_daily_volume
            volume_impact = volume_ratio * 0.05  # 5% per 100% of daily volume
        else:
            volume_impact = 0.005  # Default 0.5% when no volume data

        estimated_slippage = price_gap_pct + volume_impact

        # ── Determine risk level ─────────────────────────
        if estimated_slippage <= self.green_threshold:
            risk_level = RiskLevel.GREEN
        elif estimated_slippage <= self.yellow_threshold:
            risk_level = RiskLevel.YELLOW
        else:
            risk_level = RiskLevel.RED

        # ── Adjustments ──────────────────────────────────
        adjusted_qty = quantity
        adjusted_price = target_price
        use_limit = False

        if risk_level == RiskLevel.YELLOW:
            # Reduce quantity by 30% and use limit order
            adjusted_qty = max(1, int(quantity * 0.7))
            use_limit = True
            adjusted_price = target_price  # Keep target, but use limit

            logger.warning(
                f"⚠️ YELLOW risk for {symbol}: "
                f"slippage {estimated_slippage:.2%}, "
                f"qty {quantity} → {adjusted_qty}"
            )

        elif risk_level == RiskLevel.RED:
            # Reject the order
            adjusted_qty = 0
            logger.error(
                f"🔴 RED risk for {symbol}: "
                f"slippage {estimated_slippage:.2%} exceeds threshold. "
                f"Order REJECTED."
            )

        # ── Portfolio concentration check ────────────────
        if portfolio_value > 0 and risk_level != RiskLevel.RED:
            order_value = adjusted_qty * adjusted_price
            order_pct = order_value / portfolio_value

            # Position limit check
            new_position = current_position_value + order_value
            position_pct = new_position / portfolio_value

            if order_pct > self.max_single_order_pct:
                max_qty = int(
                    (portfolio_value * self.max_single_order_pct)
                    / adjusted_price
                )
                adjusted_qty = min(adjusted_qty, max(1, max_qty))
                logger.info(
                    f"📊 Order size capped: {symbol} qty → {adjusted_qty} "
                    f"(max {self.max_single_order_pct:.0%} of portfolio)"
                )

            if position_pct > self.max_position_pct:
                headroom = (
                    portfolio_value * self.max_position_pct
                    - current_position_value
                )
                if headroom <= 0:
                    adjusted_qty = 0
                    risk_level = RiskLevel.RED
                    logger.warning(
                        f"🔴 Position limit reached for {symbol}"
                    )
                else:
                    adjusted_qty = min(
                        adjusted_qty, max(1, int(headroom / adjusted_price))
                    )

        max_loss = adjusted_qty * adjusted_price * estimated_slippage

        return SlippageAssessment(
            symbol=symbol,
            risk_level=risk_level,
            estimated_slippage_pct=estimated_slippage,
            adjusted_quantity=adjusted_qty,
            adjusted_price=adjusted_price,
            use_limit_order=use_limit,
            max_loss_amount=max_loss,
            reason=(
                f"{risk_level.value}: est. slippage {estimated_slippage:.2%}, "
                f"adj qty={adjusted_qty}, "
                f"{'LIMIT' if use_limit else 'MARKET'} order"
            ),
        )
