"""
TrendBurst Strategy — Momentum Following
==========================================
Entry: Price breaks above 20-period high with volume > 2× average.
Exit:  Trailing stop at 2× ATR below entry.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger


@dataclass
class StrategySignal:
    """Output of a strategy module."""

    symbol: str
    action: str           # "ENTER_LONG", "EXIT", "HOLD", "NO_SIGNAL"
    strategy: str
    price: float
    stop_loss: float = 0.0
    take_profit: float = 0.0
    quantity_pct: float = 0.0  # % of portfolio to allocate
    confidence: float = 0.0
    reason: str = ""
    metadata: dict[str, Any] | None = None


class TrendBurstStrategy:
    """
    Momentum-following strategy for NEPSE.
    Designed for the "short burst" patterns common in
    Hydropower and Banking sectors.
    """

    def __init__(
        self,
        breakout_period: int = 20,
        volume_multiplier: float = 2.0,
        atr_period: int = 14,
        atr_stop_multiplier: float = 2.0,
        min_atr_pct: float = 0.01,
    ):
        self.breakout_period = breakout_period
        self.volume_multiplier = volume_multiplier
        self.atr_period = atr_period
        self.atr_stop_multiplier = atr_stop_multiplier
        self.min_atr_pct = min_atr_pct

    def evaluate(
        self,
        symbol: str,
        ohlcv: pd.DataFrame,
        in_position: bool = False,
        entry_price: float = 0.0,
    ) -> StrategySignal:
        """
        Evaluate TrendBurst signal.

        Args:
            symbol: Stock ticker
            ohlcv: DataFrame with columns [open, high, low, close, volume]
            in_position: Whether we already hold this stock
            entry_price: Entry price if in position

        Returns:
            StrategySignal with action
        """
        if len(ohlcv) < max(self.breakout_period, self.atr_period) + 5:
            return StrategySignal(
                symbol=symbol, action="NO_SIGNAL", strategy="TrendBurst",
                price=0.0, reason="Insufficient data",
            )

        close = ohlcv["close"].values
        high = ohlcv["high"].values
        low = ohlcv["low"].values
        volume = ohlcv["volume"].values
        current_price = float(close[-1])

        # ── Calculate ATR ────────────────────────────────
        tr = np.maximum(
            high[1:] - low[1:],
            np.maximum(
                np.abs(high[1:] - close[:-1]),
                np.abs(low[1:] - close[:-1]),
            ),
        )
        atr = float(np.mean(tr[-self.atr_period:]))
        atr_pct = atr / current_price if current_price > 0 else 0

        # ── Entry Logic ──────────────────────────────────
        if not in_position:
            # Breakout: price above 20-period high
            period_high = float(np.max(high[-self.breakout_period - 1:-1]))
            breakout = current_price > period_high

            # Volume confirmation
            avg_volume = float(np.mean(volume[-self.breakout_period:]))
            current_volume = float(volume[-1])
            volume_spike = (
                current_volume > avg_volume * self.volume_multiplier
                if avg_volume > 0
                else False
            )

            if breakout and volume_spike:
                stop_loss = current_price - self.atr_stop_multiplier * atr
                take_profit = current_price + 3 * atr  # 3:1 R:R target

                # Position size based on ATR (volatility-adjusted)
                risk_per_share = current_price - stop_loss
                quantity_pct = min(0.15, 0.02 / (risk_per_share / current_price))

                return StrategySignal(
                    symbol=symbol,
                    action="ENTER_LONG",
                    strategy="TrendBurst",
                    price=current_price,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    quantity_pct=quantity_pct,
                    confidence=0.7 if volume_spike else 0.5,
                    reason=(
                        f"Breakout above {self.breakout_period}-period high "
                        f"({period_high:.2f}) with {current_volume/avg_volume:.1f}x "
                        f"volume spike"
                    ),
                    metadata={
                        "period_high": period_high,
                        "volume_ratio": current_volume / avg_volume if avg_volume > 0 else 0,
                        "atr": atr,
                        "atr_pct": atr_pct,
                    },
                )

        # ── Exit Logic (Trailing Stop) ───────────────────
        if in_position and entry_price > 0:
            trailing_stop = current_price - self.atr_stop_multiplier * atr
            if current_price < trailing_stop or current_price < entry_price * 0.92:
                return StrategySignal(
                    symbol=symbol,
                    action="EXIT",
                    strategy="TrendBurst",
                    price=current_price,
                    reason=f"Trailing stop hit: {trailing_stop:.2f}",
                )

        return StrategySignal(
            symbol=symbol, action="HOLD" if in_position else "NO_SIGNAL",
            strategy="TrendBurst", price=current_price,
        )
