"""
ValueSwing Strategy — Mean Reversion
======================================
Entry: Price below 2σ Bollinger Band with RSI < 30.
Exit:  Return to SMA-20 (mean) or time-stop at 10 candles.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from loguru import logger

from src.strategy.trend_burst import StrategySignal


class ValueSwingStrategy:
    """
    Mean-reversion strategy for oversold NEPSE stocks.
    Works best in range-bound markets (NEUTRAL regime).
    """

    def __init__(
        self,
        bb_period: int = 20,
        bb_std: float = 2.0,
        rsi_period: int = 14,
        rsi_oversold: float = 30.0,
        rsi_overbought: float = 70.0,
        time_stop_candles: int = 10,
        max_position_pct: float = 0.10,
    ):
        self.bb_period = bb_period
        self.bb_std = bb_std
        self.rsi_period = rsi_period
        self.rsi_oversold = rsi_oversold
        self.rsi_overbought = rsi_overbought
        self.time_stop_candles = time_stop_candles
        self.max_position_pct = max_position_pct

    def evaluate(
        self,
        symbol: str,
        ohlcv: pd.DataFrame,
        in_position: bool = False,
        entry_price: float = 0.0,
        candles_held: int = 0,
    ) -> StrategySignal:
        """Evaluate ValueSwing signal for a symbol."""
        min_len = max(self.bb_period, self.rsi_period) + 5
        if len(ohlcv) < min_len:
            return StrategySignal(
                symbol=symbol, action="NO_SIGNAL", strategy="ValueSwing",
                price=0.0, reason="Insufficient data",
            )

        close = ohlcv["close"].values
        current_price = float(close[-1])

        # ── Bollinger Bands ──────────────────────────────
        sma = float(np.mean(close[-self.bb_period:]))
        std = float(np.std(close[-self.bb_period:]))
        lower_band = sma - self.bb_std * std
        upper_band = sma + self.bb_std * std

        # ── RSI ──────────────────────────────────────────
        rsi = self._compute_rsi(close, self.rsi_period)

        # ── Entry: Price below lower BB + RSI < 30 ───────
        if not in_position:
            if current_price < lower_band and rsi < self.rsi_oversold:
                stop_loss = current_price * 0.92  # 8% hard stop
                take_profit = sma  # Target: return to mean

                # Kelly-inspired sizing
                win_rate = 0.55  # Conservative estimate
                avg_win = (sma - current_price) / current_price
                avg_loss = 0.08
                kelly = (win_rate * avg_win - (1 - win_rate) * avg_loss) / avg_win
                quantity_pct = min(self.max_position_pct, max(0.02, kelly / 2))

                return StrategySignal(
                    symbol=symbol,
                    action="ENTER_LONG",
                    strategy="ValueSwing",
                    price=current_price,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    quantity_pct=quantity_pct,
                    confidence=0.65,
                    reason=(
                        f"Oversold: price {current_price:.2f} below "
                        f"lower BB ({lower_band:.2f}), RSI={rsi:.1f}"
                    ),
                    metadata={
                        "sma": sma,
                        "lower_band": lower_band,
                        "upper_band": upper_band,
                        "rsi": rsi,
                    },
                )

        # ── Exit Logic ───────────────────────────────────
        if in_position:
            # Mean reversion achieved
            if current_price >= sma:
                return StrategySignal(
                    symbol=symbol, action="EXIT", strategy="ValueSwing",
                    price=current_price,
                    reason=f"Mean reversion complete: price at SMA ({sma:.2f})",
                )

            # Time stop
            if candles_held >= self.time_stop_candles:
                return StrategySignal(
                    symbol=symbol, action="EXIT", strategy="ValueSwing",
                    price=current_price,
                    reason=f"Time stop: held for {candles_held} candles",
                )

            # Hard stop loss
            if entry_price > 0 and current_price < entry_price * 0.92:
                return StrategySignal(
                    symbol=symbol, action="EXIT", strategy="ValueSwing",
                    price=current_price,
                    reason="Stop loss hit (-8%)",
                )

        return StrategySignal(
            symbol=symbol, action="HOLD" if in_position else "NO_SIGNAL",
            strategy="ValueSwing", price=current_price,
        )

    @staticmethod
    def _compute_rsi(prices: np.ndarray, period: int) -> float:
        """Compute RSI (Relative Strength Index)."""
        deltas = np.diff(prices)
        gains = np.where(deltas > 0, deltas, 0.0)
        losses = np.where(deltas < 0, -deltas, 0.0)

        avg_gain = float(np.mean(gains[-period:]))
        avg_loss = float(np.mean(losses[-period:]))

        if avg_loss == 0:
            return 100.0
        rs = avg_gain / avg_loss
        return 100.0 - (100.0 / (1.0 + rs))
