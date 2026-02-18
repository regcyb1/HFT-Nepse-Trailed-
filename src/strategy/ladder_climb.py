"""
LadderClimb Strategy — Floorsheet Anomaly Detection
=====================================================
Detects broker accumulation patterns from floorsheet data.
"Ladder" pattern: same broker buying in small increments
across multiple price levels → likely institutional accumulation.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from loguru import logger

from src.strategy.trend_burst import StrategySignal


@dataclass
class BrokerActivity:
    """Summarizes a broker's activity for a symbol."""

    broker_id: str
    symbol: str
    total_buy_qty: int = 0
    total_sell_qty: int = 0
    buy_transactions: int = 0
    sell_transactions: int = 0
    buy_price_levels: list[float] = field(default_factory=list)
    avg_buy_size: float = 0.0


@dataclass
class AccumulationSignal:
    """Detected accumulation/distribution pattern."""

    symbol: str
    pattern: str           # "ACCUMULATION", "DISTRIBUTION", "NONE"
    strength: float        # 0-1
    broker_id: str = ""
    broker_share_pct: float = 0.0
    price_ladder_depth: int = 0
    message: str = ""


class LadderClimbStrategy:
    """
    Analyzes floorsheet data to detect broker accumulation.

    Signals:
    - Single broker >15% of daily volume → Accumulation flag
    - "Ladder" buying: small lots across 5+ price levels → Strong accumulation
    - Reverse: single broker selling >15% → Distribution flag
    """

    def __init__(
        self,
        volume_threshold_pct: float = 0.15,
        ladder_min_levels: int = 5,
        ladder_max_lot_ratio: float = 0.3,
    ):
        self.volume_threshold_pct = volume_threshold_pct
        self.ladder_min_levels = ladder_min_levels
        self.ladder_max_lot_ratio = ladder_max_lot_ratio

    # ── Floorsheet Analysis ──────────────────────────────────

    def analyze_floorsheet(
        self,
        symbol: str,
        floorsheet: list[dict[str, Any]],
    ) -> AccumulationSignal:
        """
        Analyze floorsheet data for accumulation/distribution patterns.

        Args:
            symbol: Stock ticker
            floorsheet: List of floorsheet entries with keys:
                - buyer_broker: str
                - seller_broker: str
                - quantity: int
                - rate: float

        Returns:
            AccumulationSignal
        """
        if not floorsheet:
            return AccumulationSignal(
                symbol=symbol, pattern="NONE", strength=0.0,
                message="No floorsheet data",
            )

        # Aggregate by broker
        broker_buys: dict[str, BrokerActivity] = defaultdict(
            lambda: BrokerActivity(broker_id="", symbol=symbol)
        )
        broker_sells: dict[str, int] = defaultdict(int)
        total_volume = 0

        for entry in floorsheet:
            qty = int(entry.get("quantity", 0))
            rate = float(entry.get("rate", 0))
            buyer = str(entry.get("buyer_broker", ""))
            seller = str(entry.get("seller_broker", ""))
            total_volume += qty

            if buyer:
                ba = broker_buys[buyer]
                ba.broker_id = buyer
                ba.total_buy_qty += qty
                ba.buy_transactions += 1
                ba.buy_price_levels.append(rate)

            if seller:
                broker_sells[seller] += qty

        if total_volume == 0:
            return AccumulationSignal(
                symbol=symbol, pattern="NONE", strength=0.0
            )

        # ── Check for dominant buyer ─────────────────────
        for broker_id, activity in broker_buys.items():
            share_pct = activity.total_buy_qty / total_volume

            if share_pct >= self.volume_threshold_pct:
                # Check for ladder pattern
                unique_levels = len(set(
                    round(p, 1) for p in activity.buy_price_levels
                ))
                avg_lot = (
                    activity.total_buy_qty / activity.buy_transactions
                    if activity.buy_transactions > 0
                    else 0
                )
                max_possible_lot = total_volume * self.ladder_max_lot_ratio

                is_ladder = (
                    unique_levels >= self.ladder_min_levels
                    and avg_lot < max_possible_lot
                )

                strength = min(1.0, share_pct / self.volume_threshold_pct)
                if is_ladder:
                    strength = min(1.0, strength * 1.3)

                return AccumulationSignal(
                    symbol=symbol,
                    pattern="ACCUMULATION",
                    strength=strength,
                    broker_id=broker_id,
                    broker_share_pct=share_pct,
                    price_ladder_depth=unique_levels,
                    message=(
                        f"🔍 Broker {broker_id} accumulating {symbol}: "
                        f"{share_pct:.1%} of daily volume "
                        f"across {unique_levels} price levels "
                        f"({'LADDER' if is_ladder else 'BLOCK'})"
                    ),
                )

        # ── Check for dominant seller ────────────────────
        for broker_id, sell_qty in broker_sells.items():
            share_pct = sell_qty / total_volume
            if share_pct >= self.volume_threshold_pct:
                return AccumulationSignal(
                    symbol=symbol,
                    pattern="DISTRIBUTION",
                    strength=min(1.0, share_pct / self.volume_threshold_pct),
                    broker_id=broker_id,
                    broker_share_pct=share_pct,
                    message=(
                        f"📤 Broker {broker_id} distributing {symbol}: "
                        f"{share_pct:.1%} of daily volume"
                    ),
                )

        return AccumulationSignal(
            symbol=symbol, pattern="NONE", strength=0.0,
            message="No significant broker pattern detected",
        )

    # ── Strategy Evaluation ──────────────────────────────────

    def evaluate(
        self,
        symbol: str,
        floorsheet: list[dict[str, Any]],
        current_price: float,
        in_position: bool = False,
    ) -> StrategySignal:
        """Convert floorsheet analysis into a trading signal."""
        signal = self.analyze_floorsheet(symbol, floorsheet)

        if signal.pattern == "ACCUMULATION" and signal.strength > 0.7:
            if not in_position:
                return StrategySignal(
                    symbol=symbol,
                    action="ENTER_LONG",
                    strategy="LadderClimb",
                    price=current_price,
                    stop_loss=current_price * 0.92,
                    take_profit=current_price * 1.15,
                    quantity_pct=0.08,
                    confidence=signal.strength,
                    reason=signal.message,
                    metadata={
                        "broker_id": signal.broker_id,
                        "broker_share": signal.broker_share_pct,
                        "ladder_depth": signal.price_ladder_depth,
                    },
                )

        if signal.pattern == "DISTRIBUTION" and signal.strength > 0.7:
            if in_position:
                return StrategySignal(
                    symbol=symbol,
                    action="EXIT",
                    strategy="LadderClimb",
                    price=current_price,
                    reason=signal.message,
                )

        return StrategySignal(
            symbol=symbol,
            action="HOLD" if in_position else "NO_SIGNAL",
            strategy="LadderClimb",
            price=current_price,
        )
