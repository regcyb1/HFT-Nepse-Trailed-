"""
NEPSE Circuit Breaker Guardrails
=================================
Hard-coded logic for index-based circuit breakers (4%, 5%, 6% halts)
and individual scrip daily price limits (10%). The system MUST
pause all operations during halts.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum

from loguru import logger


class HaltLevel(str, Enum):
    """Circuit breaker trigger levels."""

    NONE = "NONE"
    LEVEL_1 = "LEVEL_1"  # 4% — 15 minute halt
    LEVEL_2 = "LEVEL_2"  # 5% — 15 minute halt
    LEVEL_3 = "LEVEL_3"  # 6% — trading suspended for the day


@dataclass(frozen=True)
class HaltStatus:
    """Current halt status of the market."""

    halted: bool
    level: HaltLevel
    trigger_pct: float = 0.0
    resume_at: datetime | None = None
    suspended_for_day: bool = False
    message: str = ""


@dataclass(frozen=True)
class ScripLimitStatus:
    """Whether an individual scrip has hit its daily price limit."""

    symbol: str
    at_upper_limit: bool
    at_lower_limit: bool
    change_pct: float
    message: str = ""


class CircuitBreaker:
    """
    NEPSE circuit breaker implementation.

    Index-level halts:
    - Level 1: ±4% → 15 minute halt
    - Level 2: ±5% → 15 minute halt
    - Level 3: ±6% → trading suspended for the day

    Scrip-level limits:
    - ±10% daily price movement cap
    """

    # Circuit breaker thresholds
    INDEX_THRESHOLDS = [
        (0.04, HaltLevel.LEVEL_1, 15),   # 4% → 15 min halt
        (0.05, HaltLevel.LEVEL_2, 15),   # 5% → 15 min halt
        (0.06, HaltLevel.LEVEL_3, None), # 6% → day suspension
    ]

    SCRIP_DAILY_LIMIT = 0.10  # 10%

    def __init__(self) -> None:
        self._current_halt: HaltStatus = HaltStatus(
            halted=False, level=HaltLevel.NONE
        )
        self._halted_scrips: dict[str, ScripLimitStatus] = {}

    # ── Index-Level Circuit Breaker ──────────────────────────

    def check_index(
        self,
        current_index: float,
        prev_close: float,
    ) -> HaltStatus:
        """
        Check if index movement triggers a circuit breaker.

        Args:
            current_index: Current NEPSE index value
            prev_close: Previous day's closing index value

        Returns:
            HaltStatus indicating whether trading should be halted
        """
        if prev_close <= 0:
            return HaltStatus(halted=False, level=HaltLevel.NONE)

        change_pct = abs(current_index - prev_close) / prev_close
        direction = "up" if current_index > prev_close else "down"

        # Check thresholds from highest to lowest
        for threshold, level, halt_minutes in reversed(self.INDEX_THRESHOLDS):
            if change_pct >= threshold:
                if halt_minutes is None:
                    # Level 3: Day suspension
                    self._current_halt = HaltStatus(
                        halted=True,
                        level=level,
                        trigger_pct=change_pct,
                        suspended_for_day=True,
                        message=(
                            f"🚨 CIRCUIT BREAKER {level.value}: "
                            f"Index {direction} {change_pct:.1%} "
                            f"(threshold: {threshold:.0%}). "
                            f"TRADING SUSPENDED FOR THE DAY."
                        ),
                    )
                else:
                    resume_at = datetime.now(timezone.utc) + timedelta(
                        minutes=halt_minutes
                    )
                    self._current_halt = HaltStatus(
                        halted=True,
                        level=level,
                        trigger_pct=change_pct,
                        resume_at=resume_at,
                        message=(
                            f"⚠️ CIRCUIT BREAKER {level.value}: "
                            f"Index {direction} {change_pct:.1%} "
                            f"(threshold: {threshold:.0%}). "
                            f"Halt for {halt_minutes} minutes. "
                            f"Resume at {resume_at.strftime('%H:%M:%S')}."
                        ),
                    )

                logger.critical(self._current_halt.message)
                return self._current_halt

        # No halt triggered
        self._current_halt = HaltStatus(
            halted=False, level=HaltLevel.NONE
        )
        return self._current_halt

    # ── Scrip-Level Price Limit ──────────────────────────────

    def check_scrip(
        self,
        symbol: str,
        current_price: float,
        prev_close: float,
    ) -> ScripLimitStatus:
        """
        Check if an individual scrip has hit its 10% daily price limit.

        Returns:
            ScripLimitStatus indicating limit status
        """
        if prev_close <= 0:
            return ScripLimitStatus(
                symbol=symbol,
                at_upper_limit=False,
                at_lower_limit=False,
                change_pct=0.0,
            )

        change_pct = (current_price - prev_close) / prev_close

        at_upper = change_pct >= self.SCRIP_DAILY_LIMIT
        at_lower = change_pct <= -self.SCRIP_DAILY_LIMIT

        status = ScripLimitStatus(
            symbol=symbol,
            at_upper_limit=at_upper,
            at_lower_limit=at_lower,
            change_pct=change_pct,
            message=(
                f"{'🔒 UPPER LIMIT' if at_upper else ''}"
                f"{'🔒 LOWER LIMIT' if at_lower else ''}"
                f"{'' if not (at_upper or at_lower) else f' {symbol}: {change_pct:.1%}'}"
            ),
        )

        if at_upper or at_lower:
            self._halted_scrips[symbol] = status
            logger.warning(
                f"🔒 {symbol} at {'upper' if at_upper else 'lower'} "
                f"circuit limit: {change_pct:.1%}"
            )

        return status

    # ── Query Methods ────────────────────────────────────────

    @property
    def is_market_halted(self) -> bool:
        """Check if market is currently halted."""
        if not self._current_halt.halted:
            return False

        # Check if halt has expired
        if (
            self._current_halt.resume_at
            and datetime.now(timezone.utc) > self._current_halt.resume_at
        ):
            logger.info("✅ Circuit breaker halt expired — market resuming")
            self._current_halt = HaltStatus(
                halted=False, level=HaltLevel.NONE
            )
            return False

        return self._current_halt.halted

    @property
    def current_halt(self) -> HaltStatus:
        return self._current_halt

    def is_scrip_at_limit(self, symbol: str) -> bool:
        """Check if a specific scrip is at its daily limit."""
        status = self._halted_scrips.get(symbol)
        if status:
            return status.at_upper_limit or status.at_lower_limit
        return False

    def should_block_order(
        self, symbol: str, side: str = "BUY"
    ) -> tuple[bool, str]:
        """
        Master check: should we block an order?

        Returns:
            (blocked: bool, reason: str)
        """
        # Check index-level halt
        if self.is_market_halted:
            return True, f"Market halted: {self._current_halt.message}"

        # Check if day is suspended
        if self._current_halt.suspended_for_day:
            return True, "Trading suspended for the day (Level 3 CB)"

        # Check scrip limit
        scrip_status = self._halted_scrips.get(symbol)
        if scrip_status:
            if side == "BUY" and scrip_status.at_upper_limit:
                return True, f"{symbol} at upper circuit limit (+10%)"
            if side == "SELL" and scrip_status.at_lower_limit:
                return True, f"{symbol} at lower circuit limit (-10%)"

        return False, "OK"

    def reset_daily(self) -> None:
        """Reset all circuit breaker states (call at start of each trading day)."""
        self._current_halt = HaltStatus(halted=False, level=HaltLevel.NONE)
        self._halted_scrips.clear()
        logger.info("🔄 Circuit breakers reset for new trading day")


# ── CLI Test ─────────────────────────────────────────────────


def _test() -> None:
    cb = CircuitBreaker()

    # Simulate index movements
    prev_close = 2000.0

    # Normal movement (2%)
    status = cb.check_index(2040.0, prev_close)
    logger.info(f"2% up: halted={status.halted}")

    # Level 1 (4%)
    status = cb.check_index(2080.0, prev_close)
    logger.info(f"4% up: halted={status.halted}, level={status.level}")

    # Level 3 (6%)
    status = cb.check_index(2120.0, prev_close)
    logger.info(f"6% up: halted={status.halted}, suspended={status.suspended_for_day}")

    # Scrip limit
    scrip = cb.check_scrip("NABIL", 1100.0, 1000.0)
    logger.info(f"NABIL: upper={scrip.at_upper_limit}")

    # Order blocking
    blocked, reason = cb.should_block_order("NABIL", "BUY")
    logger.info(f"Block NABIL BUY: {blocked} — {reason}")


if __name__ == "__main__":
    _test()
