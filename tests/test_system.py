"""
NEPSE Trading System — Comprehensive Test Suite
=================================================
Tests all core modules WITHOUT requiring Docker, Redis,
TimescaleDB, or NaasaX credentials.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ═══════════════════════════════════════════════════════════
# 1. Settings & Configuration Tests
# ═══════════════════════════════════════════════════════════

class TestSettings:
    """Test configuration loading."""

    def test_settings_load(self):
        from config.settings import get_settings
        settings = get_settings()
        assert settings is not None
        assert settings.risk.max_position_pct == 0.15

    def test_naasax_demo_mode(self):
        from config.settings import get_settings
        settings = get_settings()
        # With demo/empty credentials, is_live should be False
        assert not settings.naasax.is_live

    def test_risk_defaults(self):
        from config.settings import get_settings
        settings = get_settings()
        assert settings.risk.max_drawdown_pct == 10.0
        assert settings.risk.stop_loss_pct == 0.08
        assert settings.risk.max_portfolio_value == 1_000_000.0


# ═══════════════════════════════════════════════════════════
# 2. Circuit Breaker Tests (SAFETY CRITICAL)
# ═══════════════════════════════════════════════════════════

class TestCircuitBreaker:
    """Test NEPSE circuit breaker guardrails."""

    def setup_method(self):
        from src.strategy.circuit_breaker import CircuitBreaker
        self.cb = CircuitBreaker()

    def test_no_halt_normal_movement(self):
        """2% move should NOT trigger halt."""
        status = self.cb.check_index(2040.0, 2000.0)
        assert not status.halted

    def test_level_1_halt_at_4pct(self):
        """4% move MUST trigger Level 1 halt."""
        status = self.cb.check_index(2080.0, 2000.0)
        assert status.halted
        assert status.level.value == "LEVEL_1"
        assert not status.suspended_for_day

    def test_level_2_halt_at_5pct(self):
        """5% move MUST trigger Level 2 halt."""
        status = self.cb.check_index(2100.0, 2000.0)
        assert status.halted
        assert status.level.value == "LEVEL_2"

    def test_level_3_suspension_at_6pct(self):
        """6% move MUST suspend trading for the day."""
        status = self.cb.check_index(2120.0, 2000.0)
        assert status.halted
        assert status.level.value == "LEVEL_3"
        assert status.suspended_for_day

    def test_downside_halt(self):
        """Halts work in both directions."""
        status = self.cb.check_index(1920.0, 2000.0)  # -4%
        assert status.halted

    def test_scrip_upper_limit(self):
        """10% scrip limit triggers upper lock."""
        scrip = self.cb.check_scrip("NABIL", 1100.0, 1000.0)
        assert scrip.at_upper_limit
        assert not scrip.at_lower_limit

    def test_scrip_lower_limit(self):
        """-10% scrip limit triggers lower lock."""
        scrip = self.cb.check_scrip("NABIL", 900.0, 1000.0)
        assert not scrip.at_upper_limit
        assert scrip.at_lower_limit

    def test_scrip_within_limits(self):
        """5% move should NOT trigger limit."""
        scrip = self.cb.check_scrip("NABIL", 1050.0, 1000.0)
        assert not scrip.at_upper_limit
        assert not scrip.at_lower_limit

    def test_order_blocking_on_halt(self):
        """Orders MUST be blocked during market halt."""
        self.cb.check_index(2120.0, 2000.0)  # Trigger L3
        blocked, reason = self.cb.should_block_order("NABIL", "BUY")
        assert blocked

    def test_order_allowed_normal(self):
        """Orders allowed when no halt."""
        blocked, reason = self.cb.should_block_order("NABIL", "BUY")
        assert not blocked

    def test_daily_reset(self):
        """Reset clears all states."""
        self.cb.check_index(2120.0, 2000.0)
        self.cb.check_scrip("NABIL", 1100.0, 1000.0)
        self.cb.reset_daily()
        assert not self.cb.is_market_halted
        assert not self.cb.is_scrip_at_limit("NABIL")


# ═══════════════════════════════════════════════════════════
# 3. Order Manager Tests
# ═══════════════════════════════════════════════════════════

class TestOrderManager:
    """Test order lifecycle state machine."""

    def setup_method(self):
        from src.execution.order_manager import OrderManager, OrderSide
        self.om = OrderManager()
        self.order = self.om.create_order(
            symbol="NABIL", side=OrderSide.BUY,
            quantity=100, price=1000.0, strategy="test",
        )

    def test_order_creation(self):
        assert self.order.state.value == "PENDING"
        assert self.order.quantity == 100

    def test_valid_transition_pending_to_submitted(self):
        from src.execution.order_manager import OrderState
        self.om.transition(self.order.id, OrderState.SUBMITTED)
        assert self.order.state == OrderState.SUBMITTED

    def test_valid_transition_submitted_to_filled(self):
        from src.execution.order_manager import OrderState
        self.om.transition(self.order.id, OrderState.SUBMITTED)
        self.om.transition(
            self.order.id, OrderState.FILLED,
            filled_quantity=100, filled_price=1005.0,
        )
        assert self.order.state == OrderState.FILLED
        assert self.order.filled_price == 1005.0

    def test_invalid_transition_rejected(self):
        from src.execution.order_manager import OrderState
        with pytest.raises(ValueError):
            self.om.transition(self.order.id, OrderState.FILLED)

    def test_active_orders(self):
        active = self.om.get_active_orders()
        assert len(active) == 1
        assert active[0].id == self.order.id

    def test_position_computation(self):
        from src.execution.order_manager import OrderState
        self.om.transition(self.order.id, OrderState.SUBMITTED)
        self.om.transition(
            self.order.id, OrderState.FILLED,
            filled_quantity=100, filled_price=1000.0,
        )
        pos = self.om.get_position("NABIL")
        assert pos["net_quantity"] == 100
        assert pos["is_long"]

    def test_stop_loss_trigger(self):
        from src.execution.order_manager import OrderState
        self.order.stop_loss = 950.0
        self.om.transition(self.order.id, OrderState.SUBMITTED)
        self.om.transition(
            self.order.id, OrderState.FILLED,
            filled_quantity=100, filled_price=1000.0,
        )
        triggered = self.om.check_stops("NABIL", 940.0)
        assert len(triggered) == 1

    def test_take_profit_trigger(self):
        from src.execution.order_manager import OrderState
        self.order.take_profit = 1100.0
        self.om.transition(self.order.id, OrderState.SUBMITTED)
        self.om.transition(
            self.order.id, OrderState.FILLED,
            filled_quantity=100, filled_price=1000.0,
        )
        triggered = self.om.check_stops("NABIL", 1150.0)
        assert len(triggered) == 1


# ═══════════════════════════════════════════════════════════
# 4. Soft Risk Engine Tests
# ═══════════════════════════════════════════════════════════

class TestSoftRiskEngine:
    """Test slippage assessment."""

    def setup_method(self):
        from src.execution.soft_risk import SoftRiskEngine
        self.sre = SoftRiskEngine()

    def test_green_risk_low_slippage(self):
        result = self.sre.assess(
            symbol="NABIL", side="BUY", target_price=1000.0,
            quantity=10, current_ltp=1001.0, avg_daily_volume=100000,
        )
        assert result.risk_level.value == "GREEN"
        assert result.adjusted_quantity == 10

    def test_red_risk_high_slippage(self):
        result = self.sre.assess(
            symbol="NABIL", side="BUY", target_price=1000.0,
            quantity=50000, current_ltp=1050.0, avg_daily_volume=10000,
        )
        assert result.risk_level.value == "RED"
        assert result.adjusted_quantity == 0

    def test_portfolio_concentration_cap(self):
        result = self.sre.assess(
            symbol="NABIL", side="BUY", target_price=1000.0,
            quantity=1000, current_ltp=1000.0, avg_daily_volume=100000,
            portfolio_value=100000, current_position_value=0,
        )
        # Should cap at 5% of portfolio = 5 shares
        assert result.adjusted_quantity <= 50

    def test_invalid_price_rejected(self):
        result = self.sre.assess(
            symbol="NABIL", side="BUY", target_price=0,
            quantity=100, current_ltp=1000.0,
        )
        assert result.risk_level.value == "RED"


# ═══════════════════════════════════════════════════════════
# 5. Strategy Tests
# ═══════════════════════════════════════════════════════════

class TestTrendBurstStrategy:
    """Test momentum breakout strategy."""

    def setup_method(self):
        from src.strategy.trend_burst import TrendBurstStrategy
        self.strategy = TrendBurstStrategy()

    def _make_ohlcv(self, close_prices):
        n = len(close_prices)
        return pd.DataFrame({
            "open": close_prices,
            "high": [p * 1.01 for p in close_prices],
            "low": [p * 0.99 for p in close_prices],
            "close": close_prices,
            "volume": [1000] * n,
        })

    def test_insufficient_data(self):
        df = self._make_ohlcv([100.0] * 10)
        signal = self.strategy.evaluate("TEST", df)
        assert signal.action == "NO_SIGNAL"
        assert "Insufficient" in signal.reason

    def test_no_signal_flat_market(self):
        # Flat prices = no breakout
        prices = [100.0] * 30
        df = self._make_ohlcv(prices)
        signal = self.strategy.evaluate("TEST", df)
        assert signal.action in ("NO_SIGNAL", "HOLD")

    def test_breakout_with_volume(self):
        # Simulate breakout: price at 100 for 20 periods then jumps to 110
        prices = [100.0] * 25 + [110.0]
        volumes = [1000] * 25 + [5000]
        df = pd.DataFrame({
            "open": prices,
            "high": [p * 1.01 for p in prices],
            "low": [p * 0.99 for p in prices],
            "close": prices,
            "volume": volumes,
        })
        signal = self.strategy.evaluate("TEST", df)
        assert signal.action == "ENTER_LONG"
        assert signal.confidence > 0


class TestValueSwingStrategy:
    """Test mean-reversion strategy."""

    def setup_method(self):
        from src.strategy.value_swing import ValueSwingStrategy
        self.strategy = ValueSwingStrategy()

    def test_exit_at_mean(self):
        """Should exit when price returns to SMA."""
        prices = [100.0] * 30
        df = pd.DataFrame({
            "open": prices, "high": prices, "low": prices,
            "close": prices, "volume": [1000] * 30,
        })
        signal = self.strategy.evaluate(
            "TEST", df, in_position=True, entry_price=90.0
        )
        assert signal.action == "EXIT"

    def test_time_stop(self):
        """Should exit after N candles held."""
        prices = [90.0] * 30
        df = pd.DataFrame({
            "open": prices, "high": prices, "low": prices,
            "close": prices, "volume": [1000] * 30,
        })
        signal = self.strategy.evaluate(
            "TEST", df, in_position=True, entry_price=95.0, candles_held=15
        )
        assert signal.action == "EXIT"


# ═══════════════════════════════════════════════════════════
# 6. Risk Engine Tests (Python Fallback)
# ═══════════════════════════════════════════════════════════

class TestPythonRiskEngine:
    """Test Python fallback risk engine."""

    def setup_method(self):
        from src.risk.engine import PythonRiskEngine
        self.engine = PythonRiskEngine(
            initial_capital=1_000_000.0,
            max_position_pct=0.15,
            max_drawdown_limit=10.0,
            max_total_exposure=0.90,
        )

    def test_initial_state(self):
        metrics = self.engine.get_metrics()
        assert metrics["portfolio_value"] == 1_000_000.0
        assert metrics["num_positions"] == 0
        assert metrics["max_drawdown"] == 0.0

    def test_buy_position(self):
        self.engine.update_position("NABIL", 100, 1000.0, is_buy=True)
        positions = self.engine.get_positions()
        assert len(positions) == 1
        assert positions[0].symbol == "NABIL"
        assert positions[0].quantity == 100

    def test_pnl_calculation(self):
        self.engine.update_position("NABIL", 100, 1000.0, is_buy=True)
        self.engine.tick_update({"NABIL": 1100.0})
        metrics = self.engine.get_metrics()
        assert metrics["total_unrealized_pnl"] == 10000.0  # 100 * 100

    def test_sell_realizes_pnl(self):
        self.engine.update_position("NABIL", 100, 1000.0, is_buy=True)
        self.engine.update_position("NABIL", 50, 1100.0, is_buy=False)
        metrics = self.engine.get_metrics()
        assert metrics["total_realized_pnl"] == 5000.0  # 50 * 100

    def test_drawdown_tracking(self):
        self.engine.update_position("NABIL", 100, 1000.0, is_buy=True)
        self.engine.tick_update({"NABIL": 1500.0})  # Portfolio goes up
        self.engine.tick_update({"NABIL": 900.0})   # Then drops
        metrics = self.engine.get_metrics()
        assert metrics["max_drawdown"] > 0

    def test_order_check_passes(self):
        allowed, reason = self.engine.check_order("NABIL", 100, 1000.0)
        assert allowed  # 100k is 10% of 1M < 15% limit

    def test_order_check_concentration_fail(self):
        allowed, reason = self.engine.check_order("NABIL", 2000, 1000.0)
        assert not allowed  # 2M > 15% of 1M

    def test_flat_position_removed(self):
        self.engine.update_position("NABIL", 100, 1000.0, is_buy=True)
        self.engine.update_position("NABIL", 100, 1100.0, is_buy=False)
        assert len(self.engine.get_positions()) == 0

    def test_factory_returns_python(self):
        from src.risk.engine import create_risk_engine
        engine = create_risk_engine(force_python=True)
        assert isinstance(engine, type(self.engine))


# ═══════════════════════════════════════════════════════════
# 7. LadderClimb Strategy Tests
# ═══════════════════════════════════════════════════════════

class TestLadderClimbStrategy:
    """Test floorsheet anomaly detection."""

    def setup_method(self):
        from src.strategy.ladder_climb import LadderClimbStrategy
        self.strategy = LadderClimbStrategy()

    def test_accumulation_detection(self):
        """Single broker buying >15% of volume should flag accumulation."""
        floorsheet = []
        for i in range(20):
            floorsheet.append({
                "buyer_broker": "BROKER_A",
                "seller_broker": f"BROKER_{i}",
                "quantity": 100,
                "rate": 1000.0 + i,
            })
        # Add some noise from other brokers
        for i in range(10):
            floorsheet.append({
                "buyer_broker": f"BROKER_{i+20}",
                "seller_broker": f"BROKER_{i+30}",
                "quantity": 50,
                "rate": 1000.0,
            })

        result = self.strategy.analyze_floorsheet("TEST", floorsheet)
        assert result.pattern == "ACCUMULATION"
        assert result.broker_id == "BROKER_A"

    def test_no_pattern_balanced(self):
        """Balanced buying across many brokers = no pattern."""
        floorsheet = []
        for i in range(30):
            floorsheet.append({
                "buyer_broker": f"BROKER_{i}",
                "seller_broker": f"BROKER_{i+30}",
                "quantity": 100,
                "rate": 1000.0,
            })

        result = self.strategy.analyze_floorsheet("TEST", floorsheet)
        assert result.pattern == "NONE"

    def test_empty_floorsheet(self):
        result = self.strategy.analyze_floorsheet("TEST", [])
        assert result.pattern == "NONE"


# ═══════════════════════════════════════════════════════════
# 8. NEPSE Client Tests (Offline-Safe)
# ═══════════════════════════════════════════════════════════

class TestNepseClient:
    """Test NEPSE API client (network calls may fail gracefully)."""

    def test_client_creation(self):
        from src.data.nepse_client import NepseClient
        client = NepseClient()
        assert client is not None

    def test_price_verification_logic(self):
        from src.data.nepse_client import NepseClient
        client = NepseClient()
        # Self-verification should pass with same price
        assert client.verify_price("TEST", 100.0, tolerance=0.5)


# ═══════════════════════════════════════════════════════════
# 9. Execution Coordinator Tests (Dry Run)
# ═══════════════════════════════════════════════════════════

class TestExecutionCoordinator:
    """Test the execution pipeline in dry-run mode."""

    def setup_method(self):
        from src.execution.coordinator import ExecutionCoordinator
        self.coord = ExecutionCoordinator(dry_run=True)

    @pytest.mark.asyncio
    async def test_no_signal_ignored(self):
        from src.strategy.trend_burst import StrategySignal
        signal = StrategySignal(
            symbol="TEST", action="NO_SIGNAL",
            strategy="test", price=100.0,
        )
        result = await self.coord.execute_signal(signal)
        assert result is None

    @pytest.mark.asyncio
    async def test_enter_long_dry_run(self):
        from src.strategy.trend_burst import StrategySignal
        signal = StrategySignal(
            symbol="TEST", action="ENTER_LONG",
            strategy="test", price=1000.0,
            stop_loss=950.0, take_profit=1100.0,
            quantity_pct=0.05, confidence=0.8,
        )
        result = await self.coord.execute_signal(
            signal, portfolio_value=1_000_000,
        )
        assert result is not None
        assert result.state.value == "FILLED"
        assert result.strategy == "test"

    @pytest.mark.asyncio
    async def test_circuit_breaker_blocks(self):
        from src.strategy.trend_burst import StrategySignal
        # Trigger CB
        self.coord.circuit_breaker.check_index(2120.0, 2000.0)
        signal = StrategySignal(
            symbol="TEST", action="ENTER_LONG",
            strategy="test", price=1000.0, quantity_pct=0.05,
        )
        result = await self.coord.execute_signal(signal, portfolio_value=1_000_000)
        assert result is None

    def test_daily_reset(self):
        self.coord.reset_daily()
        assert self.coord._trade_count == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
