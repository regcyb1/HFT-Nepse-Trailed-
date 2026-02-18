"""
Order Manager
=============
State machine for order lifecycle management.
pending → submitted → partially_filled → filled → closed
                   → rejected
                   → cancelled
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable

from loguru import logger


class OrderState(str, Enum):
    PENDING = "PENDING"
    SUBMITTED = "SUBMITTED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CLOSED = "CLOSED"
    REJECTED = "REJECTED"
    CANCELLED = "CANCELLED"


class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


@dataclass
class Order:
    """Represents a trading order through its lifecycle."""

    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    symbol: str = ""
    side: OrderSide = OrderSide.BUY
    quantity: int = 0
    price: float = 0.0
    strategy: str = ""
    state: OrderState = OrderState.PENDING
    filled_quantity: int = 0
    filled_price: float = 0.0
    stop_loss: float = 0.0
    take_profit: float = 0.0
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_active(self) -> bool:
        return self.state in (
            OrderState.PENDING,
            OrderState.SUBMITTED,
            OrderState.PARTIALLY_FILLED,
        )

    @property
    def is_terminal(self) -> bool:
        return self.state in (
            OrderState.FILLED,
            OrderState.CLOSED,
            OrderState.REJECTED,
            OrderState.CANCELLED,
        )

    @property
    def pnl(self) -> float:
        """Paper PnL if position closed at filled price."""
        if self.filled_quantity == 0:
            return 0.0
        if self.side == OrderSide.BUY:
            return 0.0  # PnL only on exit
        return (self.filled_price - self.price) * self.filled_quantity


# ── Transition Validators ────────────────────────────────────

VALID_TRANSITIONS: dict[OrderState, set[OrderState]] = {
    OrderState.PENDING: {OrderState.SUBMITTED, OrderState.REJECTED, OrderState.CANCELLED},
    OrderState.SUBMITTED: {
        OrderState.PARTIALLY_FILLED,
        OrderState.FILLED,
        OrderState.REJECTED,
        OrderState.CANCELLED,
    },
    OrderState.PARTIALLY_FILLED: {
        OrderState.FILLED,
        OrderState.CANCELLED,
    },
    OrderState.FILLED: {OrderState.CLOSED},
    OrderState.CLOSED: set(),
    OrderState.REJECTED: set(),
    OrderState.CANCELLED: set(),
}


class OrderManager:
    """
    Manages the order book and lifecycle transitions.
    Integrates with CircuitBreaker and DOMExecutor.
    """

    def __init__(self) -> None:
        self._orders: dict[str, Order] = {}
        self._on_state_change: Callable[[Order, OrderState], None] | None = None

    # ── Order Creation ───────────────────────────────────────

    def create_order(
        self,
        symbol: str,
        side: OrderSide,
        quantity: int,
        price: float,
        strategy: str = "",
        stop_loss: float = 0.0,
        take_profit: float = 0.0,
    ) -> Order:
        """Create a new order in PENDING state."""
        order = Order(
            symbol=symbol,
            side=side,
            quantity=quantity,
            price=price,
            strategy=strategy,
            stop_loss=stop_loss,
            take_profit=take_profit,
        )
        self._orders[order.id] = order
        logger.info(
            f"📋 Order created: {order.id} {side.value} "
            f"{quantity} {symbol} @ {price:.2f}"
        )
        return order

    # ── State Transitions ────────────────────────────────────

    def transition(
        self, order_id: str, new_state: OrderState, **kwargs: Any
    ) -> Order:
        """
        Transition an order to a new state.

        Raises:
            ValueError: If transition is not valid
        """
        order = self._orders.get(order_id)
        if not order:
            raise ValueError(f"Order not found: {order_id}")

        valid = VALID_TRANSITIONS.get(order.state, set())
        if new_state not in valid:
            raise ValueError(
                f"Invalid transition: {order.state} → {new_state}. "
                f"Valid: {valid}"
            )

        old_state = order.state
        order.state = new_state
        order.updated_at = datetime.now(timezone.utc)

        # Handle fill updates
        if new_state in (OrderState.PARTIALLY_FILLED, OrderState.FILLED):
            order.filled_quantity = kwargs.get("filled_quantity", order.quantity)
            order.filled_price = kwargs.get("filled_price", order.price)

        logger.info(
            f"📋 Order {order.id}: {old_state.value} → {new_state.value}"
        )

        if self._on_state_change:
            self._on_state_change(order, old_state)

        return order

    # ── Queries ──────────────────────────────────────────────

    def get_order(self, order_id: str) -> Order | None:
        return self._orders.get(order_id)

    def get_active_orders(self, symbol: str | None = None) -> list[Order]:
        """Get all active orders, optionally filtered by symbol."""
        orders = [o for o in self._orders.values() if o.is_active]
        if symbol:
            orders = [o for o in orders if o.symbol == symbol]
        return orders

    def get_filled_orders(self, symbol: str | None = None) -> list[Order]:
        orders = [
            o for o in self._orders.values()
            if o.state == OrderState.FILLED
        ]
        if symbol:
            orders = [o for o in orders if o.symbol == symbol]
        return orders

    def get_position(self, symbol: str) -> dict[str, Any]:
        """Compute current position for a symbol from filled orders."""
        filled = self.get_filled_orders(symbol)
        net_qty = 0
        cost_basis = 0.0

        for order in filled:
            if order.side == OrderSide.BUY:
                cost_basis += order.filled_price * order.filled_quantity
                net_qty += order.filled_quantity
            else:
                cost_basis -= order.filled_price * order.filled_quantity
                net_qty -= order.filled_quantity

        avg_price = (
            abs(cost_basis / net_qty) if net_qty != 0 else 0.0
        )

        return {
            "symbol": symbol,
            "net_quantity": net_qty,
            "avg_price": avg_price,
            "is_long": net_qty > 0,
            "is_short": net_qty < 0,
            "is_flat": net_qty == 0,
        }

    # ── Stop Loss / Take Profit Monitoring ───────────────────

    def check_stops(
        self, symbol: str, current_price: float
    ) -> list[Order]:
        """
        Check if any filled orders should be closed based on
        stop-loss or take-profit levels.

        Returns list of orders that triggered stops.
        """
        triggered = []
        filled = self.get_filled_orders(symbol)

        for order in filled:
            if order.side != OrderSide.BUY:
                continue

            # Stop loss
            if order.stop_loss > 0 and current_price <= order.stop_loss:
                logger.warning(
                    f"🛑 Stop loss triggered for {order.id}: "
                    f"price {current_price:.2f} <= SL {order.stop_loss:.2f}"
                )
                triggered.append(order)
                continue

            # Take profit
            if order.take_profit > 0 and current_price >= order.take_profit:
                logger.info(
                    f"🎯 Take profit triggered for {order.id}: "
                    f"price {current_price:.2f} >= TP {order.take_profit:.2f}"
                )
                triggered.append(order)

        return triggered

    # ── Event Handler ────────────────────────────────────────

    def on_state_change(
        self, callback: Callable[[Order, OrderState], None]
    ) -> None:
        """Register a callback for state change events."""
        self._on_state_change = callback

    # ── Summary ──────────────────────────────────────────────

    def summary(self) -> dict[str, Any]:
        """Summarize order book state."""
        states = {}
        for order in self._orders.values():
            states[order.state.value] = states.get(order.state.value, 0) + 1

        return {
            "total_orders": len(self._orders),
            "by_state": states,
            "active_count": len(self.get_active_orders()),
        }
