"""
DOM Executor — In-Chart Order Placement
========================================
Interacts with NaasaX's TradingView-integrated chart to place
buy/sell orders directly through the GUI using Playwright locators.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from enum import Enum
from typing import Any

from loguru import logger
from playwright.async_api import Page


class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderStatus(str, Enum):
    PENDING = "PENDING"
    SUBMITTING = "SUBMITTING"
    SUBMITTED = "SUBMITTED"
    FILLED = "FILLED"
    REJECTED = "REJECTED"
    ERROR = "ERROR"


@dataclass
class OrderResult:
    """Result of an order placement attempt."""

    status: OrderStatus
    order_id: str | None = None
    message: str = ""
    filled_price: float | None = None
    filled_qty: int | None = None


class DOMExecutor:
    """
    Places orders through NaasaX's in-chart trading interface.
    Uses Playwright to interact with the TradingView widget's
    buy/sell buttons and order entry forms.
    """

    # Known DOM selectors — these may need updating if NaasaX
    # changes their UI. Keeping them centralized here.
    SELECTORS = {
        "search_input": (
            'input[placeholder*="Search"], '
            'input[placeholder*="Symbol"], '
            'input[class*="search"]'
        ),
        "buy_button": (
            'button:has-text("Buy"), '
            'button[class*="buy"], '
            '[data-action="buy"]'
        ),
        "sell_button": (
            'button:has-text("Sell"), '
            'button[class*="sell"], '
            '[data-action="sell"]'
        ),
        "quantity_input": (
            'input[name="quantity"], '
            'input[placeholder*="Qty"], '
            'input[placeholder*="quantity"]'
        ),
        "price_input": (
            'input[name="price"], '
            'input[placeholder*="Price"], '
            'input[placeholder*="price"]'
        ),
        "confirm_button": (
            'button:has-text("Confirm"), '
            'button:has-text("Place Order"), '
            'button:has-text("Submit"), '
            'button[class*="confirm"]'
        ),
        "order_success": (
            '[class*="success"], '
            '[class*="confirmation"], '
            ':text("Order placed"), '
            ':text("successfully")'
        ),
        "order_error": (
            '[class*="error"], '
            '[class*="alert-danger"], '
            ':text("failed"), '
            ':text("rejected")'
        ),
    }

    def __init__(self, page: Page) -> None:
        self._page = page

    # ── Public API ───────────────────────────────────────────

    async def place_order(
        self,
        symbol: str,
        side: OrderSide,
        quantity: int,
        price: float,
    ) -> OrderResult:
        """
        Place a limit order through the NaasaX chart interface.

        Args:
            symbol: Stock ticker (e.g., "NABIL")
            side: BUY or SELL
            quantity: Number of shares
            price: Limit price

        Returns:
            OrderResult with status and details
        """
        logger.info(
            f"📋 Placing {side.value} order: "
            f"{quantity}x {symbol} @ {price:.2f}"
        )

        try:
            # Step 1: Navigate to the symbol's chart
            await self._select_symbol(symbol)
            await asyncio.sleep(1)

            # Step 2: Click the appropriate side button
            await self._click_side_button(side)
            await asyncio.sleep(0.5)

            # Step 3: Fill quantity and price
            await self._fill_order_form(quantity, price)
            await asyncio.sleep(0.5)

            # Step 4: Confirm the order
            result = await self._confirm_order()

            logger.info(
                f"{'✅' if result.status == OrderStatus.FILLED else '⚠️'} "
                f"Order result: {result.status.value} — {result.message}"
            )
            return result

        except Exception as exc:
            logger.error(f"❌ Order placement failed: {exc}")
            return OrderResult(
                status=OrderStatus.ERROR,
                message=str(exc),
            )

    async def get_wallet_balance(self) -> dict[str, Any]:
        """Scrape current wallet/fund balance from the UI."""
        try:
            balance_el = self._page.locator(
                '[class*="balance"], [class*="wallet"], '
                '[class*="fund"]'
            ).first
            text = await balance_el.inner_text()
            return {"raw_text": text, "parsed": self._parse_balance(text)}
        except Exception as exc:
            logger.warning(f"Could not read balance: {exc}")
            return {"raw_text": "", "parsed": None}

    # ── Private Helpers ──────────────────────────────────────

    async def _select_symbol(self, symbol: str) -> None:
        """Type into the search box to navigate to a symbol's chart."""
        search = self._page.locator(self.SELECTORS["search_input"]).first
        await search.click()
        await search.fill("")
        await search.type(symbol, delay=100)
        await asyncio.sleep(1)

        # Click the first search result
        result = self._page.locator(
            f':text("{symbol}"), [data-symbol="{symbol}"]'
        ).first
        try:
            await result.click(timeout=5000)
        except Exception:
            # Fallback: press Enter on the search box
            await search.press("Enter")
        await asyncio.sleep(1)

    async def _click_side_button(self, side: OrderSide) -> None:
        """Click Buy or Sell button."""
        selector = (
            self.SELECTORS["buy_button"]
            if side == OrderSide.BUY
            else self.SELECTORS["sell_button"]
        )
        btn = self._page.locator(selector).first
        await btn.click(timeout=5000)

    async def _fill_order_form(self, quantity: int, price: float) -> None:
        """Fill in quantity and price fields."""
        qty_input = self._page.locator(self.SELECTORS["quantity_input"]).first
        price_input = self._page.locator(self.SELECTORS["price_input"]).first

        await qty_input.click()
        await qty_input.fill(str(quantity))

        await price_input.click()
        await price_input.fill(f"{price:.2f}")

    async def _confirm_order(self) -> OrderResult:
        """Click confirm and wait for response."""
        confirm = self._page.locator(self.SELECTORS["confirm_button"]).first
        await confirm.click(timeout=5000)

        # Wait for success or error message
        try:
            success = self._page.locator(self.SELECTORS["order_success"])
            await success.wait_for(timeout=10_000)
            msg = await success.first.inner_text()
            return OrderResult(
                status=OrderStatus.SUBMITTED,
                message=msg.strip(),
            )
        except Exception:
            pass

        try:
            error = self._page.locator(self.SELECTORS["order_error"])
            await error.wait_for(timeout=3_000)
            msg = await error.first.inner_text()
            return OrderResult(
                status=OrderStatus.REJECTED,
                message=msg.strip(),
            )
        except Exception:
            return OrderResult(
                status=OrderStatus.PENDING,
                message="No confirmation detected — check manually",
            )

    @staticmethod
    def _parse_balance(text: str) -> float | None:
        """Extract numeric balance from text like 'NPR 1,23,456.78'."""
        import re

        numbers = re.findall(r"[\d,]+\.?\d*", text.replace(",", ""))
        if numbers:
            try:
                return float(numbers[0])
            except ValueError:
                return None
        return None
