"""
NaasaX Authentication Module
============================
Playwright-based headless login to x.naasasecurities.com.np.
Handles session persistence via cookie jar in Redis.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

from loguru import logger
from playwright.async_api import Browser, BrowserContext, Page, async_playwright

from config.settings import get_settings


_COOKIE_FILE = Path("data/.naasax_cookies.json")


class NaasaXAuth:
    """Manages authenticated Playwright sessions with Naasa X."""

    def __init__(self) -> None:
        self._settings = get_settings().naasax
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._page: Page | None = None
        self._pw = None
        self._authenticated = False

    # ── Public API ───────────────────────────────────────────

    async def login(self) -> Page:
        """
        Authenticate with NaasaX and return the active Page.
        Attempts cookie-based resume first, falls back to full login.
        """
        self._pw = await async_playwright().start()
        self._browser = await self._pw.chromium.launch(
            headless=True,
            args=[
                "--disable-blink-features=AutomationControlled",
                "--no-sandbox",
                "--disable-dev-shm-usage",
            ],
        )

        # Try restoring session from saved cookies
        if await self._try_restore_session():
            logger.info("✅ Session restored from cookies")
            return self._page  # type: ignore[return-value]

        # Full login flow
        self._context = await self._browser.new_context(
            viewport={"width": 1920, "height": 1080},
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/122.0.0.0 Safari/537.36"
            ),
        )
        self._page = await self._context.new_page()

        await self._perform_login()
        await self._save_cookies()
        self._authenticated = True
        logger.info("✅ Login successful — session established")
        return self._page

    async def health_check(self) -> bool:
        """Ping NaasaX to verify session is still alive."""
        if not self._page:
            return False
        try:
            response = await self._page.goto(
                self._settings.url, wait_until="domcontentloaded", timeout=10_000
            )
            is_ok = response is not None and response.ok
            if not is_ok:
                logger.warning("⚠️ Session expired — need re-login")
            return is_ok
        except Exception as exc:
            logger.error(f"Health check failed: {exc}")
            return False

    async def close(self) -> None:
        """Gracefully tear down the browser."""
        if self._context:
            await self._context.close()
        if self._browser:
            await self._browser.close()
        if self._pw:
            await self._pw.stop()  # type: ignore[union-attr]
        logger.info("🔒 Browser session closed")

    @property
    def page(self) -> Page:
        if not self._page:
            raise RuntimeError("Not authenticated. Call login() first.")
        return self._page

    @property
    def is_authenticated(self) -> bool:
        return self._authenticated

    # ── Private Helpers ──────────────────────────────────────

    async def _perform_login(self) -> None:
        """Execute the full login flow on NaasaX."""
        page = self._page
        assert page is not None

        logger.info(f"🔑 Navigating to {self._settings.url}")
        await page.goto(self._settings.url, wait_until="networkidle", timeout=30_000)

        # Wait for login form to be visible
        await page.wait_for_selector(
            'input[name="clientCode"], input[type="text"]',
            timeout=15_000,
        )

        # Fill credentials
        client_code_input = page.locator(
            'input[name="clientCode"], input[placeholder*="Client Code"], '
            'input[placeholder*="client"]'
        ).first
        password_input = page.locator(
            'input[name="password"], input[type="password"]'
        ).first

        await client_code_input.fill(self._settings.client_code)
        await password_input.fill(self._settings.password.get_secret_value())

        logger.info("📝 Credentials entered, submitting...")

        # Click login button
        login_btn = page.locator(
            'button[type="submit"], button:has-text("Login"), '
            'button:has-text("Sign In"), input[type="submit"]'
        ).first
        await login_btn.click()

        # Wait for navigation post-login
        await page.wait_for_load_state("networkidle", timeout=20_000)

        # Verify we're logged in by checking for dashboard elements
        try:
            await page.wait_for_selector(
                '[class*="dashboard"], [class*="portfolio"], '
                '[class*="trading"], [class*="watchlist"]',
                timeout=10_000,
            )
        except Exception:
            # Fallback: check URL changed from login page
            if "login" in page.url.lower():
                raise RuntimeError(
                    "Login failed — still on login page. "
                    "Check credentials in .env"
                )
            logger.warning("Dashboard selector not found, but URL changed — assuming login OK")

    async def _save_cookies(self) -> None:
        """Persist session cookies to disk for resume."""
        if not self._context:
            return
        cookies = await self._context.cookies()
        _COOKIE_FILE.parent.mkdir(parents=True, exist_ok=True)
        _COOKIE_FILE.write_text(
            json.dumps(
                {
                    "cookies": cookies,
                    "saved_at": datetime.now(timezone.utc).isoformat(),
                },
                indent=2,
            )
        )
        logger.debug(f"💾 Cookies saved to {_COOKIE_FILE}")

    async def _try_restore_session(self) -> bool:
        """Attempt to restore a session from saved cookies."""
        if not _COOKIE_FILE.exists():
            return False

        try:
            data = json.loads(_COOKIE_FILE.read_text())
            cookies = data.get("cookies", [])
            if not cookies:
                return False

            self._context = await self._browser.new_context(  # type: ignore[union-attr]
                viewport={"width": 1920, "height": 1080},
            )
            await self._context.add_cookies(cookies)
            self._page = await self._context.new_page()

            # Test if cookies are still valid
            response = await self._page.goto(
                self._settings.url,
                wait_until="domcontentloaded",
                timeout=15_000,
            )
            if response and response.ok and "login" not in self._page.url.lower():
                self._authenticated = True
                return True

            # Cookies expired, close and retry with full login
            await self._context.close()
            return False

        except Exception as exc:
            logger.debug(f"Cookie restore failed: {exc}")
            return False


# ── CLI entry point for testing ──────────────────────────────


async def _main() -> None:
    auth = NaasaXAuth()
    try:
        page = await auth.login()
        logger.info(f"✅ Authenticated! Current URL: {page.url}")

        # Keep alive for manual inspection
        healthy = await auth.health_check()
        logger.info(f"Health check: {'PASS' if healthy else 'FAIL'}")

    finally:
        await auth.close()


if __name__ == "__main__":
    asyncio.run(_main())
