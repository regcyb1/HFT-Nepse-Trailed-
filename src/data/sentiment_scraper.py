"""
Sentiment Scraper
=================
Multi-threaded scraper for ShareSansar and NepaliPaisa news
headlines. Designed to run as Celery tasks for background
collection every 15 minutes.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import requests
from bs4 import BeautifulSoup
from loguru import logger


@dataclass
class NewsArticle:
    """A scraped news article."""

    source: str
    headline: str
    url: str
    published_at: datetime
    body: str = ""
    symbols: list[str] = field(default_factory=list)


class SentimentScraper:
    """
    Scrapes financial news from Nepali financial news sites.
    Extracted headlines are fed to the FinBERT sentiment scorer.
    """

    SOURCES = {
        "sharesansar": {
            "base_url": "https://www.sharesansar.com",
            "latest_path": "/category/latest",
            "article_selector": "div.featured-news-list, div.news-list",
            "headline_selector": "h4 a, h3 a",
            "body_selector": "div.news-content, div.article-content",
        },
        "nepalipaisa": {
            "base_url": "https://www.nepalipaisa.com",
            "latest_path": "/news",
            "article_selector": "div.news-item, div.card",
            "headline_selector": "h5 a, h4 a, a.title",
            "body_selector": "div.news-body, div.content",
        },
    }

    # Common NEPSE stock symbols pattern for extraction
    _SYMBOL_PATTERN = re.compile(
        r"\b([A-Z]{2,10}(?:CL|BL|L)?)\b"
    )

    def __init__(self, max_workers: int = 4) -> None:
        self._session = requests.Session()
        self._session.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/122.0.0.0 Safari/537.36"
                ),
            }
        )
        self._max_workers = max_workers

    # ── Public API ───────────────────────────────────────────

    def scrape_all(self, max_pages: int = 3) -> list[NewsArticle]:
        """
        Scrape all configured sources in parallel.

        Returns:
            List of NewsArticle objects
        """
        all_articles: list[NewsArticle] = []

        with ThreadPoolExecutor(max_workers=self._max_workers) as pool:
            futures = {
                pool.submit(
                    self._scrape_source, source_name, config, max_pages
                ): source_name
                for source_name, config in self.SOURCES.items()
            }

            for future in as_completed(futures):
                source = futures[future]
                try:
                    articles = future.result()
                    all_articles.extend(articles)
                    logger.info(
                        f"📰 {source}: {len(articles)} articles scraped"
                    )
                except Exception as exc:
                    logger.error(f"Scraper error for {source}: {exc}")

        logger.info(f"📰 Total articles scraped: {len(all_articles)}")
        return all_articles

    def scrape_source(
        self, source_name: str, max_pages: int = 3
    ) -> list[NewsArticle]:
        """Scrape a single source."""
        config = self.SOURCES.get(source_name)
        if not config:
            raise ValueError(f"Unknown source: {source_name}")
        return self._scrape_source(source_name, config, max_pages)

    # ── Private Scraping Logic ───────────────────────────────

    def _scrape_source(
        self,
        source_name: str,
        config: dict[str, str],
        max_pages: int,
    ) -> list[NewsArticle]:
        """Scrape articles from a single source."""
        articles: list[NewsArticle] = []
        base_url = config["base_url"]

        for page_num in range(1, max_pages + 1):
            url = f"{base_url}{config['latest_path']}"
            if page_num > 1:
                url = f"{url}?page={page_num}"

            try:
                resp = self._session.get(url, timeout=15)
                if not resp.ok:
                    logger.debug(
                        f"HTTP {resp.status_code} from {url}"
                    )
                    break

                soup = BeautifulSoup(resp.text, "lxml")
                headlines = soup.select(config["headline_selector"])

                if not headlines:
                    break

                for el in headlines:
                    try:
                        headline_text = el.get_text(strip=True)
                        href = el.get("href", "")
                        if href and not href.startswith("http"):
                            href = f"{base_url}{href}"

                        if not headline_text:
                            continue

                        article = NewsArticle(
                            source=source_name,
                            headline=headline_text,
                            url=str(href),
                            published_at=datetime.now(timezone.utc),
                            symbols=self._extract_symbols(headline_text),
                        )
                        articles.append(article)

                    except Exception as exc:
                        logger.trace(f"Parse error: {exc}")
                        continue

            except requests.RequestException as exc:
                logger.warning(f"Request failed for {url}: {exc}")
                break

        return articles

    def _extract_symbols(self, text: str) -> list[str]:
        """
        Extract potential stock symbols from text.
        Uses a conservative pattern to avoid false positives.
        """
        # Known NEPSE symbols list for validation would be ideal,
        # but for now we use a pattern match + length heuristic
        matches = self._SYMBOL_PATTERN.findall(text)
        # Filter out common English words that look like symbols
        noise = {
            "THE", "FOR", "AND", "HAS", "ITS", "IPO", "AGM", "EPS",
            "NAV", "NPR", "LTP", "CEO", "CFO", "NRB", "SEBON",
        }
        return [m for m in matches if m not in noise and len(m) >= 3]

    # ── Article Body Fetching ────────────────────────────────

    def fetch_article_body(self, article: NewsArticle) -> str:
        """
        Fetch the full body text of an article.
        Used when deeper sentiment analysis is needed.
        """
        if not article.url:
            return ""

        try:
            resp = self._session.get(article.url, timeout=15)
            if not resp.ok:
                return ""

            soup = BeautifulSoup(resp.text, "lxml")

            # Try known body selectors
            for source_cfg in self.SOURCES.values():
                body_sel = source_cfg.get("body_selector", "")
                if body_sel:
                    body = soup.select_one(body_sel)
                    if body:
                        return body.get_text(strip=True)

            # Fallback: try common article containers
            for selector in [
                "article", "div.content", "div.post-body",
                "div.entry-content", "main",
            ]:
                el = soup.select_one(selector)
                if el:
                    return el.get_text(strip=True)

            return ""
        except Exception as exc:
            logger.trace(f"Body fetch error: {exc}")
            return ""


# ── CLI Test ─────────────────────────────────────────────────


def _test() -> None:
    scraper = SentimentScraper()
    articles = scraper.scrape_all(max_pages=1)

    for a in articles[:5]:
        logger.info(
            f"[{a.source}] {a.headline} | symbols: {a.symbols}"
        )


if __name__ == "__main__":
    _test()
