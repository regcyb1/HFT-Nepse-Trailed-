"""
FinBERT Sentiment Scoring Layer
================================
Scores financial news headlines using the ProsusAI/finbert model.
Detects "Herd Behavior" when sentiment is overwhelmingly uniform.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np
from loguru import logger

from config.settings import get_settings


@dataclass
class SentimentScore:
    """Sentiment for a single headline."""

    headline: str
    label: str          # "positive", "negative", "neutral"
    score: float        # Confidence 0-1 for the predicted label
    positive: float
    negative: float
    neutral: float


@dataclass
class AggregatedSentiment:
    """Aggregated sentiment for a symbol over a time window."""

    symbol: str
    num_articles: int
    avg_score: float                # -1 (bearish) to +1 (bullish)
    herd_behavior: bool             # True if >70% same sentiment
    dominant_label: str
    label_distribution: dict[str, float] = field(default_factory=dict)
    raw_scores: list[SentimentScore] = field(default_factory=list)


class FinBERTScorer:
    """
    Wraps the ProsusAI/finbert model for financial sentiment analysis.
    Lazy-loads the model on first use to avoid slow startup.
    """

    def __init__(self, model_name: str | None = None) -> None:
        self._model_name = model_name or get_settings().sentiment.model_name
        self._pipeline = None
        self._loaded = False

    # ── Lazy Loading ─────────────────────────────────────────

    def _ensure_loaded(self) -> None:
        """Load the model on first use."""
        if self._loaded:
            return

        logger.info(f"🧠 Loading FinBERT model: {self._model_name}")
        try:
            from transformers import pipeline

            self._pipeline = pipeline(
                "sentiment-analysis",
                model=self._model_name,
                tokenizer=self._model_name,
                truncation=True,
                max_length=512,
            )
            self._loaded = True
            logger.info("✅ FinBERT loaded successfully")
        except Exception as exc:
            logger.error(f"Failed to load FinBERT: {exc}")
            raise

    # ── Single Headline Scoring ──────────────────────────────

    def score_headline(self, headline: str) -> SentimentScore:
        """Score a single headline."""
        self._ensure_loaded()

        results = self._pipeline(headline, top_k=3)  # type: ignore[misc]

        scores = {r["label"]: r["score"] for r in results}
        best = max(results, key=lambda r: r["score"])

        return SentimentScore(
            headline=headline,
            label=best["label"],
            score=best["score"],
            positive=scores.get("positive", 0.0),
            negative=scores.get("negative", 0.0),
            neutral=scores.get("neutral", 0.0),
        )

    def score_batch(self, headlines: list[str]) -> list[SentimentScore]:
        """Score a batch of headlines (more efficient than one-by-one)."""
        self._ensure_loaded()

        results = self._pipeline(headlines, top_k=3, batch_size=16)  # type: ignore[misc]

        scores_list = []
        for headline, result_group in zip(headlines, results):
            scores = {r["label"]: r["score"] for r in result_group}
            best = max(result_group, key=lambda r: r["score"])
            scores_list.append(
                SentimentScore(
                    headline=headline,
                    label=best["label"],
                    score=best["score"],
                    positive=scores.get("positive", 0.0),
                    negative=scores.get("negative", 0.0),
                    neutral=scores.get("neutral", 0.0),
                )
            )
        return scores_list

    # ── Aggregation ──────────────────────────────────────────

    def aggregate_sentiment(
        self,
        symbol: str,
        headlines: list[str],
        herd_threshold: float = 0.70,
    ) -> AggregatedSentiment:
        """
        Aggregate sentiment from multiple headlines for a symbol.
        Detects "Herd Behavior" when sentiment is overwhelmingly uniform.

        Args:
            symbol: Stock ticker
            headlines: List of news headline strings
            herd_threshold: Fraction above which HB is triggered (default 70%)

        Returns:
            AggregatedSentiment with composite score and HB flag
        """
        if not headlines:
            return AggregatedSentiment(
                symbol=symbol,
                num_articles=0,
                avg_score=0.0,
                herd_behavior=False,
                dominant_label="neutral",
            )

        scores = self.score_batch(headlines)

        # Compute composite score: positive=+1, neutral=0, negative=-1
        numeric_scores = []
        for s in scores:
            composite = s.positive - s.negative  # Range: [-1, +1]
            numeric_scores.append(composite)

        avg_score = float(np.mean(numeric_scores))

        # Label distribution
        label_counts = Counter(s.label for s in scores)
        total = len(scores)
        distribution = {
            label: count / total for label, count in label_counts.items()
        }

        # Dominant label
        dominant = label_counts.most_common(1)[0]
        dominant_label = dominant[0]
        dominant_pct = dominant[1] / total

        # Herd Behavior detection
        herd_behavior = dominant_pct >= herd_threshold and dominant_label != "neutral"

        if herd_behavior:
            logger.warning(
                f"🐑 HERD BEHAVIOR detected for {symbol}: "
                f"{dominant_pct:.0%} {dominant_label}"
            )

        return AggregatedSentiment(
            symbol=symbol,
            num_articles=total,
            avg_score=avg_score,
            herd_behavior=herd_behavior,
            dominant_label=dominant_label,
            label_distribution=distribution,
            raw_scores=scores,
        )

    def get_sentiment(self, symbol: str) -> AggregatedSentiment:
        """
        Convenience method: scrape + score for a symbol.
        Uses the SentimentScraper to get recent headlines.
        """
        from src.data.sentiment_scraper import SentimentScraper

        scraper = SentimentScraper()
        articles = scraper.scrape_all(max_pages=1)

        # Filter articles mentioning this symbol
        relevant = [
            a.headline
            for a in articles
            if symbol.upper() in a.symbols
            or symbol.upper() in a.headline.upper()
        ]

        if not relevant:
            logger.info(
                f"No recent news for {symbol}, using all headlines"
            )
            relevant = [a.headline for a in articles[:20]]

        return self.aggregate_sentiment(symbol, relevant)


# ── CLI Test ─────────────────────────────────────────────────


def _test() -> None:
    scorer = FinBERTScorer()

    test_headlines = [
        "Nepal Life Insurance reports record-breaking quarterly profits",
        "Banking sector faces liquidity crunch as NRB tightens policy",
        "NABIL Bank declares 30% bonus shares for shareholders",
        "Market crash fears rise as NEPSE drops 100 points",
        "Hydropower stocks surge on monsoon rainfall forecast",
    ]

    for headline in test_headlines:
        result = scorer.score_headline(headline)
        logger.info(
            f"[{result.label:>8}] ({result.score:.2f}) {headline}"
        )

    agg = scorer.aggregate_sentiment("NABIL", test_headlines)
    logger.info(f"\nAggregated: score={agg.avg_score:.2f}, HB={agg.herd_behavior}")
    logger.info(f"Distribution: {agg.label_distribution}")


if __name__ == "__main__":
    _test()
