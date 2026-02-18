"""
Hybrid Ensemble Combiner
=========================
Stacking meta-learner that fuses predictions from:
  1. ARIMA-GARCH (linear/volatility layer)
  2. BiLSTM-Transformer (temporal/momentum layer)
  3. FinBERT sentiment (sentiment/HB layer)

Uses XGBoost as the meta-model for combining base predictions.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None  # type: ignore[assignment,misc]

from src.forecasting.arima_garch import ArimaGarchForecast, ArimaGarchModel
from src.forecasting.finbert_sentiment import AggregatedSentiment, FinBERTScorer
from src.forecasting.lstm_transformer import (
    LSTMTransformerPrediction,
    LSTMTransformerPredictor,
)


@dataclass
class Signal:
    """Final trading signal combining all model outputs."""

    symbol: str
    direction: str           # "UP", "DOWN", "NEUTRAL"
    confidence: float        # 0-1
    volatility: float        # From GARCH
    sentiment_score: float   # -1 to +1
    herd_behavior: bool
    components: dict[str, Any] = field(default_factory=dict)

    @property
    def is_actionable(self) -> bool:
        """Signal is actionable if confidence > 60% and not HB-neutral."""
        return self.confidence > 0.6 and not (
            self.herd_behavior and self.direction == "NEUTRAL"
        )


class HybridEnsemble:
    """
    Three-layer ensemble with a stacking meta-learner.

    Layer 1: Base model predictions (ARIMA, LSTM, FinBERT)
    Layer 2: Feature vector construction
    Layer 3: XGBoost meta-learner for final signal
    """

    META_MODEL_PATH = Path("models/meta_model.pkl")

    def __init__(
        self,
        arima_garch: ArimaGarchModel | None = None,
        lstm_predictor: LSTMTransformerPredictor | None = None,
        finbert_scorer: FinBERTScorer | None = None,
    ) -> None:
        self.arima_garch = arima_garch or ArimaGarchModel()
        self.lstm_predictor = lstm_predictor or LSTMTransformerPredictor()
        self.finbert_scorer = finbert_scorer or FinBERTScorer()

        self._meta_model: XGBClassifier | None = None
        self._meta_trained = False

    # ── Prediction Pipeline ──────────────────────────────────

    def predict(
        self,
        symbol: str,
        price_series: Any = None,
        ohlcv_window: np.ndarray | None = None,
        headlines: list[str] | None = None,
    ) -> Signal:
        """
        Generate a final trading signal by combining all three layers.

        Args:
            symbol: Stock ticker
            price_series: pandas Series of close prices (for ARIMA-GARCH)
            ohlcv_window: numpy array of recent OHLCV (for LSTM-Transformer)
            headlines: Recent news headlines (for FinBERT)

        Returns:
            Signal with direction, confidence, and component details
        """
        components: dict[str, Any] = {}

        # ── Layer 1: ARIMA-GARCH ─────────────────────────
        arima_pred = None
        volatility = 0.0
        if price_series is not None and len(price_series) >= 60:
            try:
                arima_forecast = self.arima_garch.fit(price_series)
                arima_pred = float(arima_forecast.mean_forecast[0])
                volatility = float(arima_forecast.volatility_forecast[0])
                components["arima"] = {
                    "mean_forecast": arima_pred,
                    "volatility": volatility,
                    "order": arima_forecast.arima_order,
                    "garch_params": arima_forecast.garch_params,
                }
            except Exception as exc:
                logger.warning(f"ARIMA-GARCH failed: {exc}")

        # ── Layer 2: LSTM-Transformer ────────────────────
        lstm_pred = None
        if ohlcv_window is not None:
            try:
                lstm_result = self.lstm_predictor.predict(ohlcv_window)
                lstm_pred = lstm_result
                components["lstm_transformer"] = {
                    "direction": lstm_result.direction,
                    "magnitude": lstm_result.magnitude,
                    "confidence": lstm_result.confidence,
                }
            except Exception as exc:
                logger.warning(f"LSTM-Transformer failed: {exc}")

        # ── Layer 3: FinBERT Sentiment ───────────────────
        sentiment = None
        if headlines:
            try:
                sentiment = self.finbert_scorer.aggregate_sentiment(
                    symbol, headlines
                )
                components["sentiment"] = {
                    "avg_score": sentiment.avg_score,
                    "herd_behavior": sentiment.herd_behavior,
                    "dominant_label": sentiment.dominant_label,
                    "num_articles": sentiment.num_articles,
                }
            except Exception as exc:
                logger.warning(f"FinBERT failed: {exc}")

        # ── Meta-Learner / Rule-Based Fusion ─────────────
        features = self._build_feature_vector(
            arima_pred, volatility, lstm_pred, sentiment
        )

        if self._meta_trained and self._meta_model is not None:
            # Use trained meta-model
            direction_prob = self._meta_model.predict_proba(
                features.reshape(1, -1)
            )[0, 1]
        else:
            # Fallback: weighted average fusion
            direction_prob = self._weighted_fusion(
                arima_pred, lstm_pred, sentiment
            )

        # Convert to Signal
        if direction_prob > 0.6:
            direction = "UP"
        elif direction_prob < 0.4:
            direction = "DOWN"
        else:
            direction = "NEUTRAL"

        confidence = abs(direction_prob - 0.5) * 2

        return Signal(
            symbol=symbol,
            direction=direction,
            confidence=confidence,
            volatility=volatility,
            sentiment_score=sentiment.avg_score if sentiment else 0.0,
            herd_behavior=sentiment.herd_behavior if sentiment else False,
            components=components,
        )

    # ── Meta-Model Training ──────────────────────────────────

    def train_meta_model(
        self,
        X: np.ndarray,
        y: np.ndarray,
        val_split: float = 0.2,
    ) -> dict[str, float]:
        """
        Train the XGBoost meta-learner on historical base model predictions.

        Args:
            X: Feature matrix (n_samples, 6) — see _build_feature_vector
            y: Labels (1 = UP, 0 = DOWN)
            val_split: Validation split

        Returns:
            Dict with train/val accuracy
        """
        if XGBClassifier is None:
            raise ImportError("xgboost required: pip install xgboost")

        split = int(len(X) * (1 - val_split))
        X_train, X_val = X[:split], X[split:]
        y_train, y_val = y[:split], y[split:]

        self._meta_model = XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            use_label_encoder=False,
            eval_metric="logloss",
        )
        self._meta_model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        self._meta_trained = True

        train_acc = float((self._meta_model.predict(X_train) == y_train).mean())
        val_acc = float((self._meta_model.predict(X_val) == y_val).mean())

        logger.info(
            f"Meta-model trained: train_acc={train_acc:.3f}, val_acc={val_acc:.3f}"
        )

        return {"train_accuracy": train_acc, "val_accuracy": val_acc}

    # ── Persistence ──────────────────────────────────────────

    def save_meta_model(self, path: str | Path | None = None) -> None:
        """Save the meta-model to disk."""
        path = Path(path) if path else self.META_MODEL_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self._meta_model, f)
        logger.info(f"💾 Meta-model saved to {path}")

    def load_meta_model(self, path: str | Path | None = None) -> None:
        """Load a saved meta-model."""
        path = Path(path) if path else self.META_MODEL_PATH
        with open(path, "rb") as f:
            self._meta_model = pickle.load(f)
        self._meta_trained = True
        logger.info(f"📂 Meta-model loaded from {path}")

    # ── Private Helpers ──────────────────────────────────────

    @staticmethod
    def _build_feature_vector(
        arima_pred: float | None,
        volatility: float,
        lstm_pred: LSTMTransformerPrediction | None,
        sentiment: AggregatedSentiment | None,
    ) -> np.ndarray:
        """
        Construct the 6-feature vector for the meta-learner:
        [arima_mean, volatility, lstm_direction, lstm_magnitude,
         sentiment_score, herd_behavior_flag]
        """
        return np.array(
            [
                arima_pred if arima_pred is not None else 0.0,
                volatility,
                lstm_pred.direction if lstm_pred else 0.5,
                lstm_pred.magnitude if lstm_pred else 0.0,
                sentiment.avg_score if sentiment else 0.0,
                float(sentiment.herd_behavior) if sentiment else 0.0,
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _weighted_fusion(
        arima_pred: float | None,
        lstm_pred: LSTMTransformerPrediction | None,
        sentiment: AggregatedSentiment | None,
    ) -> float:
        """
        Fallback: Weighted average when meta-model is not trained.
        Weights: ARIMA 0.30, LSTM 0.50, Sentiment 0.20
        """
        total_weight = 0.0
        direction_sum = 0.0

        if arima_pred is not None:
            # Convert ARIMA return prediction to 0-1 direction
            arima_dir = 1.0 / (1.0 + np.exp(-arima_pred * 10))  # sigmoid
            direction_sum += 0.30 * arima_dir
            total_weight += 0.30

        if lstm_pred is not None:
            direction_sum += 0.50 * lstm_pred.direction
            total_weight += 0.50

        if sentiment is not None:
            # Map [-1, +1] sentiment to [0, 1]
            sent_dir = (sentiment.avg_score + 1) / 2
            direction_sum += 0.20 * sent_dir
            total_weight += 0.20

        if total_weight == 0:
            return 0.5  # No data → neutral

        return direction_sum / total_weight


# ── CLI Test ─────────────────────────────────────────────────


def _test() -> None:
    """Test the ensemble with synthetic data."""
    logger.info("Testing weighted fusion fallback...")

    ensemble = HybridEnsemble()

    # Simulate component predictions
    from src.forecasting.lstm_transformer import LSTMTransformerPrediction
    from src.forecasting.finbert_sentiment import AggregatedSentiment

    lstm_pred = LSTMTransformerPrediction(
        direction=0.75, magnitude=0.02, confidence=0.8
    )
    sentiment = AggregatedSentiment(
        symbol="NABIL", num_articles=10, avg_score=0.3,
        herd_behavior=False, dominant_label="positive",
    )

    prob = HybridEnsemble._weighted_fusion(
        arima_pred=0.5, lstm_pred=lstm_pred, sentiment=sentiment
    )
    logger.info(f"Fusion direction probability: {prob:.3f}")

    # Full signal (without trained models)
    signal = Signal(
        symbol="NABIL",
        direction="UP" if prob > 0.6 else "NEUTRAL",
        confidence=abs(prob - 0.5) * 2,
        volatility=1.5,
        sentiment_score=0.3,
        herd_behavior=False,
    )
    logger.info(f"Signal: {signal}")
    logger.info(f"Actionable: {signal.is_actionable}")


if __name__ == "__main__":
    _test()
