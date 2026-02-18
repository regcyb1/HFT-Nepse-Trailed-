"""
ARIMA-GARCH(1,1) Linear Forecasting Layer
==========================================
Models the conditional mean (ARIMA) and conditional variance
(GARCH) of NEPSE stock returns. The GARCH component captures
the high volatility clustering common in frontier markets.

σ²ₜ = ω + α·ε²ₜ₋₁ + β·σ²ₜ₋₁
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

try:
    from arch import arch_model
    from arch.univariate.base import ARCHModelResult
except ImportError:
    arch_model = None  # type: ignore[assignment,misc]
    ARCHModelResult = None  # type: ignore[assignment,misc]

try:
    import pmdarima
    from pmdarima import auto_arima
except ImportError:
    pmdarima = None  # type: ignore[assignment]
    auto_arima = None  # type: ignore[assignment]


@dataclass
class ArimaGarchForecast:
    """Output of the ARIMA-GARCH model."""

    mean_forecast: np.ndarray         # Predicted returns
    variance_forecast: np.ndarray     # Conditional variance (volatility²)
    volatility_forecast: np.ndarray   # √variance = σ
    arima_order: tuple[int, int, int]
    garch_params: dict[str, float]    # ω, α, β
    aic: float
    bic: float


class ArimaGarchModel:
    """
    Two-stage forecasting:
    1. ARIMA for conditional mean → captures trend/momentum
    2. GARCH(1,1) on residuals → captures volatility clustering
    """

    def __init__(
        self,
        max_p: int = 5,
        max_q: int = 5,
        max_d: int = 2,
        garch_p: int = 1,
        garch_q: int = 1,
        garch_dist: str = "StudentsT",
    ) -> None:
        if auto_arima is None:
            raise ImportError("pmdarima is required: pip install pmdarima")
        if arch_model is None:
            raise ImportError("arch is required: pip install arch")

        self.max_p = max_p
        self.max_q = max_q
        self.max_d = max_d
        self.garch_p = garch_p
        self.garch_q = garch_q
        self.garch_dist = garch_dist

        self._arima_model: Any = None
        self._garch_result: ARCHModelResult | None = None
        self._fitted = False

    # ── Public API ───────────────────────────────────────────

    def fit(self, prices: pd.Series) -> ArimaGarchForecast:
        """
        Fit ARIMA-GARCH on a price series.

        Args:
            prices: Price series (e.g., close prices), at least 60 data points

        Returns:
            ArimaGarchForecast with fitted parameters
        """
        if len(prices) < 60:
            raise ValueError(
                f"Need at least 60 data points, got {len(prices)}"
            )

        # Step 1: Compute log returns
        returns = np.log(prices / prices.shift(1)).dropna() * 100

        # Step 2: Fit ARIMA for conditional mean
        logger.debug("Fitting ARIMA model...")
        self._arima_model = auto_arima(
            returns,
            start_p=0,
            start_q=0,
            max_p=self.max_p,
            max_q=self.max_q,
            max_d=self.max_d,
            seasonal=False,
            stepwise=True,
            suppress_warnings=True,
            error_action="ignore",
            trace=False,
        )

        arima_order = self._arima_model.order
        residuals = self._arima_model.resid()
        logger.debug(f"ARIMA order: {arima_order}")

        # Step 3: Fit GARCH(1,1) on residuals
        logger.debug("Fitting GARCH(1,1) on residuals...")
        garch = arch_model(
            residuals,
            vol="Garch",
            p=self.garch_p,
            q=self.garch_q,
            mean="Zero",
            dist=self.garch_dist,
        )
        self._garch_result = garch.fit(disp="off", show_warning=False)

        self._fitted = True

        return self._make_forecast(horizon=5, arima_order=arima_order)

    def predict(self, horizon: int = 5) -> ArimaGarchForecast:
        """Generate forward forecast for N periods."""
        if not self._fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        return self._make_forecast(
            horizon=horizon,
            arima_order=self._arima_model.order,
        )

    # ── Private Helpers ──────────────────────────────────────

    def _make_forecast(
        self, horizon: int, arima_order: tuple[int, int, int]
    ) -> ArimaGarchForecast:
        """Combine ARIMA mean forecast + GARCH variance forecast."""
        # ARIMA mean forecast
        mean_fc = self._arima_model.predict(n_periods=horizon)

        # GARCH variance forecast
        garch_fc = self._garch_result.forecast(horizon=horizon)  # type: ignore[union-attr]
        variance = garch_fc.variance.values[-1]

        # Extract GARCH parameters
        params = self._garch_result.params  # type: ignore[union-attr]
        garch_params = {
            "omega": float(params.get("omega", 0)),
            "alpha": float(params.get("alpha[1]", 0)),
            "beta": float(params.get("beta[1]", 0)),
        }

        return ArimaGarchForecast(
            mean_forecast=np.array(mean_fc),
            variance_forecast=np.array(variance),
            volatility_forecast=np.sqrt(np.array(variance)),
            arima_order=arima_order,
            garch_params=garch_params,
            aic=float(self._garch_result.aic),  # type: ignore[union-attr]
            bic=float(self._garch_result.bic),  # type: ignore[union-attr]
        )

    # ── Serialization ────────────────────────────────────────

    def get_summary(self) -> dict[str, Any]:
        """Return a human-readable summary of the fitted model."""
        if not self._fitted:
            return {"status": "not_fitted"}
        return {
            "arima_order": self._arima_model.order,
            "garch_params": {
                k: round(v, 6)
                for k, v in self._make_forecast(
                    1, self._arima_model.order
                ).garch_params.items()
            },
            "aic": round(float(self._garch_result.aic), 2),  # type: ignore[union-attr]
            "persistence": round(
                self._make_forecast(1, self._arima_model.order).garch_params["alpha"]
                + self._make_forecast(1, self._arima_model.order).garch_params["beta"],
                4,
            ),
        }


# ── CLI Test ─────────────────────────────────────────────────


def _test() -> None:
    """Test with synthetic price data simulating NEPSE-like volatility."""
    np.random.seed(42)
    n = 252  # ~1 year daily

    # Simulate a mean-reverting process with volatility clustering
    prices = [1000.0]
    vol = 0.015
    for _ in range(n - 1):
        shock = np.random.normal(0, vol)
        vol = 0.01 + 0.1 * abs(shock) + 0.85 * vol  # GARCH-like
        prices.append(prices[-1] * (1 + shock))

    series = pd.Series(prices)

    model = ArimaGarchModel()
    forecast = model.fit(series)

    logger.info(f"ARIMA order: {forecast.arima_order}")
    logger.info(f"GARCH params: {forecast.garch_params}")
    logger.info(f"Mean forecast (5d): {forecast.mean_forecast}")
    logger.info(f"Volatility forecast: {forecast.volatility_forecast}")
    logger.info(f"Summary: {model.get_summary()}")


if __name__ == "__main__":
    _test()
