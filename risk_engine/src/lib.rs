/// NEPSE Risk Engine — Rust Core
/// ==============================
/// High-speed portfolio risk calculations exposed to Python via PyO3.
///
/// Metrics computed per-tick:
/// - Real-time PnL (unrealized + realized)
/// - Max drawdown (peak-to-trough)
/// - Gross / Net exposure
/// - Position-level risk
///
/// Latency target: < 10μs per risk check.

use pyo3::prelude::*;
use std::collections::HashMap;

// ════════════════════════════════════════════════════════════
// Position & Portfolio
// ════════════════════════════════════════════════════════════

#[pyclass]
#[derive(Clone, Debug)]
struct Position {
    #[pyo3(get)]
    symbol: String,
    #[pyo3(get)]
    quantity: i64,
    #[pyo3(get)]
    avg_price: f64,
    #[pyo3(get)]
    current_price: f64,
    #[pyo3(get)]
    unrealized_pnl: f64,
    #[pyo3(get)]
    realized_pnl: f64,
}

#[pymethods]
impl Position {
    #[new]
    fn new(symbol: String, quantity: i64, avg_price: f64) -> Self {
        Position {
            symbol,
            quantity,
            avg_price,
            current_price: avg_price,
            unrealized_pnl: 0.0,
            realized_pnl: 0.0,
        }
    }

    fn market_value(&self) -> f64 {
        self.quantity as f64 * self.current_price
    }

    fn cost_basis(&self) -> f64 {
        self.quantity as f64 * self.avg_price
    }
}

// ════════════════════════════════════════════════════════════
// Risk Engine
// ════════════════════════════════════════════════════════════

#[pyclass]
struct RiskEngine {
    positions: HashMap<String, Position>,
    portfolio_peak: f64,
    portfolio_value: f64,
    max_drawdown: f64,
    max_drawdown_pct: f64,
    total_realized_pnl: f64,
    initial_capital: f64,

    // Risk limits
    max_position_pct: f64,
    max_drawdown_limit: f64,
    max_total_exposure: f64,
}

#[pymethods]
impl RiskEngine {
    /// Create a new risk engine with initial capital and limits.
    #[new]
    fn new(
        initial_capital: f64,
        max_position_pct: f64,
        max_drawdown_limit: f64,
        max_total_exposure: f64,
    ) -> Self {
        RiskEngine {
            positions: HashMap::new(),
            portfolio_peak: initial_capital,
            portfolio_value: initial_capital,
            max_drawdown: 0.0,
            max_drawdown_pct: 0.0,
            total_realized_pnl: 0.0,
            initial_capital,
            max_position_pct,
            max_drawdown_limit,
            max_total_exposure,
        }
    }

    /// Update position after a fill.
    fn update_position(
        &mut self,
        symbol: String,
        quantity: i64,
        price: f64,
        is_buy: bool,
    ) {
        let pos = self.positions.entry(symbol.clone()).or_insert_with(|| {
            Position::new(symbol.clone(), 0, 0.0)
        });

        if is_buy {
            let new_total = pos.quantity + quantity;
            if new_total > 0 {
                pos.avg_price = (pos.avg_price * pos.quantity as f64
                    + price * quantity as f64)
                    / new_total as f64;
            }
            pos.quantity = new_total;
        } else {
            // Realize PnL on sell
            let pnl = (price - pos.avg_price) * quantity as f64;
            pos.realized_pnl += pnl;
            self.total_realized_pnl += pnl;
            pos.quantity -= quantity;
        }

        // Remove flat positions
        if pos.quantity == 0 {
            self.positions.remove(&symbol);
        }
    }

    /// Update prices and recalculate risk metrics.
    /// prices: HashMap<symbol, current_price>
    fn tick_update(&mut self, prices: HashMap<String, f64>) {
        let mut total_value = self.initial_capital + self.total_realized_pnl;
        let mut total_unrealized = 0.0;

        for (symbol, pos) in self.positions.iter_mut() {
            if let Some(&price) = prices.get(symbol) {
                pos.current_price = price;
                pos.unrealized_pnl =
                    (price - pos.avg_price) * pos.quantity as f64;
                total_unrealized += pos.unrealized_pnl;
            }
        }

        total_value += total_unrealized;
        self.portfolio_value = total_value;

        // Update peak and drawdown
        if total_value > self.portfolio_peak {
            self.portfolio_peak = total_value;
        }

        let drawdown = self.portfolio_peak - total_value;
        if drawdown > self.max_drawdown {
            self.max_drawdown = drawdown;
            self.max_drawdown_pct =
                drawdown / self.portfolio_peak * 100.0;
        }
    }

    /// Check if a proposed order would violate risk limits.
    /// Returns (allowed: bool, reason: String)
    fn check_order(
        &self,
        symbol: String,
        quantity: i64,
        price: f64,
    ) -> (bool, String) {
        let order_value = quantity as f64 * price;

        // Position concentration check
        let position_pct = order_value / self.portfolio_value;
        if position_pct > self.max_position_pct {
            return (
                false,
                format!(
                    "Position {:.1}% exceeds max {:.1}%",
                    position_pct * 100.0,
                    self.max_position_pct * 100.0
                ),
            );
        }

        // Drawdown check
        let current_dd_pct =
            (self.portfolio_peak - self.portfolio_value)
                / self.portfolio_peak
                * 100.0;
        if current_dd_pct >= self.max_drawdown_limit {
            return (
                false,
                format!(
                    "Drawdown {:.1}% exceeds limit {:.1}%",
                    current_dd_pct, self.max_drawdown_limit
                ),
            );
        }

        // Total exposure check
        let gross_exposure: f64 = self
            .positions
            .values()
            .map(|p| p.market_value().abs())
            .sum::<f64>()
            + order_value;

        let exposure_pct = gross_exposure / self.portfolio_value;
        if exposure_pct > self.max_total_exposure {
            return (
                false,
                format!(
                    "Gross exposure {:.1}% exceeds max {:.1}%",
                    exposure_pct * 100.0,
                    self.max_total_exposure * 100.0
                ),
            );
        }

        (true, "OK".to_string())
    }

    /// Get current portfolio metrics.
    fn get_metrics(&self) -> HashMap<String, f64> {
        let gross_exposure: f64 = self
            .positions
            .values()
            .map(|p| p.market_value().abs())
            .sum();

        let net_exposure: f64 = self
            .positions
            .values()
            .map(|p| p.quantity as f64 * p.current_price)
            .sum();

        let total_unrealized: f64 = self
            .positions
            .values()
            .map(|p| p.unrealized_pnl)
            .sum();

        let mut metrics = HashMap::new();
        metrics.insert("portfolio_value".into(), self.portfolio_value);
        metrics.insert("initial_capital".into(), self.initial_capital);
        metrics.insert("total_realized_pnl".into(), self.total_realized_pnl);
        metrics.insert("total_unrealized_pnl".into(), total_unrealized);
        metrics.insert("total_pnl".into(), self.total_realized_pnl + total_unrealized);
        metrics.insert("gross_exposure".into(), gross_exposure);
        metrics.insert("net_exposure".into(), net_exposure);
        metrics.insert("max_drawdown".into(), self.max_drawdown);
        metrics.insert("max_drawdown_pct".into(), self.max_drawdown_pct);
        metrics.insert("portfolio_peak".into(), self.portfolio_peak);
        metrics.insert("num_positions".into(), self.positions.len() as f64);
        metrics
    }

    /// Get all current positions.
    fn get_positions(&self) -> Vec<Position> {
        self.positions.values().cloned().collect()
    }
}

// ════════════════════════════════════════════════════════════
// Python Module
// ════════════════════════════════════════════════════════════

#[pymodule]
fn nepse_risk_engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RiskEngine>()?;
    m.add_class::<Position>()?;
    Ok(())
}
