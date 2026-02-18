"""
NEPSE Trading System — Web Dashboard Backend
=============================================
FastAPI server providing:
- System status & health monitoring
- Strategy evaluation on demand
- Risk engine metrics
- Dry-run order execution
- Real-time WebSocket updates

Run: python -m dashboard.server
"""

from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger

# ── Ensure project root is on path ──────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import get_settings
from src.execution.order_manager import OrderManager, OrderSide, OrderState
from src.execution.soft_risk import SoftRiskEngine, RiskLevel
from src.execution.coordinator import ExecutionCoordinator
from src.strategy.circuit_breaker import CircuitBreaker
from src.strategy.trend_burst import TrendBurstStrategy, StrategySignal
from src.strategy.value_swing import ValueSwingStrategy
from src.strategy.ladder_climb import LadderClimbStrategy
from src.risk.engine import PythonRiskEngine, create_risk_engine


# ═══════════════════════════════════════════════════════════
# App Setup
# ═══════════════════════════════════════════════════════════

app = FastAPI(title="NEPSE Trading Dashboard", version="1.0.0")

# ── System Components (initialized once) ────────────────────
settings = get_settings()
order_manager = OrderManager()
circuit_breaker = CircuitBreaker()
soft_risk = SoftRiskEngine()
coordinator = ExecutionCoordinator(
    order_manager=order_manager,
    soft_risk=soft_risk,
    circuit_breaker=circuit_breaker,
    dry_run=True,
)
risk_engine = create_risk_engine(
    initial_capital=settings.risk.max_portfolio_value,
    max_position_pct=settings.risk.max_single_stock_pct,
    max_drawdown_limit=settings.risk.max_drawdown_pct,
    force_python=True,
)

strategies = {
    "trend_burst": TrendBurstStrategy(),
    "value_swing": ValueSwingStrategy(),
    "ladder_climb": LadderClimbStrategy(),
}

# ── Event Log ───────────────────────────────────────────────
event_log: list[dict[str, Any]] = []
ws_clients: list[WebSocket] = []

# ── Sample NEPSE symbols ────────────────────────────────────
SAMPLE_SYMBOLS = {
    "Banking": ["NABIL", "NICA", "SBL", "MEGA", "GBIME", "SANIMA", "KBL", "ADBL"],
    "Hydropower": ["NHPC", "BPCL", "RURU", "API", "AKJCL", "SHPC"],
    "Insurance": ["NLIC", "ALICL", "SICL", "HGI", "PLIC"],
    "Microfinance": ["CBBL", "DDBL", "SWBBL", "SMFDB"],
    "Development Bank": ["GBBL", "EDBL", "MDB", "SADBL"],
}


def _log_event(event_type: str, message: str, data: dict | None = None):
    """Add to event log and broadcast."""
    entry = {
        "time": datetime.now(timezone.utc).strftime("%H:%M:%S"),
        "type": event_type,
        "message": message,
        "data": data or {},
    }
    event_log.append(entry)
    if len(event_log) > 200:
        event_log.pop(0)


def _generate_synthetic_data(symbol: str, days: int = 30) -> pd.DataFrame:
    """Generate synthetic OHLCV data for demo/testing."""
    np.random.seed(hash(symbol) % 2**31)
    base_price = 500 + np.random.randint(0, 2000)
    returns = np.random.normal(0.001, 0.02, days)
    close = base_price * np.cumprod(1 + returns)
    return pd.DataFrame({
        "open": close * (1 + np.random.normal(0, 0.005, days)),
        "high": close * (1 + abs(np.random.normal(0, 0.01, days))),
        "low": close * (1 - abs(np.random.normal(0, 0.01, days))),
        "close": close,
        "volume": np.random.randint(5000, 50000, days),
    })


# ═══════════════════════════════════════════════════════════
# Serve Dashboard HTML
# ═══════════════════════════════════════════════════════════

@app.get("/", response_class=HTMLResponse)
async def dashboard():
    """Serve the main dashboard page."""
    html_path = Path(__file__).parent / "index.html"
    return HTMLResponse(content=html_path.read_text())


# ═══════════════════════════════════════════════════════════
# API Endpoints
# ═══════════════════════════════════════════════════════════

@app.get("/api/status")
async def get_status():
    """System-wide status."""
    infra = {}

    # Check Redis
    try:
        import redis.asyncio as aioredis
        r = aioredis.from_url(settings.redis.url)
        await r.ping()
        await r.aclose()
        infra["redis"] = {"status": "connected", "ok": True}
    except Exception as e:
        infra["redis"] = {"status": f"offline ({type(e).__name__})", "ok": False}

    # Check TimescaleDB
    try:
        import psycopg
        conn = await psycopg.AsyncConnection.connect(settings.database.dsn, connect_timeout=3)
        await conn.close()
        infra["timescale"] = {"status": "connected", "ok": True}
    except Exception as e:
        infra["timescale"] = {"status": f"offline ({type(e).__name__})", "ok": False}

    # NaasaX
    infra["naasax"] = {
        "status": "live credentials" if settings.naasax.is_live else "demo mode",
        "ok": settings.naasax.is_live,
    }

    return {
        "system": "NEPSE Trading System v1.0",
        "mode": "DRY RUN" if coordinator.dry_run else "LIVE",
        "time": datetime.now(timezone.utc).isoformat(),
        "infrastructure": infra,
        "risk_engine": "python_fallback",
        "strategies_loaded": list(strategies.keys()),
        "total_orders": len(order_manager._orders),
        "active_orders": len(order_manager.get_active_orders()),
    }


@app.get("/api/risk")
async def get_risk_metrics():
    """Current risk engine metrics."""
    metrics = risk_engine.get_metrics()
    positions = risk_engine.get_positions()
    return {
        "metrics": metrics,
        "positions": [
            {
                "symbol": p.symbol,
                "quantity": p.quantity,
                "avg_price": p.avg_price,
                "current_price": p.current_price,
                "unrealized_pnl": p.unrealized_pnl,
                "market_value": p.quantity * p.current_price,
            }
            for p in positions
        ],
    }


@app.get("/api/circuit-breaker")
async def get_circuit_breaker():
    """Circuit breaker status."""
    return {
        "market_halted": circuit_breaker.is_market_halted,
        "halt_details": {
            "level": circuit_breaker._current_halt.level.value if circuit_breaker._current_halt else None,
            "suspended_for_day": circuit_breaker._current_halt.suspended_for_day if circuit_breaker._current_halt else False,
        } if hasattr(circuit_breaker, '_current_halt') and circuit_breaker._current_halt else {},
        "scrip_limits": {
            sym: {
                "at_upper": info.at_upper_limit,
                "at_lower": info.at_lower_limit,
            }
            for sym, info in circuit_breaker._scrip_states.items()
        } if hasattr(circuit_breaker, '_scrip_states') else {},
    }


@app.post("/api/circuit-breaker/check")
async def check_circuit_breaker(current: float, previous: float):
    """Simulate a circuit breaker check."""
    status = circuit_breaker.check_index(current, previous)
    _log_event(
        "circuit_breaker",
        f"Index check: {previous:.0f} → {current:.0f} ({((current-previous)/previous*100):.1f}%)",
        {"halted": status.halted, "level": status.level.value if status.halted else None},
    )
    return {
        "halted": status.halted,
        "level": status.level.value if status.halted else None,
        "suspended_for_day": status.suspended_for_day,
        "change_pct": (current - previous) / previous * 100,
    }


@app.post("/api/circuit-breaker/reset")
async def reset_circuit_breaker():
    """Reset circuit breaker."""
    circuit_breaker.reset_daily()
    _log_event("circuit_breaker", "Circuit breaker reset for new day")
    return {"status": "reset"}


@app.get("/api/strategies/evaluate/{symbol}")
async def evaluate_strategies(symbol: str):
    """Evaluate all strategies for a symbol using synthetic data."""
    df = _generate_synthetic_data(symbol)
    results = {}

    # TrendBurst
    try:
        signal = strategies["trend_burst"].evaluate(symbol, df)
        results["trend_burst"] = {
            "action": signal.action,
            "price": signal.price,
            "confidence": signal.confidence,
            "stop_loss": signal.stop_loss,
            "take_profit": signal.take_profit,
            "reason": signal.reason,
        }
    except Exception as e:
        results["trend_burst"] = {"action": "ERROR", "reason": str(e)}

    # ValueSwing
    try:
        signal = strategies["value_swing"].evaluate(symbol, df)
        results["value_swing"] = {
            "action": signal.action,
            "price": signal.price,
            "confidence": signal.confidence,
            "stop_loss": signal.stop_loss,
            "take_profit": signal.take_profit,
            "reason": signal.reason,
        }
    except Exception as e:
        results["value_swing"] = {"action": "ERROR", "reason": str(e)}

    # Market data summary
    latest = df.iloc[-1]
    results["market_data"] = {
        "close": round(float(latest["close"]), 2),
        "volume": int(latest["volume"]),
        "high": round(float(latest["high"]), 2),
        "low": round(float(latest["low"]), 2),
        "data_points": len(df),
        "note": "Synthetic data (demo mode)",
    }

    _log_event("strategy", f"Evaluated strategies for {symbol}", results)
    return results


@app.post("/api/execute")
async def execute_trade(
    symbol: str,
    action: str = "ENTER_LONG",
    price: float = 1000.0,
    quantity_pct: float = 0.05,
    strategy: str = "manual",
):
    """Execute a dry-run trade."""
    signal = StrategySignal(
        symbol=symbol,
        action=action,
        strategy=strategy,
        price=price,
        quantity_pct=quantity_pct,
        stop_loss=price * 0.92,
        take_profit=price * 1.15,
        confidence=0.75,
    )

    order = await coordinator.execute_signal(
        signal,
        portfolio_value=settings.risk.max_portfolio_value,
    )

    if order:
        # Update risk engine
        risk_engine.update_position(
            symbol, order.filled_quantity, order.filled_price,
            is_buy=(order.side == OrderSide.BUY),
        )

        _log_event(
            "execution",
            f"{'📈 BUY' if order.side == OrderSide.BUY else '📉 SELL'} "
            f"{order.filled_quantity} {symbol} @ Rs.{order.filled_price:.2f}",
            {"order_id": order.id},
        )

        return {
            "success": True,
            "order": {
                "id": order.id,
                "symbol": order.symbol,
                "side": order.side.value,
                "quantity": order.filled_quantity,
                "price": order.filled_price,
                "state": order.state.value,
                "strategy": order.strategy,
            },
        }

    return {"success": False, "reason": "Order blocked by risk controls"}


@app.get("/api/orders")
async def get_orders():
    """Get all orders."""
    orders = []
    for o in order_manager._orders.values():
        orders.append({
            "id": o.id,
            "symbol": o.symbol,
            "side": o.side.value,
            "quantity": o.quantity,
            "price": o.price,
            "filled_quantity": o.filled_quantity,
            "filled_price": o.filled_price,
            "state": o.state.value,
            "strategy": o.strategy,
            "stop_loss": o.stop_loss,
            "take_profit": o.take_profit,
            "created_at": o.created_at.isoformat(),
        })
    return {"orders": orders}


@app.post("/api/risk/simulate")
async def simulate_price_update(prices: dict[str, float]):
    """Simulate price updates for the risk engine."""
    risk_engine.tick_update(prices)
    _log_event("risk", f"Price update: {prices}")
    return risk_engine.get_metrics()


@app.get("/api/events")
async def get_events():
    """Get event log."""
    return {"events": event_log[-50:]}


@app.get("/api/symbols")
async def get_symbols():
    """Get available symbols by sector."""
    return {"sectors": SAMPLE_SYMBOLS}


@app.post("/api/soft-risk/assess")
async def assess_risk(
    symbol: str,
    side: str = "BUY",
    price: float = 1000.0,
    quantity: int = 100,
    current_ltp: float = 1000.0,
):
    """Run a soft risk assessment."""
    result = soft_risk.assess(
        symbol=symbol,
        side=side,
        target_price=price,
        quantity=quantity,
        current_ltp=current_ltp,
        portfolio_value=settings.risk.max_portfolio_value,
    )
    return {
        "risk_level": result.risk_level.value,
        "slippage_pct": round(result.estimated_slippage_pct * 100, 3),
        "adjusted_quantity": result.adjusted_quantity,
        "adjusted_price": result.adjusted_price,
        "use_limit_order": result.use_limit_order,
        "max_loss": round(result.max_loss_amount, 2),
        "reason": result.reason,
    }


# ═══════════════════════════════════════════════════════════
# WebSocket for real-time updates
# ═══════════════════════════════════════════════════════════

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    ws_clients.append(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        ws_clients.remove(ws)


# ═══════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn

    logger.remove()
    logger.add(sys.stderr, level="INFO")

    print("\n" + "=" * 60)
    print("  NEPSE Trading System — Dashboard")
    print("  Open: http://localhost:8000")
    print("=" * 60 + "\n")

    uvicorn.run(
        "dashboard.server:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
