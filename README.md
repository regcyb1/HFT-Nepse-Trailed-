# NEPSE HFT — Algorithmic Trading & Forecasting System

> **Headless algorithmic trading system for the Nepal Stock Exchange (NEPSE) via the Naasa X portal.**
> Combines ARIMA-GARCH, BiLSTM-Transformer, and FinBERT sentiment analysis into a multi-modal forecasting engine with automated execution.

**Author:** Sudip Regmi  
**License:** MIT  
**Python:** 3.12+  

---

## Table of Contents

- [Quick Start](#quick-start)
- [Architecture](#architecture)
- [Setup Guide](#setup-guide)
- [Running the System](#running-the-system)
- [Strategies Explained](#strategies-explained)
- [Risk Management](#risk-management)
- [Forecasting Engine](#forecasting-engine)
- [Configuration Reference](#configuration-reference)
- [Testing](#testing)
- [Deployment (Production)](#deployment-production)
- [Troubleshooting](#troubleshooting)

---

## 🚀 Quick Start (Recommended: GUI Mode)

This mode runs **without Docker** and provides a professional web interface.

```bash
# 1. Open Terminal and enter the project folder
cd "/Users/regcyb/Desktop/Work_Study/Self Projects/Money"

# 2. Activate the virtual environment
source .venv/bin/activate

# 3. Start the Web Dashboard
python -m dashboard.server
```
Now open **[http://localhost:8000](http://localhost:8000)** in your browser.

---

## 🛠 Detailed Setup Guide (Step-by-Step)

### 1. Environment Preparation
If you haven't already, install the dependencies:
```bash
# Install everything (Run once)
pip install -e ".[dev]"
pip install fastapi "uvicorn[standard]"
```

### 2. Configuration (`.env`)
The system needs a `.env` file to know your settings.
```bash
# If you don't have a .env file yet:
cp .env.example .env
```
**Important:** I have pre-configured `.env` with `demo` credentials. This allows the system to run in "Dry Run" mode without needing your real NaasaX password.

### 3. Starting the Dashboard
The dashboard is the easiest way to control the system:
```bash
python -m dashboard.server
```
- **Overview Tab:** Check if system is "Online".
- **Strategies Tab:** Click a symbol (e.g., NABIL) to see AI predictions.
- **Orders Tab:** Watch simulated trades happen.

---

## 🐳 Docker Infrastructure (Optional)

If you want to use the full database features (persistent history), you need Docker.

### How to start Docker on Mac:
1. Open **Docker Desktop** from your Applications folder.
2. Wait for the whale icon in the top menu bar to stop moving (it should say "Docker Desktop is running").
3. Go back to your terminal and run:
```bash
docker-compose up -d
```

### Troubleshooting "Cannot connect to Docker daemon":
If you see this error, it means **Docker Desktop is not open**. 
- **Solution:** Press `Cmd + Space`, type "Docker", and hit Enter. Wait 1 minute, then try the `docker-compose` command again.

### Initializing the Database:
Once Docker is running, set up the tables:
```bash
# This command creates the necessary folders and tables
psql "postgresql://nepse_bot:nepse_dev_pass@localhost:5432/nepse" < scripts/init_db.sql
```

---

## 💻 Running the Trading Engine (CLI)

If you prefer the terminal over the GUI:

### Mode A: Dry Run (Safe Simulation)
```bash
python main.py
```

### Mode B: Live Trading (⚠️ Real Money)
```bash
python main.py --live
```

**Running WITHOUT Docker:**
- The system works in **offline/dry-run mode** without Redis, TimescaleDB, or RabbitMQ
- Tests run completely offline
- Strategy evaluation and risk checks work without any infrastructure

#### 4. Optional: Rust Risk Engine

The system includes a Python fallback risk engine that is automatically used when Rust is not compiled. To use the Rust engine for microsecond-latency risk checks:

```bash
# Install maturin
pip install maturin

# Compile and install
cd risk_engine
maturin develop --release
cd ..
```

#### 5. Install Playwright browsers (for live trading)

```bash
playwright install chromium
```

---

## Running the System

### Mode 1: Dry Run (Default — No Real Trading)

```bash
python main.py
```

This mode:
- ✅ Connects to data sources
- ✅ Runs the full forecasting engine
- ✅ Evaluates all strategies
- ✅ Simulates order fills
- ❌ Does NOT place real orders

### Mode 2: Live Trading

```bash
python main.py --live
```

> ⚠️ **WARNING:** This mode places REAL orders on NaasaX. Ensure your credentials in `.env` are correct and you understand the risk parameters.

### Mode 3: Background Workers (Celery)

```bash
# Start the worker
celery -A tasks worker -l info -c 4

# Start the beat scheduler (periodic tasks)
celery -A tasks beat -l info
```

Background tasks run automatically:
| Task | Interval | Purpose |
|------|----------|---------|
| Sentiment scraping | 15 min | ShareSansar/NepaliPaisa headlines |
| OHLCV sync | 1 min | Redis → TimescaleDB |
| Forecast cycle | 5 min | Run all models |
| Health check | 30 sec | Redis/DB connectivity |

### Mode 4: Individual Module Testing

```bash
# Test ARIMA-GARCH with synthetic data
python -m src.forecasting.arima_garch

# Test circuit breaker logic
python -m src.strategy.circuit_breaker

# Test NEPSE API client
python -m src.data.nepse_client

# Test the risk engine
python -c "
from src.risk.engine import create_risk_engine
engine = create_risk_engine()
engine.update_position('NABIL', 100, 1000.0, True)
engine.tick_update({'NABIL': 1050.0})
print(engine.get_metrics())
"
```

---

## Strategies Explained

### 1. TrendBurst (Momentum)

**When:** Hydropower/Banking stocks in uptrend  
**Entry:** Price breaks 20-period high + volume > 2× average  
**Exit:** Trailing stop at 2× ATR below entry  
**Position Size:** Volatility-adjusted (2% risk per trade)

```
Entry Signal:
  ├── Price > 20-period high ✓
  ├── Volume > 2× average   ✓
  └── ATR-based stop loss calculated
```

### 2. ValueSwing (Mean Reversion)

**When:** Oversold stocks in range-bound markets  
**Entry:** Price below 2σ Bollinger Band + RSI < 30  
**Exit:** Price returns to SMA-20 (mean) or time-stop at 10 candles  
**Position Size:** Half-Kelly criterion

```
Entry Signal:
  ├── Price < Lower Bollinger Band ✓
  ├── RSI(14) < 30               ✓
  └── Hard stop at -8%
```

### 3. LadderClimb (Floorsheet Anomaly)

**When:** Broker accumulation detected  
**Entry:** Single broker has >15% of daily volume + buying across 5+ price levels  
**Exit:** Distribution pattern detected or distribution from same broker  
**Position Size:** Fixed 8% of portfolio

```
Detection:
  ├── Single broker > 15% volume  ✓
  ├── 5+ unique price levels      ✓ (Ladder pattern)
  └── Small average lot size      ✓ (Not block trade)
```

---

## Risk Management

### Circuit Breakers (NEPSE-Specific)

| Level | Threshold | Action |
|-------|-----------|--------|
| **Level 1** | ±4% index | 15-minute trading halt |
| **Level 2** | ±5% index | 15-minute trading halt |
| **Level 3** | ±6% index | Trading suspended for the day |
| **Scrip** | ±10% daily | Individual stock locked |

The system **automatically pauses all trading** when circuit breakers trigger.

### Soft Risk Levels (Slippage Control)

| Level | Slippage | Action |
|-------|----------|--------|
| 🟢 GREEN | < 0.3% | Execute at market |
| 🟡 YELLOW | 0.3–1.0% | Reduce qty by 30%, use limit order |
| 🔴 RED | > 1.0% | **Reject order entirely** |

### Portfolio Risk Limits

| Parameter | Default | Env Variable |
|-----------|---------|-------------|
| Max position per stock | 15% | `MAX_SINGLE_STOCK_PCT` |
| Max sector exposure | 30% | `MAX_SECTOR_PCT` |
| Max total exposure | 80% | `MAX_PORTFOLIO_EXPOSURE` |
| Max drawdown (kill switch) | 10% | `MAX_DRAWDOWN_PCT` |
| Hard stop loss per trade | 8% | `STOP_LOSS_PCT` |
| Daily trade limit | 20 trades | Hardcoded in coordinator |

---

## Forecasting Engine

### Model Stack

```
┌──────────────────────┐
│   ARIMA-GARCH(1,1)   │ ← Conditional mean + volatility
│   (Linear Layer)      │    Weight: 30%
├──────────────────────┤
│   BiLSTM-Transformer │ ← Momentum patterns
│   (Temporal Layer)    │    Weight: 50%
├──────────────────────┤
│   FinBERT Sentiment  │ ← News-driven sentiment
│   (Sentiment Layer)   │    Weight: 20%
├──────────────────────┤
│   XGBoost Ensemble   │ ← Meta-learner combines all
│   (Stacking Layer)    │
└──────────────────────┘
```

### Output: Trading Signal

```python
Signal(
    symbol="NABIL",
    direction="UP",           # UP / DOWN / NEUTRAL
    confidence=0.82,          # 0.0 - 1.0
    volatility=1.34,          # From GARCH
    sentiment_score=0.45,     # -1.0 to +1.0
    herd_behavior=False,      # >70% uniform sentiment
)
```

A signal is **actionable** when `confidence > 0.6` and no Herd Behavior is detected.

### Training the Models

```python
from src.forecasting.lstm_transformer import LSTMTransformerPredictor
import numpy as np

# LSTM-Transformer training
predictor = LSTMTransformerPredictor(input_dim=7)
data = np.random.randn(500, 7).astype(np.float32)  # Replace with real OHLCV
history = predictor.train(data, epochs=50, batch_size=32)
predictor.save("models/lstm_nabil.pt")

# ARIMA-GARCH auto-fits on each prediction call
from src.forecasting.arima_garch import ArimaGarchModel
import pandas as pd

model = ArimaGarchModel()
prices = pd.Series([...])  # Your close prices
forecast = model.fit(prices)
# forecast.mean_forecast, forecast.volatility_forecast
```

---

## Configuration Reference

### `.env` Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `NAASA_CLIENT_CODE` | `demo` | NaasaX login ID |
| `NAASA_PASSWORD` | `demo` | NaasaX password |
| `NAASA_URL` | `https://x.naasasecurities.com.np` | Portal URL |
| `TSDB_HOST` | `localhost` | TimescaleDB host |
| `TSDB_PORT` | `5432` | TimescaleDB port |
| `TSDB_DB` | `nepse` | Database name |
| `TSDB_USER` | `nepse_bot` | DB username |
| `TSDB_PASSWORD` | `nepse_dev_pass` | DB password |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis URL |
| `FINBERT_MODEL` | `ProsusAI/finbert` | HuggingFace model |
| `MAX_PORTFOLIO_VALUE` | `1000000` | Total capital |
| `MAX_PORTFOLIO_EXPOSURE` | `0.80` | Max % invested |
| `MAX_SINGLE_STOCK_PCT` | `0.15` | Max per-stock % |
| `MAX_DRAWDOWN_PCT` | `10.0` | Kill-switch % |
| `STOP_LOSS_PCT` | `0.08` | Per-trade stop % |
| `LOG_LEVEL` | `INFO` | Logging verbosity |

### `config/symbols.yaml`

Edit this to change tracked symbols:

```yaml
sectors:
  banking:
    - NABIL
    - NICA
    - SBL
    - MEGA
  hydropower:
    - NHPC
    - BPCL
    - RURU
    - API
  # ... add more
```

---

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ -v --cov=src --cov-report=term

# Run specific test class
pytest tests/test_system.py::TestCircuitBreaker -v

# Run specific test
pytest tests/test_system.py::TestPythonRiskEngine::test_pnl_calculation -v
```

**Current test status: 49/49 passing ✅**

Test coverage by module:
| Module | Tests | Status |
|--------|-------|--------|
| Settings & Config | 3 | ✅ |
| Circuit Breaker | 11 | ✅ |
| Order Manager | 8 | ✅ |
| Soft Risk Engine | 4 | ✅ |
| TrendBurst Strategy | 3 | ✅ |
| ValueSwing Strategy | 2 | ✅ |
| LadderClimb Strategy | 3 | ✅ |
| Python Risk Engine | 9 | ✅ |
| NEPSE Client | 2 | ✅ |
| Execution Coordinator | 4 | ✅ |

---

## Deployment (Production)

### Docker Full Stack

```bash
# Start everything
docker-compose up -d

# Check logs
docker-compose logs -f

# Stop
docker-compose down
```

### Recommended Hardware

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| CPU | 4 cores | 8+ cores |
| RAM | 8 GB | 16 GB |
| Storage | 20 GB | 100 GB SSD |
| GPU | Not required | NVIDIA GPU (LSTM training) |
| Network | Stable broadband | Low-latency connection |

### Production Checklist

- [ ] Set real NaasaX credentials in `.env`
- [ ] Start Docker infrastructure
- [ ] Initialize TimescaleDB schema
- [ ] Run test suite (verify all pass)
- [ ] Start with dry-run mode first
- [ ] Monitor logs for 1+ trading day
- [ ] Verify circuit breaker timing matches NEPSE schedule
- [ ] Start Celery workers for background tasks
- [ ] Switch to live mode once confident

---

## Troubleshooting

### Docker Not Running

```
ERROR: Cannot connect to the Docker daemon
```

**Solution:** Open Docker Desktop and wait for it to start, then retry `docker-compose up -d`.

**Alternative:** Run in offline mode (tests and dry-run work without Docker).

### NaasaX Login Fails

```
ERROR: Login failed - invalid credentials
```

**Solutions:**
1. Verify `NAASA_CLIENT_CODE` and `NAASA_PASSWORD` in `.env`
2. Try logging in manually at `x.naasasecurities.com.np` first
3. Check if your account has 2FA enabled (not supported yet)
4. NaasaX may be down during off-hours

### FinBERT Model Download Slow

The FinBERT model (~400MB) downloads on first use:

```bash
# Pre-download the model
python -c "from transformers import pipeline; pipeline('sentiment-analysis', model='ProsusAI/finbert')"
```

### ARIMA Model Fails

```
ERROR: Need at least 60 data points
```

**Solution:** Ensure you have sufficient historical data. The ARIMA model needs minimum 60 daily close prices.

### Redis Connection Refused

```
ERROR: Connection refused - redis://localhost:6379
```

**Solutions:**
1. Start Docker: `docker-compose up -d redis`
2. Or install Redis locally: `brew install redis && redis-server`

### Rust Risk Engine Not Found

This is normal — the system automatically falls back to the Python risk engine:

```
INFO: 🐍 Using Python risk engine fallback
```

To use the Rust engine, compile it with:
```bash
pip install maturin
cd risk_engine && maturin develop --release
```

---

## Project Structure

```
Money/
├── main.py                    # Entry point / orchestrator
├── tasks.py                   # Celery background tasks
├── pyproject.toml             # Python dependencies
├── docker-compose.yml         # Infrastructure services
├── Cargo.toml                 # Rust workspace root
├── .env                       # Your credentials (git-ignored)
├── .env.example               # Template
│
├── config/
│   ├── settings.py            # Pydantic configuration
│   └── symbols.yaml           # Tracked NEPSE symbols
│
├── scripts/
│   └── init_db.sql            # TimescaleDB schema
│
├── src/
│   ├── headless/              # Browser automation
│   │   ├── auth.py            # NaasaX login
│   │   ├── ws_interceptor.py  # WebSocket capture
│   │   └── dom_executor.py    # In-chart orders
│   │
│   ├── data/                  # Data ingestion
│   │   ├── redis_cache.py     # Tick pipeline
│   │   ├── timescale_store.py # Historical storage
│   │   ├── nepse_client.py    # NEPSE API
│   │   └── sentiment_scraper.py # News scraping
│   │
│   ├── forecasting/           # Prediction models
│   │   ├── arima_garch.py     # ARIMA-GARCH(1,1)
│   │   ├── lstm_transformer.py # BiLSTM-Transformer
│   │   ├── finbert_sentiment.py # FinBERT scorer
│   │   └── ensemble.py        # Meta-learner
│   │
│   ├── strategy/              # Trading strategies
│   │   ├── circuit_breaker.py # NEPSE guardrails
│   │   ├── trend_burst.py     # Momentum
│   │   ├── value_swing.py     # Mean reversion
│   │   └── ladder_climb.py    # Floorsheet anomaly
│   │
│   ├── execution/             # Order execution
│   │   ├── order_manager.py   # State machine
│   │   ├── soft_risk.py       # Slippage control
│   │   └── coordinator.py     # Execution pipeline
│   │
│   └── risk/                  # Risk management
│       └── engine.py          # Python fallback
│
├── risk_engine/               # Rust risk engine
│   ├── Cargo.toml
│   └── src/lib.rs
│
└── tests/
    └── test_system.py         # 49 tests
```
