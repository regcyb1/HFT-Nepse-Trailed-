-- ═══════════════════════════════════════════════════════════
-- NEPSE HFT System — TimescaleDB Schema Initialization
-- Runs automatically on first docker-compose up
-- ═══════════════════════════════════════════════════════════

-- Enable TimescaleDB extension
CREATE EXTENSION IF NOT EXISTS timescaledb;

-- ─── 1-second OHLCV tick table (raw stream from WebSocket) ──
CREATE TABLE IF NOT EXISTS ohlcv_1s (
    time        TIMESTAMPTZ     NOT NULL,
    symbol      VARCHAR(20)     NOT NULL,
    open        DOUBLE PRECISION NOT NULL,
    high        DOUBLE PRECISION NOT NULL,
    low         DOUBLE PRECISION NOT NULL,
    close       DOUBLE PRECISION NOT NULL,
    volume      BIGINT          NOT NULL DEFAULT 0
);

-- Convert to hypertable (chunk interval = 1 day)
SELECT create_hypertable(
    'ohlcv_1s', 'time',
    chunk_time_interval => INTERVAL '1 day',
    if_not_exists => TRUE
);

-- Index for fast symbol + time range queries
CREATE INDEX IF NOT EXISTS idx_ohlcv_1s_symbol_time
    ON ohlcv_1s (symbol, time DESC);

-- ─── Continuous Aggregates for higher timeframes ────────────

-- 1-minute candles
CREATE MATERIALIZED VIEW IF NOT EXISTS ohlcv_1m
WITH (timescaledb.continuous) AS
SELECT
    time_bucket('1 minute', time) AS bucket,
    symbol,
    first(open, time)  AS open,
    max(high)          AS high,
    min(low)           AS low,
    last(close, time)  AS close,
    sum(volume)        AS volume
FROM ohlcv_1s
GROUP BY bucket, symbol
WITH NO DATA;

-- 5-minute candles
CREATE MATERIALIZED VIEW IF NOT EXISTS ohlcv_5m
WITH (timescaledb.continuous) AS
SELECT
    time_bucket('5 minutes', time) AS bucket,
    symbol,
    first(open, time)  AS open,
    max(high)          AS high,
    min(low)           AS low,
    last(close, time)  AS close,
    sum(volume)        AS volume
FROM ohlcv_1s
GROUP BY bucket, symbol
WITH NO DATA;

-- 1-hour candles
CREATE MATERIALIZED VIEW IF NOT EXISTS ohlcv_1h
WITH (timescaledb.continuous) AS
SELECT
    time_bucket('1 hour', time) AS bucket,
    symbol,
    first(open, time)  AS open,
    max(high)          AS high,
    min(low)           AS low,
    last(close, time)  AS close,
    sum(volume)        AS volume
FROM ohlcv_1s
GROUP BY bucket, symbol
WITH NO DATA;

-- 1-day candles
CREATE MATERIALIZED VIEW IF NOT EXISTS ohlcv_1d
WITH (timescaledb.continuous) AS
SELECT
    time_bucket('1 day', time) AS bucket,
    symbol,
    first(open, time)  AS open,
    max(high)          AS high,
    min(low)           AS low,
    last(close, time)  AS close,
    sum(volume)        AS volume
FROM ohlcv_1s
GROUP BY bucket, symbol
WITH NO DATA;

-- ─── Continuous aggregate refresh policies ──────────────────
SELECT add_continuous_aggregate_policy('ohlcv_1m',
    start_offset    => INTERVAL '2 hours',
    end_offset      => INTERVAL '1 minute',
    schedule_interval => INTERVAL '1 minute',
    if_not_exists   => TRUE
);

SELECT add_continuous_aggregate_policy('ohlcv_5m',
    start_offset    => INTERVAL '12 hours',
    end_offset      => INTERVAL '5 minutes',
    schedule_interval => INTERVAL '5 minutes',
    if_not_exists   => TRUE
);

SELECT add_continuous_aggregate_policy('ohlcv_1h',
    start_offset    => INTERVAL '2 days',
    end_offset      => INTERVAL '1 hour',
    schedule_interval => INTERVAL '1 hour',
    if_not_exists   => TRUE
);

SELECT add_continuous_aggregate_policy('ohlcv_1d',
    start_offset    => INTERVAL '7 days',
    end_offset      => INTERVAL '1 day',
    schedule_interval => INTERVAL '1 day',
    if_not_exists   => TRUE
);

-- ─── Retention policy: drop raw ticks older than 30 days ────
SELECT add_retention_policy('ohlcv_1s',
    INTERVAL '30 days',
    if_not_exists => TRUE
);

-- ─── Sentiment scores table ────────────────────────────────
CREATE TABLE IF NOT EXISTS sentiment_scores (
    time        TIMESTAMPTZ     NOT NULL,
    symbol      VARCHAR(20)     NOT NULL,
    source      VARCHAR(50)     NOT NULL,
    headline    TEXT            NOT NULL,
    score       DOUBLE PRECISION NOT NULL,
    label       VARCHAR(10)     NOT NULL,
    herd_flag   BOOLEAN         DEFAULT FALSE
);

SELECT create_hypertable(
    'sentiment_scores', 'time',
    chunk_time_interval => INTERVAL '7 days',
    if_not_exists => TRUE
);

-- ─── Trade log table ───────────────────────────────────────
CREATE TABLE IF NOT EXISTS trades (
    id              BIGSERIAL       PRIMARY KEY,
    created_at      TIMESTAMPTZ     NOT NULL DEFAULT NOW(),
    symbol          VARCHAR(20)     NOT NULL,
    side            VARCHAR(4)      NOT NULL CHECK (side IN ('BUY', 'SELL')),
    quantity        INTEGER         NOT NULL,
    price           DOUBLE PRECISION NOT NULL,
    strategy        VARCHAR(30)     NOT NULL,
    status          VARCHAR(15)     NOT NULL DEFAULT 'PENDING',
    filled_at       TIMESTAMPTZ,
    filled_price    DOUBLE PRECISION,
    pnl             DOUBLE PRECISION,
    notes           TEXT
);

CREATE INDEX IF NOT EXISTS idx_trades_symbol ON trades (symbol, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_trades_status ON trades (status);
