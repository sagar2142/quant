-- 007 -- what a live order needs in order to be recorded and bounded.
--
-- Additive and safe to run twice: databases created before this file existed
-- apply it through `python -m apps.cli.migrate` rather than a fresh volume.

-- The price the order was decided against. The session budget is a sum over it,
-- and implementation shortfall is measured from it: without a decision mark the
-- journal could only fall back to the limit price, and a market order has none.
ALTER TABLE orders ADD COLUMN IF NOT EXISTS decision_price NUMERIC(28, 10)
    CHECK (decision_price IS NULL OR decision_price > 0);

-- One row per account per session. The daily-loss limit and the drawdown ladder
-- are both comparisons against a past balance, and a broker reports only the
-- present one. With no history a live account is always at its own peak and
-- both limits pass whatever happens.
CREATE TABLE IF NOT EXISTS account_marks (
    mode           trading_mode NOT NULL,
    session_date   DATE NOT NULL,
    opening_equity NUMERIC(28, 10) NOT NULL CHECK (opening_equity >= 0),
    last_equity    NUMERIC(28, 10) NOT NULL CHECK (last_equity >= 0),
    peak_equity    NUMERIC(28, 10) NOT NULL CHECK (peak_equity >= 0),
    observed_at    TIMESTAMPTZ NOT NULL DEFAULT now(),

    PRIMARY KEY (mode, session_date)
);
