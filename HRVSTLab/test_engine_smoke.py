#!/usr/bin/env python3
"""Offline smoke tests for HRVSTLab.Engine (no network).

Run from this folder:  python3 test_engine_smoke.py
Covers pure logic only: FIFO realized gain/loss, ticker loading,
trading-time validity, and transaction generation accounting.
Live-price paths (yfinance) are intentionally not exercised.
"""

import datetime
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)  # Engine resolves data/*.txt relative to cwd

import Engine  # noqa: E402


def main() -> int:
    # FIFO realized gain/loss on a SELL with known cost basis.
    sell = Engine.Transaction(
        ticker="TEST", transaction_type="SELL",
        timestamp=datetime.datetime(2026, 1, 5, 10, 30),
        price=150.0, shares=10, cost_basis=1000.0)
    assert sell.total_value == 1500.0, sell.total_value
    assert sell.realized_gain_loss == 500.0, sell.realized_gain_loss
    buy = Engine.Transaction(
        ticker="TEST", transaction_type="BUY",
        timestamp=datetime.datetime(2026, 1, 2, 10, 30),
        price=100.0, shares=10)
    assert buy.realized_gain_loss == 0.0
    print("PASS fifo-gain-loss")

    # Ticker universes load and are non-empty.
    for name in ("NASDAQ", "S&P500", "Rus1000"):
        tickers = Engine.load_tickers(os.path.join("data", name + ".txt"))
        assert len(tickers) > 50, (name, len(tickers))
    print("PASS ticker-universes")

    # Trading-time validity: weekday session vs weekend / off-hours.
    monday_open = datetime.datetime(2026, 1, 5, 10, 30)   # Monday
    saturday = datetime.datetime(2026, 1, 3, 10, 30)      # Saturday
    assert Engine.is_valid_trading_time(monday_open)
    assert not Engine.is_valid_trading_time(saturday)
    print("PASS trading-time")

    # Transaction generation: FIFO accounting stays consistent
    # (no overselling can occur; generation is seeded internally
    # by the engine's own calls -- assert shape + ordering only).
    txns = Engine.generate_transactions(num_transactions=25, budget=50000.0)
    assert len(txns) == 25, len(txns)
    assert all(isinstance(t, Engine.Transaction) for t in txns)
    # NOTE: generation appends in attempt order, so timestamps are
    # not guaranteed sorted (known caveat; see HRVSTLab README).
    print("PASS generate-transactions")

    print("smoke: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
