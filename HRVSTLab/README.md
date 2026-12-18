# HRVSTLab — Tax-Loss Harvesting Scanner

Tax-loss harvesting scanner on real Yahoo Finance data (S&P 500,
NASDAQ, and Russell 1000 universes in `data/`), with FIFO
cost-basis accounting. Flagship app: harvestiq.streamlit.app
(see the collection README).

## Layout

- `MP.py` — canonical Flask/WSGI app (`python MP.py`, or serve
  `MP:app` from any WSGI container; `api/index.py` re-exports it
  for Vercel). `App.py` is a thin compatibility shim over `MP.py`.
- `Engine.py` — harvesting engine: batched `yfinance` downloads
  with on-disk price caching, FIFO positions, tax-savings
  estimation. `random_tickers.py` is a thin compatibility shim
  over `Engine.py` (bare universe names like `NASDAQ` resolve to
  `data/NASDAQ.txt`).
- `data/` — ticker universes (`NASDAQ.txt`, `S&P500.txt`,
  `Rus1000.txt`).
- `HRVSTSim/` — Barnes–Hut N-body browser demo (moved here from
  the collection root).
- `test_engine_smoke.py` — offline smoke tests (no network):
  `python3 test_engine_smoke.py` from this folder.

## Run

```bash
pip install -r requirements.txt
python MP.py            # http://127.0.0.1:8000 (HOST/PORT env override)
python3 test_engine_smoke.py
```

## Caveats

- Live-network dependence: `yfinance` rate limits, delisted or
  missing symbols, and results that change over time.
- Prices older than 30 days are disk-cached; older history can
  go stale after corporate actions (splits/dividends reprice
  retroactively, so treat cached closes as approximate).
- Trades are simulated/random unless holdings are imported
  (CSV import / manual entry).
- Large monolith modules (`MP.py`, `Engine.py`) with a legacy
  Streamlit-era top-level flow; behavior is guarded by the
  smoke tests above, not a full test suite. Set `GA_API_SECRET`
  in the environment (never commit secrets).
