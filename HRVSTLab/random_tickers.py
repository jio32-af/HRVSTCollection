#!/usr/bin/env python3
"""HRVSTLab.random_tickers -- compatibility shim over Engine.py.

This file used to be a near-duplicate of Engine.py (identical except
ticker-file paths in `generate_transactions`). The canonical
implementation is Engine.py; this shim re-exports it so existing
`import random_tickers as rt` callers (MP.py) keep working.

One compatibility behavior is preserved: bare universe names such
as "NASDAQ" (the old root-level files) resolve to data/NASDAQ.txt
when the bare path does not exist.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from Engine import *  # noqa: F401,F403,E402
from Engine import main  # noqa: E402,F401

_engine_load_tickers = load_tickers  # noqa: F821 (imported from Engine)


def load_tickers(file_path):  # noqa: F811 (compat wrapper, see docstring)
    try:
        return _engine_load_tickers(file_path)
    except FileNotFoundError:
        fallback = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "data", os.path.basename(file_path) + ".txt")
        return _engine_load_tickers(fallback)


if __name__ == "__main__":
    main()
