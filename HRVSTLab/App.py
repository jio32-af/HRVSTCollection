#!/usr/bin/env python3
"""HRVSTLab.App -- compatibility shim; canonical app lives in MP.py.

This file used to be a byte-identical 3,191-line copy of MP.py.
It now re-exports MP so `python App.py`, `import App`, and any
external references keep working with a single source of truth.
Run the real server with:  python MP.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from MP import *  # noqa: F401,F403,E402  (re-export public names)
from MP import app  # noqa: E402,F401

if __name__ == "__main__":
    import MP

    serve = getattr(MP, "_f_serve", None)
    if serve is None:
        raise SystemExit("Flask unavailable; cannot serve (see MP.py)")
    serve()
