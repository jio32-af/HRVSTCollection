# HRVSTCollection — by Satvik, 12

**🎮 [Live interactive playground](https://jio32-af.github.io/HRVSTCollection/)** · **📈 [Flagship app: harvestiq.streamlit.app](https://harvestiq.streamlit.app)**

A curated collection of computational math, physics, AI, and quantitative finance projects built from scratch — no frameworks doing the thinking.

---

## Features

* **8 live browser demos** — wave physics, pathfinding, N-body gravity, compression, Fourier drawing, a black-hole orbital incremental simulation, a Monte Carlo powerhouse (GBM, Heston, jumps, variance reduction), and an encrypted-inference visualizer (from-scratch RNS-CKKS running a neural net on ciphertexts). No install, click and play.
* **3 Python flagships** — a tax-loss harvester on real market data, a TSP solver with a published 5-page benchmark paper, and an 8-layer neural net with hand-written backprop.
* **Real benchmarks** — 400-trial TSP study (0.000%–0.066% optimality gap), loss curves, and fail-case logs kept in-repo.

## Star Projects

Only two projects carry the star: **HRVSTFHE** and **HRVSTLab**.

### HRVSTFHE — RNS-CKKS Encrypted Inference (`HRVSTFHE`)

From-scratch RNS-CKKS homomorphic encryption engine (RNS/NTT/CRT codec, key-switching, rotations, non-interactive bootstrapping) running a noise-aware MLP on ciphertexts (8×8 digits benchmark, in-run bootstrap).

- **What's good:** stdlib-only core with optional NumPy/Numba acceleration and bit-identical fast/pure-Python parity asserted in `selftest`; true non-interactive bootstrapping inside the inference run; documented 128-bit Table-1 parameters (`log2(QP) = 868 ≤ 881`); encrypted-vs-plaintext prediction agreement 1.0 on the eval subset.
- **Caveats:** encrypted inference takes ~170 s for 8 samples (bootstrap-dominated; the <1 s target is not met); full-N inference is still blocked on key storage and hybrid key-switching; toy chains are not 128-bit secure (only `DEFAULT_CHAIN` carries the Table-1 claim, with the qsieve advisory bound exceeded and documented); cross-class absolute logit error can exceed 1e-2 at |logits| ≈ 109 (peak-relative ≈ 1.7e-3); eval uses production entropy, so exact errors and timings vary per run.

### HRVSTLab — Tax-Loss Harvesting Scanner (`HRVSTLab`)

Tax-loss harvesting scanner on real Yahoo Finance data (S&P 500, NASDAQ, and Russell 1000 universes), with FIFO cost-basis accounting; the Barnes–Hut N-body engine (`HRVSTSim`) lives inside this folder.

- **What's good:** real market data via batched `yfinance` downloads with on-disk price caching; fetch-once/slice-freely analysis (instant threshold re-filtering, CSV import, buy-price override, automatic cost-basis lookup); flagship app linked at the top of this README.
- **Caveats:** large monolith modules (`MP.py`, `Engine.py`) with a legacy Streamlit-era top-level flow, guarded by offline smoke tests rather than a full suite; live-network dependence (`yfinance` rate limits, delisted or missing symbols, results change over time); prices older than 30 days are disk-cached and can go stale after corporate actions; trades are simulated/random rather than synced from a brokerage (CSV import is the bridge).

## Tech Stack

* Python (NumPy, SciPy, Numba, pandas, yfinance, Flask) for solvers and finance
* Vanilla HTML/CSS/JS (Canvas, SVG) for every browser demo — zero build step
* GitHub Pages for hosting, GitHub Actions for CI

## Installation & Quick Start

```bash
git clone https://github.com/jio32-af/HRVSTCollection.git
cd HRVSTCollection
pip install -r requirements.txt
```

Run the TSP benchmark checks:

```bash
cd HRVSTTsp
python3 TSP.py selftest
```

Run the neural-net letter mirror (opens in your browser):

```bash
cd ../HRVSTNeural
python3 demo.py
```

Or skip installs entirely — open the [live playground](https://jio32-af.github.io/HRVSTCollection/) and every demo runs in the page.

## Usage Examples

Solve a TSP correctness self-test from the CLI:

```bash
cd HRVSTTsp
python3 TSP.py selftest          # correctness + determinism checks
python3 TSP.py --sizes 100 1000  # scale series over given sizes
```

Drive the from-scratch neural net in three lines of Python:

```python
from network import HRVSTNet  # run with HRVSTNeural/ as the working dir

net = HRVSTNet([4, 8, 8, 16, 16, 8, 8, 4, 2])
pred = net.forward([0.5, -0.5, 0.25, 0.0])
loss, _ = net.train_step([0.5, -0.5, 0.25, 0.0], [0.0, 0.0], lr=0.01)
```

## Project Structure

```text
HRVSTCollection/
├── index.html            # landing page (GitHub Pages)
├── HRVSTWave/            # 2D FDTD wave simulator (browser)
├── HRVSTGraph/           # A* vs Dijkstra vs Greedy lab (browser)
├── HRVSTCompress/        # Huffman + LZW visualizer (browser)
├── HRVSTDraw/            # DFT epicycle studio (browser)
├── HRVSTOrbit/            # black-hole accretion incremental sim (browser)
├── HRVSTQuant/            # Monte Carlo options pricer + Black–Scholes lab (browser)
├── HRVSTFHE/             # RNS-CKKS engine + noise-aware MLP on 8×8 digits, encrypted inference with in-run bootstrap (browser + stdlib Python)
├── HRVSTTsp/             # Euclidean TSP solver + benchmark paper
│   ├── TSP.py
│   └── HRVST_TSP_Benchmark_Paper.pdf
├── HRVSTNeural/          # 8-layer MLP in pure Python
│   ├── network.py, layer.py, activations.py, loss.py
│   ├── train.py, demo.py
├── HRVSTLab/             # tax-loss harvesting scanner (Streamlit); HRVSTSim/ (Barnes–Hut N-body engine, browser) lives inside
├── HRVSTKerr/            # Kerr geodesic + GW engine (Python raytracer + WebGL2 visualizer)
├── requirements.txt
├── CONTRIBUTING.md
└── .github/workflows/ci.yml
```

## Contributing

See [CONTRIBUTING.md](./CONTRIBUTING.md) — small PRs welcome. Keep demos dependency-free and new Python code typed where touched.

## License

MIT — see [LICENSE](./LICENSE).
