# HRVSTKerr — Kerr Black Hole Geodesic & Gravitational Wave Engine

Graduate-level numerical relativity suite built from scratch:
Kerr–Newman geodesic raytracing in Boyer–Lindquist coordinates
(Carter constant, Hamiltonian RK45), Novikov–Thorne relativistic
disk transfer, a binary-inspiral gravitational-wave strain
simulator, and a real-time WebGL2 visualizer.  No relativity
libraries — metric, Christoffel-equivalent derivatives (exact dual
numbers), Dormand–Prince RK45, and disk physics are hand-derived
in this repo.  See [MATH.md](MATH.md) for every equation and
measured tolerance; see [PROGRESS.md](PROGRESS.md) for the phased
verification log.

## Architecture

```
HRVSTKerr/
├── kerr_metric.py            # BL g_uv/g^uv, analytic derivs, horizons,
│                             #   ergosphere, ISCO, photon-orbit params
├── geodesic_integrator.py    # Hamiltonian null geodesics, adaptive
│                             #   RK45, ZAMO camera, invariant monitors
├── accretion_disk.py         # Novikov–Thorne T(r), g-factor, g^4 beaming
├── gravitational_waves.py    # PN inspiral h_+/h_x, chirp mass, WAV export
├── render_cli.py             # Reference PNG raytracer (stdlib encoder)
├── web/index.html            # Standalone WebGL2 visualizer (zero deps)
├── assets/                   # render.png, chirp.wav, chirp.png samples
├── tests/test_physics.py     # 18 exact-benchmark tests
├── MATH.md / PROGRESS.md / README.md
└── .venv/                    # numpy + pytest (not committed)
```

## Quick start

```bash
python3 -m venv .venv
.venv/bin/pip install numpy pytest   # --trusted-host may be needed
.venv/bin/python -m pytest tests/test_physics.py -q   # 18 passed (~9 s)
.venv/bin/python render_cli.py --out assets/render.png \
    --width 320 --height 180 --spin 0.95 --inclination-deg 80 --procs 8
```

Reference render timing (this machine): 160×90 took ~200 s on 12
processes (~0.1 s/ray).  For interactive work use the web
visualizer instead.

## Web visualizer

Open `web/index.html` directly in any WebGL2 browser (no server,
no dependencies — it is a single self-contained file).  Drag to
orbit (damped), scroll/pinch to zoom, arrow keys orbit when the
canvas is focused, `H` toggles the HUD, `D` toggles the disk,
`Q` cycles quality, `G` plays the chirp.  Sliders: Spin a/M
(0–0.998), Inclination θ₀, Exposure; Performance/Ultra quality;
**Play Gravitational Wave Inspiral** synthesizes a 30+30 M☉ chirp
via Web Audio with a live strain oscilloscope.  HDR uses RGBA16F
when `EXT_color_buffer_float` is available, else RGBA8 fallback
(status shown in the HUD); shader/compile failures appear in an
on-screen error banner with the verbatim compiler log.

Honest status: the GLSL path was smoke-tested with a stub harness
(init, 3 frames, controls, audio toggle) but *not* on a real GPU
in the build environment — if your browser reports a shader
error, the banner names the stage and log.

## Verified numbers (see MATH.md §7)

- r_ISCO: 6M (a=0), M (a→M prograde), 9M (retrograde extremal) —
  machine precision at the limits.
- 1,000 near-critical geodesics: |ΔH| ≤ 1.75e-10 (null-cone
  projection disclosed), |ΔQ| ≤ 1.4e-9; shadow b_crit rel. err
  5.8e-10 vs 3√3 M.
- Doppler asymmetry a=0.99/80°: g = 1.382 vs 0.256 (g⁴ ratio ≈850×).
- Peters scaling f ∝ (t_c−t)^{−3/8}: fitted slope −0.3750000000000006.
