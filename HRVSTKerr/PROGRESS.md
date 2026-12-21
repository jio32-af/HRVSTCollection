# HRVSTKerr — PROGRESS.md

Master's-level Kerr black hole geodesic & gravitational-wave engine.
Spec: `/Users/satvik/Downloads/HRVSTKerr_muse_ember_prompt.txt`
(executed exactly, one phase at a time with verification gates).
Units: geometrized G = c = 1 unless stated (M, a in length units;
most tests use M = 1). Start: 2026-12-21 10:30 CST. Env:
`HRVSTKerr/.venv` (numpy + pytest; installed with
`pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org`
because the sandbox CA store rejects PyPI TLS).

Direction notes (sub-agents, 2026-12-21): UX — collapsible glass HUD
top-left, exact slider labels, named error banners, keyboard/a11y;
Art — Gargantua read (thin disk, secondary lensed arcs, hairline
photon ring), blackbody palette white-blue inner → ember outer,
bloom threshold 1.2 / strength 0.65, ACES exposure 1.1, defaults
spin 0.95 / inclination 80° for first-frame Doppler asymmetry
(UX suggested 0.90/75°; art direction adopted for the visual read).

---

## Phase 1 — Metric & Conserved Invariants (`kerr_metric.py`) ✔

Implemented: `sigma`, `delta` (Kerr–Newman Δ = r² − 2Mr + a² + Q²),
`metric_covariant`, `metric_contravariant`,
`metric_contravariant_derivs` (exact dual-number analytic
derivatives), `horizons`, `ergosphere_radius`, `omega_zamo`,
`isco_radius` (Bardeen polynomial x⁴ − 6x² ± 8a*x − 3a*² = 0 in
x = √(r/M), np.roots + 60-digit Decimal Newton polish),
`photon_orbit_params` (ξ(r), η(r)), `radial_potential`,
`photon_sphere_radii` (η = 0 cubic x³ − 3x ± 2a* = 0),
`schwarzschild_bcrit`.

Gate 1 results (M = 1):
- r_ISCO(a=0) = 6.000000000000 (rel err 1.5e-16); r_ISCO(a=1, pro)
  = 1.000000000000 (rel err 0.0 after Decimal polish; float Newton
  stalled at 3.6e-6 from cancellation at the double root);
  retrograde extremal = 9.000000000000. Known values reproduced:
  a*=0.5 → 4.2330025 / 7.5545847; a*=0.9 → 2.3208830 / 8.7173523.
- r_+ (a=0) = 2.0 exactly. Metric inverse: max |g·g⁻¹ − I| < 2.3e-16.
  Analytic derivs vs central FD: max diff 6.7e-11 (r), 4.5e-11 (θ).
  Photon params: |R| < 6e-14, |R′| < 6e-8 (FD noise) at test radii.
  Photon radii a*=0.9: prograde 1.5578546, retrograde 3.9102679.
- pytest (Phase-1 subset): 8 passed.

Next actions: Phase 2 geodesic integrator.

---

## Phase 2 — Null Geodesic Integrator (`geodesic_integrator.py`) ✔

Implemented: Hamiltonian RHS from exact analytic metric derivatives
(p_t, p_phi exact constants), adaptive Dormand–Prince RK45 with
scaled error control (default rtol 1e-12), Gram–Schmidt ZAMO tetrad
camera (`camera_state`), horizon-capture / escape / disk-crossing
termination with crossing refinement (integration continues past
crossings for secondary images), invariant monitors (`hamiltonian`,
`carter_Q`, `constants`). Null-cone constraint projection adjusts
p_r only after each accepted step (closest root of the H = 0
quadratic); pre-projection drift is tracked honestly as
`max_H_drift_raw`.

Gate 2 results (full run, /tmp/gate2_check.py, seed 20261221,
1000 rays, a ∈ {0, 0.5, 0.9, 0.99}, r0 ∈ [25, 60]M):
- Worst projected |ΔH| = 1.746e-10 (< 1e-7 ✔); worst |ΔQ| = 1.399e-09
  (< 1e-7 ✔); statuses escaped 490 / captured 510; 261.5 s.
  Without projection worst raw |ΔH| was 9.5e-6 (long near-critical
  spirals; tolerance tightening alone did not fix it — 1e-13 was
  worse, 1.17e-5 — hence projection, disclosed here and in code).
- Schwarzschild shadow b_crit by bisection (28 iterations):
  measured 5.1961524197 vs 3√3 = 5.1961524227, rel err 5.8e-10 (< 1e-4 ✔).
- pytest: 12 passed (Phase 1 + Phase 2 subsets).

Next actions: Phase 3 disk + GW + full test suite.

---

## Phase 3 — Disk Transfer, Gravitational Waves & Test Suite ✔

Implemented: `accretion_disk.py` — `omega_k`, circular E/Lz,
Novikov–Thorne flux profile (zero-torque at ISCO, log-grid
cumulative integral), `novikov_thorne_T`, `color_temperature_kelvin`
(1500–12000 K mapping), `blackbody_rgb` (Tanner–Helland),
`emitter_4velocity`, `redshift_g` (p·u_obs / p·u_emit with ZAMO
observer). `gravitational_waves.py` — `chirp_mass`, `tau_of_f`,
`inspiral_waveform` (h+, hx; analytic τ(f) inversion + trapezoid
phase), `peters_slope`, `chirp_audio_samples`, `write_wav`
(16-bit PCM). Assets: `assets/chirp.wav` (6 s, 44.1 kHz, 20→800 Hz
time-scaled), `assets/chirp.png` (waveform + f(t) plot).

Gate 3 results:
- pytest: 18 passed (8 Phase-1 + 4 Phase-2 + 6 Phase-3).
- Novikov–Thorne: T(r_isco) = 0 exactly; a=0 peak T_geo = 0.1090 at
  r = 11.36M; a=0.9 peak 0.2364 at r = 3.07M; falls outward.
- Doppler asymmetry (a = 0.99, θ0 = 80°, r0 = 30M, symmetric
  screen rays sx = ±0.14): approaching g = 1.382 (blueshift),
  receding g = 0.256; g⁴ intensity ratio ≈ 850× (> 20× gate) ✔.
- Peters scaling: fitted log f vs log τ slope = −0.3750000
  (exact −3/8 within 6e-16) ✔. Chirp mass 30+30 M☉ = 26.116 M☉ ✔.

Next actions: Phase 4 render_cli + WebGL2 visualizer + docs.

---

## Phase 4 — WebGL2 Visualizer, Renderer & Documentation ✔

Implemented: `render_cli.py` (exact Hamiltonian traces per pixel,
NT disk shading with g⁴ beaming, secondary crossings, stdlib PNG
encoder, multiprocessing rows). Sample render `assets/render.png`
160×90, spin 0.95, incl. 80°, 204 s / 12 procs (~0.1 s/ray at
rtol 1e-9) — visually verified: shadow, upper/lower lensed arcs,
right-side beaming. `web/index.html`: standalone WebGL2 app —
GLSL ES 3.00 Mino-time geodesic raymarcher from the analytic ZAMO
tetrad (conserved E/Lz/Q per ray, RK4, turning-point sign flips),
fBm disk plasma sheared by Ω_K(r), separable thresholded Gaussian
bloom (luminance smoothstep 1.0–1.6), ACES + vignette, RGBA16F
with RGBA8 fallback (`EXT_color_buffer_float` checked), temporal
sub-pixel jitter AA, damped drag orbit + pinch/wheel zoom,
spin/inclination/exposure sliders, disk toggle,
Performance/Ultra, collapsible glass HUD, keyboard shortcuts,
Web Audio chirp (30+30 M☉, 6 s) + live oscilloscope, on-screen
shaderCompile/link error banner with verbatim logs. `MATH.md`
(§§1–7, incl. disclosed shader approximations) and `README.md`
written; collection README structure updated.

Final verification:
- pytest: 18 passed in 9.4 s (rerun on final bytes).
- Sample render regenerated and visually inspected (above).
- JS syntax: parses clean (JXA SyntaxError-free; initial `$`
  helper renamed to `el` for strict engines).
- Web smoke (JXA DOM/WebGL stub harness on the exact page script):
  SMOKE_OK — init, 3 frames via real rAF callbacks, spin slider
  (ISCO 0.5 → 4.233 ✔ matches Python), keyboard disk toggle,
  pointer-drag orbit (Δφ = 0.200), chirp play/stop (264,600
  samples), scope draw.  Re-run after the bloom-threshold edit.
- GLSL: all shaders begin `#version 300 es` + `precision highp
  float;`; float-literal lint clean (bare ints only in comments /
  int loop vars / layout qualifier).  No browser/GPU or
  glslangValidator exists in this environment, so on-GPU shader
  compilation remains UNVERIFIED — the page's error banner will
  name the failing stage/log in a real browser.

All phases complete. Remaining known limitations: shader disk
profile is an analytic NT fit (Python integrates NT exactly);
shader is Kerr-only (Q=0) while Python carries charge; Python
renderer is slow (~0.1 s/ray); on-GPU WebGL2 run unverified here.
