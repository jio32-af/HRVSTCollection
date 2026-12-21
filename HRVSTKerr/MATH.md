# HRVSTKerr — MATH.md

Code-grounded derivation of every equation in this repository.
File/function names are exact. Units: geometrized G = c = 1 in
`kerr_metric.py` / `geodesic_integrator.py` / `accretion_disk.py`
(mass M, spin a, charge Q in length units; tests use M = 1);
SI conversions only in `gravitational_waves.py` (solar masses via
`TSUN = G M_sun/c^3 = 4.9254909476e-6 s`).

## 1. Kerr–Newman metric in Boyer–Lindquist coordinates

`kerr_metric.sigma(r, θ, a) = r² + a²cos²θ`,
`kerr_metric.delta(r, M, a, Q) = r² − 2Mr + a² + Q²`.  Signature
(−,+,+,+), coordinate order (t, r, θ, φ).  Covariant components
(`metric_covariant`), with w ≡ 2Mr − Q²:

- g_tt = −(1 − w/Σ)
- g_tφ = −a sin²θ · w/Σ
- g_φφ = sin²θ · (r² + a² + a²sin²θ · w/Σ)
- g_rr = Σ/Δ,  g_θθ = Σ

Contravariant components (`metric_contravariant`, the analytic
inverse; verified |g·g⁻¹ − I| < 2.3e-16 numerically):

- g^tt = −[(r²+a²)² − Δa²sin²θ] / (ΣΔ)
- g^tφ = −w·a / (ΣΔ)
- g^φφ = (Δ − a²sin²θ) / (ΣΔ sin²θ)
- g^rr = Δ/Σ,  g^θθ = 1/Σ

Horizons (`horizons`): r± = M ± √(M² − a² − Q²) (r_+ = 2M at
a = Q = 0).  Ergosurface (`ergosphere_radius`):
r_E(θ) = M + √(M² − Q² − a²cos²θ), where g_tt = 0.
ZAMO angular velocity (`omega_zamo`): ω = −g_tφ/g_φφ
(= a(2Mr−Q²)/[(r²+a²)² − Δa²sin²θ], using g_φφ = sin²θ·A/Σ with
A = (r²+a²)² − Δa²sin²θ).

Analytic derivatives ∂_r g^uv, ∂_θ g^uv
(`metric_contravariant_derivs`): forward-mode dual numbers
propagate (value, derivative) pairs through the exact rational
expressions above — exact analytic differentiation, cross-checked
against central finite differences in `tests/test_physics.py`
(max diff 6.7e-11 at the test point, consistent with FD truncation).

## 2. ISCO and spherical photon orbits

Equatorial circular geodesics go marginally stable where
(`isco_radius`, Bardeen marginal-stability condition)
  r² − 6Mr + 8a√(Mr) − 3a² = 0    (prograde; a → −a retrograde),
i.e. x⁴ − 6x² ± 8a*x − 3a*² = 0 for x = √(r/M), a* = a/M.  Solved
with `numpy.roots` plus a Newton polish in 60-digit `Decimal`
arithmetic: at extremality the prograde root x = 1 is a *double*
root and float64 evaluation of the polynomial suffers
cancellation ~ (x−1)², stalling float Newton at 3.6e-6 (measured);
Decimal polish restores machine accuracy (measured rel. err 0.0
against r = M and r = 9M at a* = ±1; 1.5e-16 at a* = 0 vs 6M;
literature values 4.2330025 / 7.5545847 at a* = 0.5 and
2.3208830 / 8.7173523 at a* = 0.9 reproduced).

Spherical photon orbits (`photon_orbit_params`): with E = 1,
Lz = ξ, Carter constant Q = η, the radial potential
(`radial_potential`) R(r) = [(r²+a²)E − aLz]² − Δ[(Lz−aE)² + Q]
satisfies R = R′ = 0 at the orbit radius r_c, giving (Teo 2003):
  ξ(r) = [r²(r−3M) + a²r + a²M] / [a(M−r)]
  η(r) = r³[4a²M − r(r−3M)²] / [a²(r−M)²]
Sign convention verified numerically: |R| < 6e-14 and |R′| < 6e-8
(FD noise) at sampled radii.  Equatorial photon orbits (η = 0,
`photon_sphere_radii`): 4a²M = r(r−3M)², i.e. the cubic
x³ − 3x ± 2a* = 0 in x = √(r/M) (a* = 0.9: prograde 1.5578546M,
retrograde 3.9102679M).  Schwarzschild limit: r_ph = 3M,
b_crit = √(ξ²+η) = 3√3 M ≈ 5.1961524227M
(`schwarzschild_bcrit`).

## 3. Hamiltonian geodesic integration

`geodesic_integrator.rhs`: for state (x^μ, p_μ) and Hamiltonian
H = ½g^μνp_μp_ν,
  dx^μ/dλ = g^μν p_ν,   dp_μ/dλ = −½(∂g^αβ/∂x^μ) p_α p_β,
with λ affine.  Only ∂_r, ∂_θ terms are nonzero, so p_t, p_φ are
exact constants of the ODE system: E = −p_t, Lz = p_φ drift only
by roundoff.  Null condition H = 0 and Carter's constant
(`carter_Q`, μ = 0): Q = p_θ² + cos²θ[−a²E² + Lz²/sin²θ] are the
certified invariants.

Integrator (`trace_geodesic`): adaptive Dormand–Prince RK45
(DP5(4) pair, FSAL reuse, scaled RMS error control;
default rtol = 1e-12, atol = 1e-14).  After each accepted step the
momenta are projected onto the null cone by adjusting p_r only
(closest root of g^rr p_r² + 2B p_r + C = 0 in `_project_null`) —
standard constraint projection; E, Lz, p_θ and hence the Q
evolution are untouched.  Disclosure (measured): without
projection the worst raw |ΔH| over 1,000 near-critical rays was
9.5e-6 and tightening rtol to 1e-13 made it *worse* (1.17e-5,
long-stiff-spiral accumulation); with projection the trajectory
satisfies |ΔH| ≤ 1.75e-10 while the raw pre-projection drift is
still tracked (`max_H_drift_raw`) as an honest error gauge.
Carter drift worst 1.4e-9 (unprojected quantity, no tuning).

Termination / recording: capture at r ≤ r_+ + 1e-4M; escape at
r ≥ r_escape (default 120M in `trace_geodesic`); equatorial
crossings θ = π/2 are detected by sign change, refined by
re-integrating the partial step, and recorded when
r_isco ≤ r ≤ r_disk_out — integration continues past crossings,
so secondary lensed images (multiple crossings) are captured.

Camera (`zamo_tetrad`, `camera_state`): the ZAMO tetrad is built
by Gram–Schmidt orthogonalization of the coordinate basis in the
metric inner product (e_0 ∝ ∂_t + ω∂_φ normalized g(e_0,e_0) = −1;
axes seeded from +r, +θ, +φ).  A pixel direction is
normalize(−e_r + s_x e_φ + s_y e_θ) in the orthonormal tetrad
(s_x, s_y tangent screen coordinates, angle atan√(s_x²+s_y²) from
inward radial), with ZAMO-frame photon energy 1; covariant
momenta follow from p_μ = g_μνp^ν.  Rays are integrated forward in
λ from the camera along this reversed direction — the same
geodesic curve as the physical photon path (backward ray tracing).

Measured shadow edge (`tests/test_physics.py` bisection):
b_crit,meas = 5.1961524197 vs 3√3 = 5.1961524227 (rel. 5.8e-10).

## 4. Novikov–Thorne disk and relativistic transfer

Prograde Keplerian disk (`accretion_disk.omega_k`):
Ω_K(r) = √M / (r^{3/2} + a√M).  Circular-geodesic constants
(`circular_E_L`, dimensionless r̂ = r/M, â = a/M):
  E(r̂) = (r̂^{3/2} − 2r̂^{1/2} + â) / [r̂^{3/4}(r̂^{3/2} − 3r̂^{1/2} + 2â)^{1/2}]
  Lz(r̂) = (r̂² − 2â r̂^{1/2} + â²) / [same denominator]   (×M for Lz)
Novikov–Thorne flux (`_nt_flux_profile`, Ṁ = 1 geometric):
  F(r) = −Ω′(r) / [4π (E − ΩLz)²] · ∫_{r_isco}^r (E − ΩLz) Lz′ dr′
evaluated by cumulative trapezoid on a log grid from r_isco
(zero-torque inner boundary ⇒ F(r_isco) = 0 exactly; measured
T peaks: 0.1090 at 11.36M for a = 0, 0.2364 at 3.07M for a = 0.9,
in (ṀF)^{1/4} geometric units).  `color_temperature_kelvin` maps
(F/F_max)^{1/4} linearly onto 1500–12000 K for display;
`blackbody_rgb` is the Tanner–Helland Planckian approximation.

Redshift (`redshift_g`): emitter u^μ = u^t(1,0,0,Ω_K) at the
crossing (`emitter_4velocity`), u^t = [−(g_tt + 2g_tφΩ + g_φφΩ²)]^{-1/2}
on the equator.  g ≡ ν_obs/ν_emit = (p_μu^μ_obs)/(p_μu^μ_emit)
with ZAMO observer (`zamo_tetrad` e_0 at the camera).  Observed
specific intensity I_obs = g⁴·I_emit and T_obs = g·T_emit
(`render_cli._shade_pixel`).  Measured asymmetry (a = 0.99,
θ₀ = 80°, r₀ = 30M, symmetric rays s_x = ±0.14): approaching
g = 1.382, receding g = 0.256, g⁴ ratio ≈ 850×.

## 5. Binary inspiral gravitational waves

`gravitational_waves.chirp_mass`: M_c = (m₁m₂)^{3/5}/(m₁+m₂)^{1/5}
(30+30 M☉ → 26.116 M☉).  Leading-order Peters evolution for the
GW frequency f (f = 2f_orb):
  df/dt = (96/5) π^{8/3} (GM_c/c³)^{5/3} f^{11/3},
  τ(f) ≡ t_c − t = (5/256)(GM_c/c³)^{−5/3}(πf)^{−8/3},
hence f ∝ τ^{−3/8}.  `inspiral_waveform` inverts τ(f) analytically
on a uniform time grid and integrates Φ = ∫2πf dt by cumulative
trapezoid; polarizations at distance D, inclination ι:
  A(t) = 4(GM_c/c³)^{5/3}(πf)^{2/3}(c/D),
  h_+ = A(1+cos²ι)/2 · cosΦ,   h_× = A·cosι · sinΦ.
Measured Peters slope (log–log fit): −0.3750000000000006 vs exact
−3/8.  `chirp_audio_samples` time-compresses the same phase/
amplitude shape (20→800 Hz over 6 s); `write_wav` emits 16-bit
PCM.  The web visualizer synthesizes the identical leading-order
chirp in JavaScript (`buildChirpSamples` in `web/index.html`).

## 6. WebGL2 shader equivalence (and disclosed approximations)

`web/index.html` integrates the same geodesic curves in GLSL via
the separated first-order system in Mino time (dλ = Σdγ), which is
algebraically equivalent to §3: with ray constants (E, Lz, Q) from
the analytic ZAMO tetrad (closed-form lapse/shift frame, the
shader analogue of the Gram–Schmidt tetrad),
  dr/dγ = ±√R(r),   dθ/dγ = ±√Θ(θ),
  dφ/dγ = Lz/sin²θ − aE + aP/Δ,   P = (r²+a²)E − aLz,
  R(r) = P² − Δ[(Lz−aE)²+Q],  Θ(θ) = Q − cos²θ[−a²E² + Lz²/sin²θ],
with sign flips at R/Θ turning points and RK4 steps scaled with
(pos.x).  E, Lz, Q are exact per-ray constants in both
implementations (the shader has no drift channel for them; the
Python integrator additionally satisfies H = 0 by projection).

Disclosed shader approximations vs the Python reference:
(i) the disk emissivity profile is the analytic fit
F ∝ (1−√(r_isco/r))·(r_isco/r)²·8 (normalized peak O(1)) instead
of the integrated Novikov–Thorne flux of §4; (ii) plasma
turbulence is 4-octave 3D value-noise fBm sheared by
φ − Ω_K(r)·t (the Python renderer uses sheared sinusoids);
(iii) fixed-step RK4 (240 steps Performance / 560 Ultra, DPR ≤ 2)
instead of adaptive RK45; (iv) Kerr only in the shader (Q = 0) —
the Python metric/integrator carry charge.  Everything else
(geodesic path, g⁴ beaming with g = 1/[u^t(E−ΩLz)], crossing
detection, ACES + thresholded bloom, RGBA16F with RGBA8 fallback
when `EXT_color_buffer_float` is absent) follows the same
equations.  Photon-ring anti-aliasing: per-frame temporal
sub-pixel tangent jitter (`uJitter`), strongest effect exactly at
the critical curve where trajectories diverge exponentially.

## 7. Verification summary (measured, this machine)

- Gate 1: §2 numbers (ISCO/horizon < 1e-10 rel. at the limits).
- Gate 2: 1,000 rays — worst |ΔH| 1.75e-10, worst |ΔQ| 1.4e-9,
  b_crit rel. err 5.8e-10 (see §3 disclosure on projection).
- Gate 3: pytest 18/18; Doppler g⁴ ratio ≈ 850× (a=0.99, 80°);
  Peters slope −0.3750000000000006.
- Final: sample render `assets/render.png` (160×90, spin 0.95,
  incl. 80°, 204 s on 12 processes — Python reference path);
  web smoke via JXA stub harness (init + 3 frames + controls +
  chirp toggle OK).  No browser/GPU was available in the build
  environment, so on-GPU shader compilation is *unverified* —
  open `web/index.html` in a WebGL2 browser to confirm; the page
  shows the compiler log in its error banner if anything fails.
  Timings: pytest ≈ 9 s; Gate-2 1000-ray run 262 s.
