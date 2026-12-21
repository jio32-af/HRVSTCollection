"""HRVSTKerr.accretion_disk -- Novikov-Thorne thin disk transfer.

Equatorial prograde Keplerian disk: angular velocity
    Omega_K(r) = sqrt(M) / (r^{3/2} + a sqrt(M))
circular-geodesic specific energy E(r) and angular momentum Lz(r)
(Bardeen), Novikov-Thorne radiative flux
    F(r) = -(Mdot / 4pi) * Omega'(r) / (E - Omega Lz)^2
           * integral_{r_isco}^r (E - Omega Lz) (dLz/dr') dr'
with effective temperature T(r) = (F / sigma_SB)^{1/4} (geometric
profile; see novikov_thorne_T for units), gravitational/Doppler
redshift factor
    g = nu_obs / nu_emit = (p_mu u^mu_obs) / (p_mu u^mu_emit)
for Keplerian emitter u^mu = u^t (1, 0, 0, Omega_K) and ZAMO
observer, specific-intensity beaming I_obs = g^4 I_emit, and
blackbody-to-RGB mapping.
"""

from __future__ import annotations

import math

import numpy as np

import geodesic_integrator as gi
import kerr_metric as km


def omega_k(r: float, M: float, a: float) -> float:
    """Prograde Keplerian angular frequency sqrt(M)/(r^3/2 + a sqrt(M))."""
    return math.sqrt(M) / (r ** 1.5 + a * math.sqrt(M))


def _EL_dimensionless(rhat: float, astar: float):
    """(E, Lz/M) for circular equatorial geodesics, dimensionless rhat=r/M."""
    sq = math.sqrt(rhat)
    denom = rhat ** 0.75 * math.sqrt(max(rhat ** 1.5 - 3.0 * sq + 2.0 * astar * sq, 1e-300))
    E = (rhat ** 1.5 - 2.0 * sq + astar) / denom
    Lz = (rhat * rhat - 2.0 * astar * sq + astar * astar) / denom
    return E, Lz


def circular_E_L(r: float, M: float, a: float):
    """Specific energy E(r) and axial angular momentum Lz(r) (per unit mass)."""
    E, Lz_hat = _EL_dimensionless(r / M, a / M)
    return E, Lz_hat * M


def _nt_flux_profile(M: float, a: float, n: int = 4000):
    """Novikov-Thorne flux shape on a grid from ISCO outward.

    Returns (r_grid, F_grid) with F normalized so Mdot = 1 in
    geometrized units: F has dimensions 1/length^2 in G=c=1 units
    (with M factored in via rhat scaling).  F(r_isco) = 0 exactly
    (zero-torque inner boundary condition).
    """
    r_isco = km.isco_radius(M, a, prograde=True)
    r_max = 60.0 * M
    # Log-spaced grid concentrates resolution near the ISCO.
    r_grid = np.exp(np.linspace(math.log(r_isco), math.log(r_max), n))
    astar = a / M
    E = np.empty(n)
    Lz = np.empty(n)
    Om = np.empty(n)
    for i, r in enumerate(r_grid):
        E[i], Lz[i] = circular_E_L(float(r), M, a)
        Om[i] = omega_k(float(r), M, a)
    W = E - Om * Lz                       # E - Omega Lz
    dLz = np.gradient(Lz, r_grid)
    integrand = W * dLz
    integral = np.zeros(n)
    integral[1:] = np.cumsum(0.5 * (integrand[1:] + integrand[:-1])
                             * np.diff(r_grid))
    dOm = np.gradient(Om, r_grid)
    F = -(dOm) * integral / (W * W) / (4.0 * math.pi)
    F = np.maximum(F, 0.0)
    F[0] = 0.0
    return r_grid, F


def novikov_thorne_T(r: float, M: float, a: float, mdot: float = 1.0,
                     _profile=None):
    """Effective temperature T(r) = (mdot * F(r))^{1/4} (geometric units).

    With mdot = 1 the profile peaks at a dimensionless value of
    order 0.01-0.1 / sqrt(M)... T here has units M^{-1/4} in
    geometrized scaling; renderer code maps T/T_max onto a
    1500-12000 K blackbody range (color_temperature_kelvin).
    """
    r_grid, F = _profile if _profile is not None else _nt_flux_profile(M, a)
    Fr = float(np.interp(r, r_grid, F, left=0.0, right=0.0))
    return (max(mdot, 0.0) * Fr) ** 0.25 if Fr > 0 else 0.0


def disk_Tmax(M: float, a: float):
    r_grid, F = _nt_flux_profile(M, a)
    i = int(np.argmax(F))
    return float(r_grid[i]), float(F[i] ** 0.25)


def color_temperature_kelvin(r: float, M: float, a: float,
                             _profile=None) -> float:
    """Map radius to a blackbody color temperature (1500-12000 K).

    Uses the Novikov-Thorne T(r) profile normalized by its maximum.
    """
    r_grid, F = _profile if _profile is not None else _nt_flux_profile(M, a)
    Fr = float(np.interp(r, r_grid, F, left=0.0, right=0.0))
    if Fr <= 0:
        return 0.0
    frac = (Fr / float(F.max())) ** 0.25
    return 1500.0 + frac * (12000.0 - 1500.0)


def blackbody_rgb(T: float):
    """Approximate blackbody color (Tanner Helland), T in kelvin.

    Returns (r, g, b) each in [0, 1].  T <= 0 returns black.
    """
    if T <= 0:
        return (0.0, 0.0, 0.0)
    t = min(max(T, 1000.0), 40000.0) / 100.0

    def clamp(x):
        return min(max(x, 0.0), 1.0)

    if t <= 66:
        r = 255.0
        g = 99.4708025861 * math.log(t) - 161.1195681661
        b = 0.0 if t <= 19 else 138.5177312231 * math.log(t - 10) - 305.0447927307
    else:
        r = 329.698727446 * (t - 60) ** (-0.1332047592)
        g = 288.1221695283 * (t - 60) ** (-0.0755148492)
        b = 255.0
    return (clamp(r / 255.0), clamp(g / 255.0), clamp(b / 255.0))


def emitter_4velocity(r: float, M: float, a: float, Q: float = 0.0):
    """Keplerian emitter u^mu = u^t (1, 0, 0, Omega_K) at (r, pi/2)."""
    th = math.pi / 2
    g = km.metric_covariant(r, th, M, a, Q)
    Om = omega_k(r, M, a)
    norm2 = g[0, 0] + 2.0 * g[0, 3] * Om + g[3, 3] * Om * Om
    ut = 1.0 / math.sqrt(-norm2)
    return np.array([ut, 0.0, 0.0, ut * Om])


def redshift_g(state, r_emit: float, M: float, a: float,
               observer: str = "zamo", cam=None) -> float:
    """g = (p . u_obs) / (p . u_emit) at a disk crossing state.

    state: full BL state at emission (crossing state from the
    integrator); p_mu its covariant momenta.  cam: optional
    (r0, theta0, phi0) for the ZAMO observer location; defaults
    to the initial camera position stored in state-independent
    form -- pass cam explicitly for camera-linked evaluations.
    """
    p = np.array([state[4], state[5], state[6], state[7]], dtype=float)
    u_emit = emitter_4velocity(r_emit, M, a)
    denom = float(p @ u_emit)
    if observer == "zamo":
        if cam is None:
            raise ValueError("redshift_g observer='zamo' needs cam=(r0, th0, ph0)")
        e0, _er, _eth, _eph = gi.zamo_tetrad(cam[0], cam[1], M, a)
        u_obs = e0
    else:
        raise ValueError(f"unknown observer {observer!r}")
    numer = float(p @ u_obs)
    return numer / denom
