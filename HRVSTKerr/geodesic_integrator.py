"""HRVSTKerr.geodesic_integrator -- Hamiltonian null geodesics in Kerr.

Backward ray tracing from a ZAMO camera into Boyer-Lindquist
canonical momenta (p_t, p_r, p_theta, p_phi), integrated with the
Hamiltonian
    H(x, p) = (1/2) g^{uv}(x) p_u p_v = 0        (null geodesics)
    dx^u/dlam   = dH/dp_u = g^{uv} p_v
    dp_u/dlam   = -dH/dx^u = -(1/2)(dg^{ab}/dx^u) p_a p_b
in the affine parameter lam.  The metric derivatives are the exact
analytic dual-number derivatives from kerr_metric.  p_t and p_phi
are exactly conserved by these equations (stationarity /
axisymmetry), so E = -p_t and Lz = p_phi drift only through
roundoff; H = 0 and Carter's Q are monitored explicitly.

Integration uses adaptive Dormand-Prince RK45 (DP5(4) pair) with
per-component scaled error control.  Rays terminate on horizon
capture (r <= r_+ + eps), escape (r >= r_escape), or record
equatorial disk-plane crossings (theta = pi/2, r_isco <= r <=
r_out); integration continues past crossings so secondary lensed
images (multiple crossings) are captured.

The ZAMO tetrad is built numerically from the metric by
Gram-Schmidt orthogonalization of the coordinate basis (no
memorized tetrad formulas): e_0 is the ZAMO 4-velocity
(u^t, 0, 0, u^phi) with u^phi/u^t = omega_zamo, spacelike axes are
(+r, +theta, +phi) orthonormalized against it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

import kerr_metric as km


# ----------------------------------------------------------------------
# Conserved quantities / invariants
# ----------------------------------------------------------------------

def hamiltonian(state, M: float, a: float, Q: float = 0.0) -> float:
    """H = (1/2) g^uv p_u p_v  (0 for null geodesics)."""
    _t, r, th, _ph, pt, pr, pth, pph = state
    gi = km.metric_contravariant(r, th, M, a, Q)
    p = np.array([pt, pr, pth, pph])
    return 0.5 * float(p @ gi @ p)


def carter_Q(state, M: float, a: float) -> float:
    """Carter's Q (null, mu = 0): p_theta^2 + cos^2(theta) *
    [ -a^2 E^2 + Lz^2 / sin^2(theta) ],  E = -p_t, Lz = p_phi."""
    _t, _r, th, _ph, pt, _pr, pth, pph = state
    E = -pt
    L_defined = pph
    s2 = math.sin(th) ** 2
    lid = L_defined / math.sin(th) if s2 > 0 else 0.0
    return pth * pth + math.cos(th) ** 2 * (-a * a * E * E + lid * lid)


def constants(state, M: float, a: float):
    """(E, Lz, Qcarter, H) for a state vector."""
    return (-state[4], state[7], carter_Q(state, M, a),
            hamiltonian(state, M, a))


# ----------------------------------------------------------------------
# RHS of Hamilton's equations
# ----------------------------------------------------------------------

def rhs(state, M: float, a: float, Q: float = 0.0):
    """d(state)/dlam for state = [t, r, theta, phi, p_t, p_r, p_th, p_ph]."""
    _t, r, th, _ph, pt, pr, pth, pph = state
    # Clamp off the polar coordinate singularity for g^phiphi.
    th_c = min(max(th, 1e-9), math.pi - 1e-9)
    gi = km.metric_contravariant(r, th_c, M, a, Q)
    p = np.array([pt, pr, pth, pph])
    dx = gi @ p
    dr_deriv, dth_deriv = km.metric_contravariant_derivs(r, th_c, M, a, Q)
    dp_r = 0.0
    dp_th = 0.0
    for (u, v), dval in dr_deriv.items():
        dp_r -= 0.5 * dval * p[u] * p[v]
    for (u, v), dval in dth_deriv.items():
        dp_th -= 0.5 * dval * p[u] * p[v]
    return np.array([dx[0], dx[1], dx[2], dx[3],
                     0.0, dp_r, dp_th, 0.0])


# ----------------------------------------------------------------------
# Adaptive Dormand-Prince RK45
# ----------------------------------------------------------------------

_DP_C = [0.0, 1 / 5, 3 / 40, 44 / 45, 19372 / 6561, 9017 / 3168, 35 / 384]
_DP_A = [
    [],
    [1 / 5],
    [3 / 40, 9 / 40],
    [44 / 45, -56 / 15, 32 / 9],
    [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729],
    [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656],
    [35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84],
]
_DP_B = np.array([35 / 384, 0.0, 500 / 1113, 125 / 192,
                  -2187 / 6784, 11 / 84, 0.0])
_DP_BHAT = np.array([5179 / 57600, 0.0, 7571 / 16695, 393 / 640,
                     -92097 / 339200, 187 / 2100, 1 / 40])
_DP_E = _DP_B - _DP_BHAT


def _rk45_step(fun, y, h, f0=None):
    """One DP5(4) step; returns (y5, y4, f_new_at_y5)."""
    ks = [f0 if f0 is not None else fun(y)]
    for i in range(1, 7):
        yi = y.copy()
        for j, aij in enumerate(_DP_A[i]):
            yi = yi + h * aij * ks[j]
        ks.append(fun(yi))
    y5 = y + h * sum(float(b) * k for b, k in zip(_DP_B, ks))
    y4 = y + h * sum(float(b) * k for b, k in zip(_DP_BHAT, ks))
    return y5, y4, ks[6]


@dataclass
class TraceResult:
    status: str                      # captured | escaped | unfinished
    crossings: list = field(default_factory=list)  # disk crossing states
    steps: int = 0
    final_state: object = None
    max_H_drift: float = 0.0        # after null-cone projection (actual trajectory)
    max_H_drift_raw: float = 0.0    # before projection (integrator error gauge)
    max_Q_drift: float = 0.0


def _project_null(y, M: float, a: float, Q: float = 0.0):
    """Project covariant momenta onto the null cone H = 0 by
    adjusting p_r only (closest root of the quadratic
    g^rr p_r^2 + 2B p_r + C = 0).  Standard constraint projection
    for geodesic integrators: E, Lz (p_t, p_phi) and p_theta are
    untouched, so Carter-Q evolution is unaffected except through
    the tiny p_r correction.  Returns y unchanged when the
    quadratic degenerates (near-horizon g^rr ~ 0) or has no root.
    """
    _t, r, th, _ph, pt, pr, pth, pph = y
    th_c = min(max(th, 1e-9), math.pi - 1e-9)
    g = km.metric_contravariant(r, th_c, M, a, Q)
    p = np.array([pt, pr, pth, pph])
    A = float(g[1, 1])
    B = float(g[1] @ p) - A * pr
    C = float(p @ g @ p) - 2.0 * pr * B - A * pr * pr
    disc = B * B - A * C
    if A == 0.0 or disc < 0.0:
        return y
    sq = math.sqrt(disc)
    r1 = (-B + sq) / A
    r2 = (-B - sq) / A
    out = np.array(y, dtype=float)
    out[5] = r1 if abs(r1 - pr) < abs(r2 - pr) else r2
    return out


def trace_geodesic(state0, M: float, a: float, Q: float = 0.0, *,
                   r_escape: float = 120.0, r_disk_out: float = 20.0,
                   h0: float = 0.05, rtol: float = 1e-12,
                   atol: float = 1e-14, max_steps: int = 200000,
                   lam_max: float = 4000.0,
                   record_crossings: bool = True):
    """Integrate one ray from state0 until capture/escape/lam_max.

    Equatorial crossings (theta through pi/2) with
    r_isco <= r <= r_disk_out are recorded in result.crossings as
    full state vectors (for redshift/emissivity evaluation);
    integration continues past them (secondary images).
    """
    rp, _rm = km.horizons(M, a, Q)
    r_isco = km.isco_radius(M, a, prograde=True)
    y = np.array(state0, dtype=float)
    lam = 0.0
    h = float(h0)
    f = rhs(y, M, a, Q)
    H0 = hamiltonian(y, M, a, Q)
    _E0, _L0, Q0, _H0c = constants(y, M, a)
    res = TraceResult(status="unfinished")
    scale_H = max(1.0, abs(H0))
    for _step in range(max_steps):
        res.steps += 1
        if lam > lam_max:
            break
        # Step-size attempts (accept/reject on DP error estimate).
        accepted = False
        for _try in range(60):
            y5, y4, f5 = _rk45_step(lambda s: rhs(s, M, a, Q), y, h, f)
            err = y5 - y4
            sc = atol + rtol * np.maximum(np.abs(y), np.abs(y5))
            enorm = float(np.sqrt(np.mean((err / sc) ** 2)))
            if enorm <= 1.0 or h <= 1e-13:
                accepted = True
                break
            h *= max(0.1, 0.9 * enorm ** (-0.2))
        if not accepted:
            break
        y_new = y5
        lam_new = lam + h
        # Disk-plane crossing?  Refine inside this step.
        if record_crossings:
            g0 = y[2] - math.pi / 2
            g1 = y_new[2] - math.pi / 2
            if g0 == 0.0 or g0 * g1 < 0.0:
                frac = g0 / (g0 - g1) if g0 != g1 else 0.0
                yc = y + frac * (y_new - y)
                if r_isco <= yc[1] <= r_disk_out:
                    # Re-integrate the partial step for accuracy.
                    yh, _y4h, _fh = _rk45_step(
                        lambda s: rhs(s, M, a, Q), y, h * frac,
                        rhs(y, M, a, Q))
                    yh[2] = math.pi / 2
                    res.crossings.append(yh.copy())
        y = y_new
        lam = lam_new
        # Constraint projection onto H = 0 (raw drift tracked first).
        res.max_H_drift_raw = max(
            res.max_H_drift_raw,
            abs(hamiltonian(y, M, a, Q) - H0) / scale_H)
        y = _project_null(y, M, a, Q)
        f = rhs(y, M, a, Q)
        r_now = float(y[1])
        if r_now <= rp + 1e-4 * M:
            res.status = "captured"
            break
        if r_now >= r_escape:
            res.status = "escaped"
            break
        # Invariant monitoring (cheap, per accepted step).
        Hc = hamiltonian(y, M, a, Q)
        res.max_H_drift = max(res.max_H_drift, abs(Hc - H0) / scale_H)
        Qc = carter_Q(y, M, a)
        res.max_Q_drift = max(res.max_Q_drift, abs(Qc - Q0))
        # Grow step (DP5 controller, exponent 1/5).
        if enorm <= 1.0:
            h = min(h * 3.0, 1.0)
    res.final_state = y
    return res


# ----------------------------------------------------------------------
# ZAMO tetrad camera (Gram-Schmidt from the metric)
# ----------------------------------------------------------------------

def zamo_tetrad(r: float, theta: float, M: float, a: float,
                Q: float = 0.0):
    """Orthonormal tetrad (e_0, e_r, e_th, e_ph) at (r, theta).

    e_0 is the ZAMO 4-velocity: u ~ (1, 0, 0, omega_zamo),
    normalized g(u, u) = -1.  Spatial axes start from coordinate
    directions (+r, +theta, +phi) and are Gram-Schmidt
    orthogonalized against e_0 and each other (metric inner
    product), then normalized to +1.
    """
    g = km.metric_covariant(r, theta, M, a, Q)
    om = km.omega_zamo(r, theta, M, a, Q)
    u = np.array([1.0, 0.0, 0.0, om])
    norm = math.sqrt(-float(u @ g @ u))
    e0 = u / norm

    def inner(x, y):
        return float(x @ g @ y)

    axes = []
    for idx in (1, 2, 3):
        v = np.zeros(4)
        v[idx] = 1.0
        v = v - inner(v, e0) * e0
        for e in axes:
            v = v - inner(v, e) * e
        n = math.sqrt(inner(v, v))
        axes.append(v / n)
    return e0, axes[0], axes[1], axes[2]


def camera_state(r0: float, theta0: float, phi0: float,
                 screen_x: float, screen_y: float,
                 M: float, a: float, Q: float = 0.0):
    """Initial BL state [t, r, th, ph, p_t, p_r, p_th, p_ph] for a
    ray leaving the ZAMO camera at (r0, theta0, phi0).

    screen_x/screen_y are tangent screen coordinates: the photon
    direction in the tetrad is
        normalize(-e_r + sx * e_ph + sy * e_th),
    i.e. angle rho = atan(sqrt(sx^2 + sy^2)) from the inward radial
    axis.  Photon energy in the ZAMO frame is normalized to 1
    (tetrad components (1, direction), direction unit in the
    orthonormal tetrad, so the norm is sqrt(1 + sx^2 + sy^2)).
    """
    e0, er, eth, eph = zamo_tetrad(r0, theta0, M, a, Q)
    direction = (-er + screen_x * eph + screen_y * eth) / math.sqrt(
        1.0 + screen_x ** 2 + screen_y ** 2)
    # BL contravariant photon 4-momentum (E_local = 1):
    p_up = e0 + direction
    g = km.metric_covariant(r0, theta0, M, a, Q)
    p_low = g @ p_up
    return np.array([0.0, r0, theta0, phi0,
                     p_low[0], p_low[1], p_low[2], p_low[3]])
