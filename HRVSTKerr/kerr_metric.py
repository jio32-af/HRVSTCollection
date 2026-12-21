"""HRVSTKerr.kerr_metric -- Kerr-Newman geometry in Boyer-Lindquist.

Signature (-+++), geometrized units G = c = 1.  Coordinates
(t, r, theta, phi); spin parameter a (angular momentum per unit
mass, |a| <= M), charge Q (default 0 = Kerr).

    Sigma(r, theta) = r^2 + a^2 cos^2(theta)
    Delta(r)        = r^2 - 2 M r + a^2 + Q^2

Covariant metric (Boyer-Lindquist):
    g_tt    = -(1 - (2Mr - Q^2)/Sigma)
    g_tphi  = -a sin^2(theta) (2Mr - Q^2)/Sigma
    g_phiphi= sin^2(theta) (r^2 + a^2 + a^2 sin^2(theta)(2Mr-Q^2)/Sigma)
    g_rr    = Sigma/Delta,   g_thetatheta = Sigma

Contravariant metric (analytic inverse, verified against
numpy.linalg.inv in tests):
    g^tt    = -[(r^2+a^2)^2 - Delta a^2 sin^2(theta)] / (Sigma Delta)
    g^tphi  = -(2Mr - Q^2) a / (Sigma Delta)
    g^phiphi= (Delta - a^2 sin^2(theta)) / (Sigma Delta sin^2(theta))
    g^rr    = Delta/Sigma,   g^thetatheta = 1/Sigma

Analytic derivatives d_r g^uv and d_theta g^uv are computed exactly
with forward-mode dual numbers (exact analytic differentiation of
the rational expressions above, not finite differences); tests
cross-check them against central finite differences.
"""

from __future__ import annotations

import math

import numpy as np


# ----------------------------------------------------------------------
# Basic scalars
# ----------------------------------------------------------------------

def sigma(r: float, theta: float, a: float) -> float:
    """Sigma = r^2 + a^2 cos^2(theta)."""
    c = math.cos(theta)
    return r * r + a * a * c * c


def delta(r: float, M: float, a: float, Q: float = 0.0) -> float:
    """Delta = r^2 - 2Mr + a^2 + Q^2 (Kerr-Newman)."""
    return r * r - 2.0 * M * r + a * a + Q * Q


def horizons(M: float, a: float, Q: float = 0.0) -> tuple[float, float]:
    """Outer/inner horizon radii r_pm = M +/- sqrt(M^2 - a^2 - Q^2)."""
    disc = M * M - a * a - Q * Q
    if disc < -1e-12 * max(M * M, 1.0):
        raise ValueError("super-extremal: M^2 - a^2 - Q^2 < 0")
    root = math.sqrt(max(disc, 0.0))
    return M + root, M - root


def ergosphere_radius(theta: float, M: float, a: float,
                      Q: float = 0.0) -> float:
    """Ergosurface r_E(theta) = M + sqrt(M^2 - Q^2 - a^2 cos^2(theta))."""
    inside = M * M - Q * Q - a * a * math.cos(theta) ** 2
    return M + math.sqrt(max(inside, 0.0))


def omega_zamo(r: float, theta: float, M: float, a: float,
               Q: float = 0.0) -> float:
    """ZAMO (locally non-rotating) angular velocity -g_tphi/g_phiphi."""
    g = metric_covariant(r, theta, M, a, Q)
    return -g[0, 3] / g[3, 3]


# ----------------------------------------------------------------------
# Metric tensors (order t, r, theta, phi)
# ----------------------------------------------------------------------

def metric_covariant(r: float, theta: float, M: float, a: float,
                     Q: float = 0.0) -> np.ndarray:
    """Boyer-Lindquist covariant metric g_uv as a 4x4 array."""
    s2 = math.sin(theta) ** 2
    sig = sigma(r, theta, a)
    dl = delta(r, M, a, Q)
    w = 2.0 * M * r - Q * Q
    g = np.zeros((4, 4))
    g[0, 0] = -(1.0 - w / sig)
    g[0, 3] = g[3, 0] = -a * s2 * w / sig
    g[3, 3] = s2 * (r * r + a * a + a * a * s2 * w / sig)
    g[1, 1] = sig / dl
    g[2, 2] = sig
    return g


def _ginv_components(r, theta, M, a, Q):
    """Contravariant components; works for floats or dual numbers."""
    s2 = _sin(theta) ** 2 if _is_dual(theta) else math.sin(theta) ** 2
    if _is_dual(r) or _is_dual(theta):
        sig = _dual_sigma(r, theta, a)
        dl = _dual_delta(r, M, a, Q)
        w = 2.0 * M * r - Q * Q
        s2v = _sin(theta) * _sin(theta)
        gtt = -(((r * r + a * a) ** 2 - dl * a * a * s2v) / (sig * dl))
        gtp = -(w * a) / (sig * dl)
        gpp = (dl - a * a * s2v) / (sig * dl * s2v)
        grr = dl / sig
        gth = 1.0 / sig
        return gtt, gtp, gpp, grr, gth
    sig = sigma(float(r), float(theta), a)
    dl = delta(float(r), M, a, Q)
    w = 2.0 * M * float(r) - Q * Q
    gtt = -(((float(r) ** 2 + a * a) ** 2 - dl * a * a * s2) / (sig * dl))
    gtp = -(w * a) / (sig * dl)
    gpp = (dl - a * a * s2) / (sig * dl * s2)
    grr = dl / sig
    gth = 1.0 / sig
    return gtt, gtp, gpp, grr, gth


def metric_contravariant(r: float, theta: float, M: float, a: float,
                         Q: float = 0.0) -> np.ndarray:
    """Boyer-Lindquist contravariant metric g^uv as a 4x4 array."""
    gtt, gtp, gpp, grr, gth = _ginv_components(r, theta, M, a, Q)
    g = np.zeros((4, 4))
    g[0, 0] = float(gtt)
    g[0, 3] = g[3, 0] = float(gtp)
    g[3, 3] = float(gpp)
    g[1, 1] = float(grr)
    g[2, 2] = float(gth)
    return g


# ----------------------------------------------------------------------
# Dual numbers for exact analytic derivatives
# ----------------------------------------------------------------------

class _Dual:
    __slots__ = ("v", "d")

    def __init__(self, v: float, d: float = 0.0):
        self.v = float(v)
        self.d = float(d)

    def _coerce(self, other):
        return other if isinstance(other, _Dual) else _Dual(other)

    def __add__(self, other):
        o = self._coerce(other)
        return _Dual(self.v + o.v, self.d + o.d)

    __radd__ = __add__

    def __sub__(self, other):
        o = self._coerce(other)
        return _Dual(self.v - o.v, self.d - o.d)

    def __rsub__(self, other):
        return self._coerce(other) - self

    def __mul__(self, other):
        o = self._coerce(other)
        return _Dual(self.v * o.v, self.d * o.v + self.v * o.d)

    __rmul__ = __mul__

    def __truediv__(self, other):
        o = self._coerce(other)
        return _Dual(self.v / o.v,
                     (self.d * o.v - self.v * o.d) / (o.v * o.v))

    def __rtruediv__(self, other):
        return self._coerce(other) / self

    def __pow__(self, n):
        if n == 2:
            return _Dual(self.v * self.v, 2.0 * self.v * self.d)
        return _Dual(self.v ** n, n * (self.v ** (n - 1)) * self.d)

    def __neg__(self):
        return _Dual(-self.v, -self.d)


def _is_dual(x) -> bool:
    return isinstance(x, _Dual)


def _sin(x):
    if _is_dual(x):
        return _Dual(math.sin(x.v), math.cos(x.v) * x.d)
    return math.sin(x)


def _cos(x):
    if _is_dual(x):
        return _Dual(math.cos(x.v), -math.sin(x.v) * x.d)
    return math.cos(x)


def _dual_sigma(r, theta, a):
    c = _cos(theta)
    return r * r + a * a * c * c


def _dual_delta(r, M, a, Q):
    return r * r - 2.0 * M * r + a * a + Q * Q


def metric_contravariant_derivs(r: float, theta: float, M: float,
                                a: float, Q: float = 0.0):
    """Exact analytic (d_r g^uv, d_theta g^uv) via dual numbers.

    Returns dicts mapping (u, v) -> derivative for the nonzero
    contravariant components, including symmetric (v, u) entries.
    """
    out = []
    for var in (0, 1):  # 0 = d/dr, 1 = d/dtheta
        rr = _Dual(r, 1.0 if var == 0 else 0.0)
        tt = _Dual(theta, 1.0 if var == 1 else 0.0)
        gtt, gtp, gpp, grr, gth = _ginv_components(rr, tt, M, a, Q)
        d = {(0, 0): gtt.d, (0, 3): gtp.d, (3, 0): gtp.d,
             (3, 3): gpp.d, (1, 1): grr.d, (2, 2): gth.d}
        out.append(d)
    return out[0], out[1]


# ----------------------------------------------------------------------
# ISCO (Bardeen marginal-stability condition) and photon orbits
# ----------------------------------------------------------------------

def isco_radius(M: float, a: float, prograde: bool = True) -> float:
    """Innermost stable circular orbit radius (equatorial, Kerr).

    Bardeen marginal-stability condition for equatorial circular
    geodesics, in x = sqrt(r/M) and signed spin a* = a/M:
        x^4 - 6 x^2 + 8 a* x - 3 a*^2 = 0
    (equivalently r^2 - 6Mr + 8a sqrt(Mr) - 3a^2 = 0 for prograde
    with a > 0; retrograde flips the sign of a).  The ISCO is the
    positive root adjacent to the horizon: smallest positive root
    for prograde, largest positive root for retrograde.  Limits:
    a = 0 -> 6M (Schwarzschild), a -> M prograde -> M, retrograde
    extremal -> 9M.
    """
    if M <= 0:
        raise ValueError("M must be positive")
    astar = abs(a) / M
    if astar > 1.0:
        raise ValueError("Kerr ISCO requires |a| <= M")
    s = 1.0 if prograde else -1.0
    coef = [1.0, 0.0, -6.0, 8.0 * s * astar, -3.0 * astar * astar]
    roots = np.roots(coef)
    cand = []
    for rt in roots:
        if abs(rt.imag) < 1e-8 and rt.real > 0:
            cand.append(float(rt.real))
    if not cand:
        raise ArithmeticError("no positive ISCO root found")
    x = min(cand) if prograde else max(cand)
    # Newton polish on P(x) = x^4 - 6x^2 + 8 s a* x - 3 a*^2 in
    # 60-digit Decimal arithmetic.  np.roots (and float Newton)
    # lose accuracy at the extremal double root (a* = 1, x = 1)
    # through catastrophic cancellation in P(x) ~ (x-1)^2; Decimal
    # resolves it to machine-level float accuracy.
    from decimal import Decimal, localcontext

    with localcontext() as ctx:
        ctx.prec = 60
        sa = Decimal(8 * s) * Decimal(str(astar))
        aa = Decimal(str(astar))
        xd = Decimal(str(x))
        for _ in range(100):
            p = xd ** 4 - 6 * xd * xd + sa * xd - 3 * aa * aa
            dp = 4 * xd ** 3 - 12 * xd + sa
            if dp == 0:
                break
            step = p / dp
            xd -= step
            if abs(step) < Decimal("1e-50"):
                break
        x = float(xd)
    return M * x * x


def photon_orbit_params(r: float, M: float, a: float):
    """Critical impact parameters (xi, eta) for a spherical photon
    orbit at Boyer-Lindquist radius r (Bardeen/Teo).

    With E = 1, Lz = xi, Q = eta, the radial potential
        R(r) = [(r^2+a^2)E - a Lz]^2 - Delta[(Lz - aE)^2 + Q]
    satisfies R(r) = R'(r) = 0 at the orbit radius.  Formulas:
        xi(r)  = [r^2 (r - 3M) + a^2 r + a^2 M] / [a (M - r)]  (sign
                 convention verified numerically against R = R' = 0
                 in tests; overall sign flips with a -> -a)
        eta(r) = r^3 [4 a^2 M - r (r - 3M)^2] / [a^2 (r - M)^2]
    Valid for a != 0.  xi = Lz/E (axial impact parameter),
    eta = Q/E^2 (Carter impact parameter).
    """
    if a == 0.0:
        raise ValueError("photon_orbit_params requires a != 0; "
                         "use schwarzschild_bcrit for a = 0")
    xi = (r * r * (r - 3.0 * M) + a * a * r + a * a * M) / (a * (M - r))
    eta = (r ** 3 * (4.0 * a * a * M - r * (r - 3.0 * M) ** 2)
           / (a * a * (r - M) ** 2))
    return xi, eta


def radial_potential(r: float, E: float, Lz: float, Qcarter: float,
                     M: float, a: float, Qcharge: float = 0.0) -> float:
    """R(r) = [(r^2+a^2)E - aLz]^2 - Delta[(Lz-aE)^2 + Qcarter]."""
    dl = delta(r, M, a, Qcharge)
    return ((r * r + a * a) * E - a * Lz) ** 2 - dl * (
        (Lz - a * E) ** 2 + Qcarter)


def schwarzschild_bcrit(M: float) -> float:
    """Critical impact parameter for Schwarzschild photon sphere.

    Unstable circular photon orbit at r = 3M with b_crit = 3*sqrt(3)*M.
    """
    return 3.0 * math.sqrt(3.0) * M


def photon_sphere_radii(M: float, a: float):
    """Prograde/retrograde equatorial photon-orbit radii.

    Equatorial spherical photon orbits have eta = 0, i.e.
    4a^2 M - r(r - 3M)^2 = 0.  With x = sqrt(r/M) and a* = |a|/M
    this is the cubic  x^3 - 3x + 2 s a* = 0  (s = +1 prograde,
    -1 retrograde); the physical root lies outside the horizon.
    For a = 0 both radii are 3M.  Verified in tests: eta(r_ph) = 0
    and R(r_ph) = R'(r_ph) = 0 at the returned radii.
    """
    if a == 0.0:
        return 3.0 * M, 3.0 * M
    astar = abs(a) / M
    rp, _ = horizons(M, a)
    out = []
    for s in (1.0, -1.0):  # prograde, retrograde
        roots = np.roots([1.0, 0.0, -3.0, 2.0 * s * astar])
        cand = [float(rt.real) for rt in roots
                if abs(rt.imag) < 1e-8 and rt.real > 0
                and M * rt.real ** 2 > rp]
        if not cand:
            raise ArithmeticError("no photon radius root")
        x = min(cand) if s > 0 else max(cand)
        out.append(M * x * x)
    return out[0], out[1]
