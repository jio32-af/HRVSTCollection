"""HRVSTKerr physics verification suite.

Exact analytical benchmarks for Phases 1-3 (metric, geodesics,
disk/GW).  Run:  .venv/bin/python -m pytest tests/test_physics.py -q
"""

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import kerr_metric as km  # noqa: E402


# ---------------- Phase 1: metric & invariants ----------------

def test_horizon_schwarzschild():
    rp, rm = km.horizons(1.0, 0.0)
    assert rp == pytest.approx(2.0, rel=1e-14)
    assert rm == pytest.approx(0.0, abs=1e-14)


def test_isco_limits():
    assert km.isco_radius(1.0, 0.0) == pytest.approx(6.0, rel=1e-12)
    assert km.isco_radius(1.0, 0.0, prograde=False) == pytest.approx(6.0, rel=1e-12)
    assert km.isco_radius(1.0, 1.0) == pytest.approx(1.0, rel=1e-12)
    assert km.isco_radius(1.0, 1.0, prograde=False) == pytest.approx(9.0, rel=1e-12)


def test_isco_known_values():
    # Literature values (Bardeen et al.): a*=0.5 -> 4.2330 (prograde),
    # 7.5546 (retrograde); a*=0.9 -> 2.3209 / 8.7174.
    assert km.isco_radius(1.0, 0.5) == pytest.approx(4.2330025, rel=1e-6)
    assert km.isco_radius(1.0, 0.5, prograde=False) == pytest.approx(7.5545847, rel=1e-6)
    assert km.isco_radius(1.0, 0.9) == pytest.approx(2.3208830, rel=1e-6)
    assert km.isco_radius(1.0, 0.9, prograde=False) == pytest.approx(8.7173523, rel=1e-6)


def test_metric_inverse():
    for r, th, a in [(10.0, 1.0, 0.9), (3.0, 1.57, 0.5), (20.0, 0.3, 0.998)]:
        g = km.metric_covariant(r, th, 1.0, a)
        gi = km.metric_contravariant(r, th, 1.0, a)
        assert np.max(np.abs(g @ gi - np.eye(4))) < 1e-12


def test_metric_derivs_vs_finite_difference():
    r, th, a, M = 7.0, 1.1, 0.8, 1.0
    dr, dth = km.metric_contravariant_derivs(r, th, M, a)
    eps = 1e-6
    fd_r = (km.metric_contravariant(r + eps, th, M, a)
            - km.metric_contravariant(r - eps, th, M, a)) / (2 * eps)
    fd_t = (km.metric_contravariant(r, th + eps, M, a)
            - km.metric_contravariant(r, th - eps, M, a)) / (2 * eps)
    for k in dr:
        assert dr[k] == pytest.approx(fd_r[k], rel=1e-5, abs=1e-8)
        assert dth[k] == pytest.approx(fd_t[k], rel=1e-5, abs=1e-8)


def test_photon_orbit_params_satisfy_R_conditions():
    M = 1.0
    for r, a in [(2.0, 0.9), (3.0, 0.9), (4.0, 0.5), (1.5, 0.99)]:
        xi, eta = km.photon_orbit_params(r, M, a)
        R = km.radial_potential(r, 1.0, xi, eta, M, a)
        h = 1e-6
        Rp = (km.radial_potential(r + h, 1.0, xi, eta, M, a)
              - km.radial_potential(r - h, 1.0, xi, eta, M, a)) / (2 * h)
        scale = max(1.0, abs(xi) ** 2, abs(eta))
        assert abs(R) < 1e-8 * scale
        assert abs(Rp) < 1e-6 * scale


def test_photon_sphere_radii_equatorial():
    pro, retro = km.photon_sphere_radii(1.0, 0.9)
    assert pro == pytest.approx(1.5578546, rel=1e-6)
    assert retro == pytest.approx(3.9102679, rel=1e-6)
    for r in (pro, retro):
        assert km.photon_orbit_params(r, 1.0, 0.9)[1] == pytest.approx(0.0, abs=1e-8)
    assert km.photon_sphere_radii(1.0, 0.0) == (3.0, 3.0)


def test_schwarzschild_bcrit_value():
    assert km.schwarzschild_bcrit(1.0) == pytest.approx(5.196152422706632, rel=1e-14)
    assert km.schwarzschild_bcrit(2.5) == pytest.approx(2.5 * 3 * math.sqrt(3), rel=1e-14)
