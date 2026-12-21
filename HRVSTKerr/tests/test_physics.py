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


# ---------------- Phase 2: geodesic integrator ----------------

import geodesic_integrator as gi  # noqa: E402


def test_camera_ray_is_null():
    st = gi.camera_state(30.0, 1.1, 0.0, 0.05, 0.02, 1.0, 0.9)
    assert abs(gi.hamiltonian(st, 1.0, 0.9)) < 1e-12


def test_geodesic_invariants_near_critical():
    # Subset of Gate 2 (full 1000-ray run logged in PROGRESS.md):
    # near-critical Kerr rays must keep |H| and Carter Q drifts
    # below 1e-7 (projected H; raw drift tracked separately).
    cases = [
        (0.9, 30.0, 1.26, 0.05, 0.02),
        (0.99, 40.0, 1.40, 0.12, -0.06),
        (0.0, 40.0, math.pi / 2, 0.13, 0.0),
        (0.5, 25.0, 0.8, -0.10, 0.08),
    ]
    for a, r0, th0, sx, sy in cases:
        st = gi.camera_state(r0, th0, 0.0, sx, sy, 1.0, a)
        res = gi.trace_geodesic(st, 1.0, a, r_escape=140.0)
        assert res.status in ("captured", "escaped")
        assert res.max_H_drift < 1e-7, (a, res.max_H_drift)
        assert res.max_Q_drift < 1e-7, (a, res.max_Q_drift)


def test_schwarzschild_shadow_bcrit_by_bisection():
    def outcome(sx):
        st = gi.camera_state(40.0, math.pi / 2, 0.0, sx, 0.0, 1.0, 0.0)
        E, Lz, Qc, _H = gi.constants(st, 1.0, 0.0)
        b = math.sqrt((Lz / E) ** 2 + Qc / E ** 2)
        return gi.trace_geodesic(st, 1.0, 0.0, r_escape=140.0).status, b

    lo, hi = 0.05, 0.20
    _, blo = outcome(lo)
    _, bhi = outcome(hi)
    for _ in range(20):
        mid = 0.5 * (lo + hi)
        sm, bm = outcome(mid)
        if sm == "captured":
            lo, blo = mid, bm
        else:
            hi, bhi = mid, bm
    b_meas = 0.5 * (blo + bhi)
    assert b_meas == pytest.approx(3 * math.sqrt(3), rel=1e-4)


def test_disk_crossing_recorded():
    # Equatorial camera ray aimed slightly off-center crosses the
    # disk plane outside ISCO for a Schwarzschild hole.
    st = gi.camera_state(30.0, math.pi / 2 - 0.25, 0.0, 0.10, 0.05, 1.0, 0.0)
    res = gi.trace_geodesic(st, 1.0, 0.0, r_escape=120.0, r_disk_out=20.0)
    assert res.status in ("captured", "escaped")
    for c in res.crossings:
        assert abs(c[2] - math.pi / 2) < 1e-9
        assert 6.0 <= c[1] <= 20.0


# ---------------- Phase 3: disk transfer + gravitational waves ----------------

import accretion_disk as ad  # noqa: E402
import gravitational_waves as gw  # noqa: E402


def test_novikov_thorne_profile():
    for a in (0.0, 0.9):
        M = 1.0
        ris = km.isco_radius(M, a)
        prof = ad._nt_flux_profile(M, a)
        assert ad.novikov_thorne_T(ris, M, a, _profile=prof) == 0.0
        r_peak, t_peak = ad.disk_Tmax(M, a)
        assert t_peak > 0.05
        assert ris < r_peak < 4.0 * ris
        # Temperature falls off far out (but remains positive inside grid).
        assert ad.novikov_thorne_T(8.0 * ris, M, a, _profile=prof) < t_peak


def test_blackbody_rgb_ranges():
    r, g, b = ad.blackbody_rgb(3000.0)
    assert r == pytest.approx(1.0) and 0.5 < g < 0.85 and 0.2 < b < 0.6
    r2, g2, b2 = ad.blackbody_rgb(10000.0)
    assert b2 == pytest.approx(1.0) and r2 < b2
    assert ad.blackbody_rgb(0.0) == (0.0, 0.0, 0.0)


def test_doppler_asymmetry_a099_incl80():
    # Gate 3: strong left/right beaming asymmetry at a = 0.99, 80 deg.
    # Symmetric screen rays hitting the disk on the approaching
    # (g > 1) and receding (g < 1) sides; compare g^4 intensities.
    a, M = 0.99, 1.0
    th0 = math.radians(80.0)
    r0 = 30.0

    def primary_g(sx):
        st = gi.camera_state(r0, th0, 0.0, sx, 0.0, M, a)
        res = gi.trace_geodesic(st, M, a, r_escape=140.0)
        if not res.crossings:
            return None
        c = res.crossings[0]
        return ad.redshift_g(c, float(c[1]), M, a, cam=(r0, th0, 0.0))

    g_app = primary_g(0.14)    # approaching side
    g_rec = primary_g(-0.14)   # receding side
    assert g_app is not None and g_rec is not None
    assert g_app > 1.15, g_app
    assert g_rec < 0.6, g_rec
    assert (g_app ** 4) / (g_rec ** 4) > 20.0


def test_chirp_mass_value():
    # 30 + 30 Msun: Mc = 30 * 2^{-1/5} = 26.116...
    assert gw.chirp_mass(30.0, 30.0) == pytest.approx(30.0 * 2 ** (-0.2), rel=1e-12)
    assert gw.chirp_mass(10.0, 20.0) == pytest.approx(
        (200.0) ** 0.6 / (30.0) ** 0.2, rel=1e-12)


def test_inspiral_waveform_and_peters_slope():
    w = gw.inspiral_waveform(30.0, 30.0, f_start=15.0, f_end=120.0, n=4000)
    assert w["f_gw"][0] == pytest.approx(15.0, rel=1e-6)
    assert w["f_gw"][-1] == pytest.approx(120.0, rel=1e-3)
    assert np.all(np.diff(w["phi"]) >= 0)
    # Amplitude grows toward merger.
    amp = np.abs(w["h_plus"]) + np.abs(w["h_cross"])
    assert amp[-100:].max() > 3.0 * amp[:100].max()
    slope = gw.peters_slope(30.0, 30.0)
    assert slope == pytest.approx(-3.0 / 8.0, abs=0.02)


def test_wav_export(tmp_path):
    samples, sr = gw.chirp_audio_samples(30.0, 30.0, seconds=1.0,
                                         sample_rate=22050)
    path = str(tmp_path / "chirp.wav")
    gw.write_wav(path, samples, sr)
    import wave as wavemod
    with wavemod.open(path) as wf:
        assert wf.getframerate() == 22050
        assert wf.getnframes() == len(samples)
        assert wf.getsampwidth() == 2
