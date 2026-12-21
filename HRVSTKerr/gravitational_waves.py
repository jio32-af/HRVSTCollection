"""HRVSTKerr.gravitational_waves -- binary inspiral strain (quadrupole).

Leading-order (Newtonian orbit + quadrupole radiation, Peters 1964)
inspiral of a circular binary black hole with component masses
m1, m2 (solar masses), chirp mass
    M_chirp = (m1 m2)^{3/5} / (m1 + m2)^{1/5},
GW frequency evolution (f = GW frequency = 2 f_orb)
    df/dt = (96/5) pi^{8/3} (G M_chirp / c^3)^{5/3} f^{11/3},
equivalently tau(f) = t_c - t = (5/256) (G M_c/c^3)^{-5/3} (pi f)^{-8/3}
so f(tau) ~ tau^{-3/8} (Peters-Mathews scaling).  Strain polarizations
at luminosity distance D and inclination iota:
    h_+ = A(t) (1 + cos^2 iota)/2 cos(Phi(t))
    h_x = A(t) cos(iota) sin(Phi(t)),
    A(t) = 4 (G M_c/c^3)^{5/3} (pi f)^{2/3} (c / D)   [geometrized]
with Phi the GW phase (integral of 2 pi f).  Audio export writes
time-scaled 16-bit PCM WAV (inspiral compressed to seconds).
"""

from __future__ import annotations

import math
import struct
import wave

import numpy as np

TSUN = 4.9254909476412675e-6  # G M_sun / c^3 in seconds
MPC_M = 3.0856775814913673e22  # 1 Mpc in metres
C_LIGHT = 299792458.0


def chirp_mass(m1: float, m2: float) -> float:
    """Chirp mass (solar masses) for component masses m1, m2."""
    return (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2


def tau_of_f(f: np.ndarray, mchirp_solar: float):
    """Time to coalescence tau(f) = (5/256) Mc_s^{-5/3} (pi f)^{-8/3}."""
    mc_s = mchirp_solar * TSUN
    return (5.0 / 256.0) * mc_s ** (-5.0 / 3.0) * (np.pi * f) ** (-8.0 / 3.0)


def inspiral_waveform(m1: float, m2: float, f_start: float = 10.0,
                      f_end: float = 200.0, n: int = 20000,
                      distance_mpc: float = 100.0,
                      inclination_rad: float = 0.0):
    """Sample the inspiral waveform on a uniform time grid.

    Returns dict with t (s, 0 at f_start, increasing toward
    coalescence at t_c), f_gw (Hz), phi (GW phase, rad),
    h_plus, h_cross (dimensionless strain).  Sampling is uniform
    in t over [0, tau(f_start) - tau(f_end)]; f(t) obtained by
    inverting tau(f) on a fine log-f grid, phase by cumulative
    trapezoid integration of 2*pi*f on that grid (interpolated).
    """
    mc = chirp_mass(m1, m2)
    duration = float(tau_of_f(np.array([f_start]), mc)[0]
                     - tau_of_f(np.array([f_end]), mc)[0])
    t = np.linspace(0.0, duration, n)
    tau = float(tau_of_f(np.array([f_start]), mc)[0]) - t
    # Invert tau = K f^{-8/3} analytically (monotonic):
    mc_s = mc * TSUN
    K = (5.0 / 256.0) * mc_s ** (-5.0 / 3.0) * math.pi ** (-8.0 / 3.0)
    f_gw = (tau / K) ** (-3.0 / 8.0)
    f_gw = np.clip(f_gw, f_start, f_end)
    # Phase: Phi(t) = int 2 pi f dt, cumulative trapezoid on samples.
    phi = np.zeros(n)
    if n > 1:
        phi[1:] = np.cumsum(0.5 * (f_gw[1:] + f_gw[:-1]) * np.diff(t) * 2.0 * math.pi)
    amp = 4.0 * mc_s ** (5.0 / 3.0) * (math.pi * f_gw) ** (2.0 / 3.0) \
        * (C_LIGHT / (distance_mpc * MPC_M))
    ci = math.cos(inclination_rad)
    h_plus = amp * (1.0 + ci * ci) / 2.0 * np.cos(phi)
    h_cross = amp * ci * np.sin(phi)
    return {"t": t, "f_gw": f_gw, "phi": phi, "h_plus": h_plus,
            "h_cross": h_cross, "chirp_mass": mc, "duration": duration,
            "tau": tau}


def peters_slope(m1: float, m2: float, f_start: float = 15.0,
                 f_end: float = 120.0, n: int = 4000) -> float:
    """Fit log f vs log tau slope (expect -3/8 = -0.375)."""
    w = inspiral_waveform(m1, m2, f_start=f_start, f_end=f_end, n=n)
    x = np.log(w["tau"][1:-1])
    y = np.log(w["f_gw"][1:-1])
    A = np.vstack([x, np.ones_like(x)]).T
    slope, _intercept = np.linalg.lstsq(A, y, rcond=None)[0]
    return float(slope)


def chirp_audio_samples(m1: float, m2: float, seconds: float = 6.0,
                        sample_rate: int = 44100, f_start: float = 20.0,
                        f_end: float = 800.0):
    """Time-scaled chirp audio: real inspiral compressed to `seconds`.

    Uses the inspiral phase/amplitude shape mapped onto the audio
    interval (frequency sweep f_start -> f_end), returning float
    samples in [-1, 1] (h_plus + h_cross normalized).
    """
    n = int(seconds * sample_rate)
    w = inspiral_waveform(m1, m2, f_start=f_start, f_end=f_end,
                          n=max(n, 4096), inclination_rad=0.6)
    idx = np.linspace(0, len(w["phi"]) - 1, n).astype(int)
    sig = w["h_plus"][idx] + w["h_cross"][idx]
    peak = np.max(np.abs(sig)) or 1.0
    return (sig / peak).astype(np.float64), sample_rate


def write_wav(path: str, samples, sample_rate: int) -> None:
    """Write mono 16-bit PCM WAV from float samples in [-1, 1]."""
    frames = b"".join(
        struct.pack("<h", int(max(-1.0, min(1.0, float(s))) * 32767))
        for s in samples)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(frames)
