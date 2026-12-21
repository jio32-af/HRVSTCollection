#!/usr/bin/env python3
"""HRVSTKerr.render_cli -- publication-grade PNG Kerr raytracer.

Traces every pixel with the exact Hamiltonian geodesic integrator
(geodesic_integrator.trace_geodesic, adaptive Dormand-Prince RK45,
null-cone projection), shades equatorial Novikov-Thorne disk
crossings (primary + secondary lensed crossings) with exact
redshift g-factors (I_obs = g^4 I_emit, T_obs = g * T_emit), and
writes a PNG via a stdlib encoder (no image libraries).

This is the reference-quality Python path: exact physics, slow
(~0.1 s/ray single-core at rtol=1e-9; rows parallelize with
multiprocessing).  The real-time path is web/index.html (WebGL2).

Usage:
    .venv/bin/python render_cli.py --out assets/render.png \
        --width 320 --height 180 --spin 0.95 --inclination-deg 80 \
        --cam-r 30 --procs 8
"""

from __future__ import annotations

import argparse
import math
import struct
import time
import zlib
from multiprocessing import Pool

import accretion_disk as ad
import numpy as np

import geodesic_integrator as gi
import kerr_metric as km


def _turbulence(r: float, phi: float) -> float:
    """Cheap multi-scale filament modulation for the Python renderer
    (the WebGL path uses 3D fBm; here a few sheared sinusoids)."""
    om = math.log(max(r, 1.01))
    v = (0.62 * math.sin(3.0 * phi + 9.0 * om)
         + 0.38 * math.sin(7.0 * phi - 17.0 * om + 1.7)
         + 0.21 * math.sin(13.0 * phi + 31.0 * om))
    return 0.75 + 0.45 * v


def _starfield(theta: float, phi: float) -> tuple[float, float, float]:
    """Dim hashed stars on the celestial sphere (escape direction)."""
    # Quantize direction into cells; sparse bright cells become stars.
    cell_th = math.floor(theta / 0.03)
    cell_ph = math.floor(phi / 0.03)
    h = math.sin(cell_th * 127.1 + cell_ph * 311.7) * 43758.5453
    frac = h - math.floor(h)
    if frac < 0.985:
        return (0.004, 0.005, 0.008)
    b = 0.25 + 0.5 * (frac - 0.985) / 0.015
    return (b * 0.85, b * 0.9, b)


def _shade_pixel(args):
    (row, width, height, M, a, r0, th0, fov, disk_out, profile,
     tmax_r, ris) = args
    cam = (r0, th0, 0.0)
    out = bytearray()
    for col in range(width):
        sx = (2.0 * (col + 0.5) / width - 1.0) * fov
        sy = (1.0 - 2.0 * (row + 0.5) / height) * fov * (height / width)
        st = gi.camera_state(r0, th0, 0.0, sx, sy, M, a)
        res = gi.trace_geodesic(st, M, a, r_escape=140.0, rtol=1e-9,
                                atol=1e-11, r_disk_out=disk_out)
        cr = cg = cb = 0.0
        if res.crossings:
            r_grid, f_grid = profile
            fmax = float(f_grid.max())
            for ci, c in enumerate(res.crossings[:3]):
                rc = float(c[1])
                if rc < ris:
                    continue
                g = ad.redshift_g(c, rc, M, a, cam=cam)
                Fr = float(np.interp(rc, r_grid, f_grid,
                                     left=0.0, right=0.0))
                emit = (Fr / fmax) if fmax > 0 else 0.0
                temp = ad.color_temperature_kelvin(rc, M, a,
                                                   _profile=profile)
                temp_obs = temp * max(g, 0.0)
                rgb = ad.blackbody_rgb(temp_obs)
                turb = _turbulence(rc, float(c[3]))
                dim = 1.0 / (1.0 + 0.7 * ci)  # secondary crossings dimmer
                inten = (g ** 4) * emit * turb * dim * 0.55
                cr += rgb[0] * inten
                cg += rgb[1] * inten
                cb += rgb[2] * inten
        if res.status == "escaped" and not res.crossings:
            fs = res.final_state
            cr, cg, cb = _starfield(float(fs[2]), float(fs[3]))
        elif res.status == "escaped":
            fs = res.final_state
            sr, sg, sb = _starfield(float(fs[2]), float(fs[3]))
            cr, cg, cb = cr + sr, cg + sg, cb + sb
        # Soft ACES-like rolloff + gamma for PNG display.
        for v in (cr, cg, cb):
            v = max(v, 0.0)
            v = v * (2.51 * v + 0.03) / (v * (2.43 * v + 0.59) + 0.14)
            v = min(max(v, 0.0), 1.0) ** (1.0 / 2.2)
            out.append(int(v * 255.0 + 0.5))
    return bytes(out)


def write_png(path: str, width: int, height: int, rgb: bytes) -> None:
    """Minimal stdlib PNG encoder (8-bit RGB, filter 0 per row)."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = bytearray()
    stride = width * 3
    for y in range(height):
        raw.append(0)
        raw.extend(rgb[y * stride:(y + 1) * stride])
    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height,
                                        8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(bytes(raw), 6))
           + chunk(b"IEND", b""))
    with open(path, "wb") as f:
        f.write(png)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="HRVSTKerr PNG raytracer")
    ap.add_argument("--out", default="assets/render.png")
    ap.add_argument("--width", type=int, default=192)
    ap.add_argument("--height", type=int, default=108)
    ap.add_argument("--spin", type=float, default=0.95, help="a/M in [0, 0.998]")
    ap.add_argument("--inclination-deg", type=float, default=80.0)
    ap.add_argument("--cam-r", type=float, default=30.0)
    ap.add_argument("--fov", type=float, default=0.24,
                    help="half-width tangent screen coordinate")
    ap.add_argument("--disk-out", type=float, default=20.0)
    ap.add_argument("--procs", type=int, default=8)
    args = ap.parse_args(argv)

    M = 1.0
    a = args.spin * M
    th0 = math.radians(args.inclination_deg)
    profile = ad._nt_flux_profile(M, a)
    ris = km.isco_radius(M, a, prograde=True)
    tasks = [(row, args.width, args.height, M, a, args.cam_r, th0,
              args.fov, args.disk_out, profile, 0.0, ris)
             for row in range(args.height)]
    t0 = time.time()
    if args.procs > 1:
        with Pool(args.procs) as pool:
            rows = pool.map(_shade_pixel, tasks)
    else:
        rows = [_shade_pixel(t) for t in tasks]
    rgb = b"".join(rows)
    write_png(args.out, args.width, args.height, rgb)
    print(f"render_cli: wrote {args.out} {args.width}x{args.height} "
          f"spin={args.spin} incl={args.inclination_deg}deg "
          f"in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
