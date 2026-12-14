#!/usr/bin/env python3
"""HRVSTFHE.nn -- noise-aware MLP + fully encrypted inference (stdlib only).

Stage 2 of HRVSTFHE. Trains a small MLP (default 2->8->8->2) in pure Python
on a seeded two-spiral dataset with Noise-Aware Training (simulated CKKS
truncation noise injected into every forward pass), then runs inference
fully under encryption with the ``ckks`` core from stage 1.

What is implemented (maps to the stage brief):

  (a) SIMD diagonal (Halevi-Shoup) matrix-vector multiply built only on the
      core rotation API (``rotate_keygen`` / ``rotate``). The batch of B test
      samples is packed feature-major: slot ``j*B+b`` holds feature ``j`` of
      sample ``b`` (``n`` = padded square width, ``n*B`` divides 512 so the
      tiling has no wrap-around contamination). Output ``y_i(b)`` is formed
      as ``sum_k mask_k .* rot(ct, k*B)`` with
      ``mask_k[i*B+b] = W[i][(i+k) mod n]``.
  (b) Degree-4 Chebyshev interpolant of GELU on the stated interval
      ``[CHEB_A, CHEB_B]`` (default ``[-4, 4]``), fitted at Chebyshev nodes
      via discrete orthogonality, converted to monomial form for encrypted
      evaluation. Max abs error vs true GELU on a dense grid is measured and
      reported (``cheb_max_err``).
  (c) Seeded two-spiral 2-class generator + pure-Python MLP trained with
      full-batch Adam. The activation used in training IS the Chebyshev
      polynomial, so plaintext and encrypted inference evaluate the same
      function; forward passes add ``N(0, sigma^2)`` noise (Irwin-Hall-12,
      ``TRAIN_NOISE_SIGMA``) to every pre-activation.
  (d) End-to-end encrypted inference: encrypt the packed input, run
      encrypted linear layers + Chebyshev activations, decrypt the logits.
      Reports plaintext accuracy vs encrypted accuracy on the same subset
      plus per-layer precision loss in bits.

Depth budget (chain L=3, levels 3..0). Ciphertexts are encrypted at scale
``S0 = 2^36`` (rotation key-switch noise is ~1/S0-absolute: 2^30 measured
4e-2 per matvec, 2^38 measures 1.5e-4, 2^36 measures 6e-4 -- still under
the 1e-3 matvec bound). A smaller S0 is deliberate: the lazy-rescale
activation output scale grows as S0^4*G/q_last (~2^97 here), and the final
layer's mask scale sp3 must fit peak*scale*sp3 inside the ~2^120 level-1
modulus; S0 = 2^36 leaves room for sp3 ~ 2^14 (mask DFT bins then round
to 0.04% instead of 2.5%), while S0 = 2^38 squeezed sp3 to 256 and cost
~3 units of logits error to mask-encoding rounding. Plaintext weight
masks are encoded at scale ``q_last`` of
the current level, so mult+rescale restores the scale. Each linear layer
costs 1 level, each lazy-rescale activation (all ciphertext-ciphertext
products formed first at one level, single rescale at the end, so no
ciphertext ever needs level/scale alignment with another) costs 1 level.
One block (linear + activation) therefore costs 2 levels; a single
decrypt/re-encrypt refresh -- documented here as an interactive stand-in
for bootstrapping, which the L=3 chain cannot provide -- separates the two
blocks. Level flow: lin1@3->2, act1@2->1, refresh to 3, lin2@3->2,
act2@2->1, lin3@1->0, decrypt. The last layer uses a range-matched mask
scale (largest power of two keeping peak*scale*sp inside the level-1
modulus with 8x margin, from the plaintext logit peak): its input already
sits at ~2^97, so a full q_last mask would overflow before its rescale.

Only the standard library is used. All randomness is seeded
(``ckks.DetRNG`` everywhere); rerunning any command reproduces bit-identical
weights and reports.

Usage:
  python3 nn.py selftest   # fast deterministic checks (small arch + batch)
  python3 nn.py train      # full pipeline, writes nn_weights.json/nn_results.json
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

try:
    import ckks
except ImportError:  # allow `python3 HRVSTFHE/nn.py ...` from the repo root
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import ckks

Mat = List[List[float]]
Vec = List[float]

# ---------------------------------------------------------------------------
# Configuration (all deterministic; every seed below is part of the report).
# ---------------------------------------------------------------------------

ARCH: List[int] = [2, 8, 8, 2]          # MLP layer widths (brief: 2->8->8->2)
CHEB_A: float = -4.0                    # Chebyshev fit interval (stated)
CHEB_B: float = 4.0
CHEB_DEG: int = 4                       # degree of the GELU polynomial
CHEB_GRID: int = 801                    # reporting grid for max abs error

S0: float = float(1 << 36)              # inference ciphertext scale
LIN3_MARGIN: float = 8.0               # final-layer modulus safety margin
TRAIN_NOISE_SIGMA: float = 0.01         # simulated CKKS truncation noise
TRAIN_LR: float = 0.01                  # full-batch Adam step size
TRAIN_L2: float = 0.0                   # L2 on weights (1e-3/1e-2 tried:
                                        # shrank nothing / stalled training)
TRAIN_EPOCHS: int = 400                 # full `train` epochs
TRAIN_N_PER_CLASS: int = 200            # full `train` dataset size per class
TEST_FRAC: float = 0.2                  # held-out fraction (seeded shuffle)
ENC_SUBSET: int = 64                    # encrypted-eval batch (n*B | 512)

SEED_DATA: int = 20260701
SEED_INIT: int = 20260702
SEED_NOISE: int = 20260703
SEED_KEY: int = 20260704
SEED_ENC: int = 20260705
SEED_RLK: int = 20260706
SEED_ROT3: int = 20260707
SEED_ROT1: int = 20260708
SEED_REFRESH: int = 20260709

# ---------------------------------------------------------------------------
# 1. GELU + Chebyshev degree-4 fit + tiny polynomial helpers.
# ---------------------------------------------------------------------------

def gelu(x: float) -> float:
    """Exact GELU(x) = x * Phi(x), via math.erf (stdlib)."""
    return x * 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _poly_eval(mono: List[float], x: float) -> float:
    acc = 0.0
    for c in reversed(mono):
        acc = acc * x + c
    return acc


def _poly_deriv(mono: List[float]) -> List[float]:
    return [k * mono[k] for k in range(1, len(mono))]


def chebyshev_fit_gelu(a: float = CHEB_A, b: float = CHEB_B,
                       deg: int = CHEB_DEG) -> Tuple[List[float], List[float]]:
    """Interpolate GELU at ``deg+1`` Chebyshev nodes mapped to [a, b].

    Returns (cheb_coeffs, mono_coeffs): the basis coefficients c_k of
    ``sum c_k T_k`` and the same polynomial in ascending monomial form.
    Discrete orthogonality at the nodes makes this exact (no solver needed).
    """
    m = deg + 1
    thetas = [math.pi * (2 * j + 1) / (2 * m) for j in range(m)]
    t_nodes = [math.cos(th) for th in thetas]
    x_nodes = [0.5 * (a + b) + 0.5 * (b - a) * t for t in t_nodes]
    fvals = [gelu(x) for x in x_nodes]
    cheb: List[float] = []
    for k in range(m):
        s = sum(fv * math.cos(k * th) for fv, th in zip(fvals, thetas))
        cheb.append(s / m if k == 0 else 2.0 * s / m)
    # T_k -> monomial (in t), ascending coefficients.
    t_polys: List[List[float]] = [[1.0], [0.0, 1.0]]
    for k in range(2, m):
        prev = t_polys[k - 1]
        p2 = [0.0] * (len(prev) + 1)
        for i, c in enumerate(prev):
            p2[i + 1] += 2.0 * c
        p1 = t_polys[k - 2]
        while len(p2) < len(p1):
            p2.append(0.0)
        for i, c in enumerate(p1):
            p2[i] -= c
        t_polys.append(p2)
    mono_t = [0.0] * m
    for k in range(m):
        for i, c in enumerate(t_polys[k]):
            mono_t[i] += cheb[k] * c
    # Affine map t = u*x + v with u = 2/(b-a), v = -(a+b)/(b-a).
    u = 2.0 / (b - a)
    v = -(a + b) / (b - a)
    mono = [0.0] * m
    pw = [1.0]  # pw[i] = (u*x+v)^i expansion built iteratively
    for k in range(m):
        if k > 0:
            nxt = [0.0] * (k + 1)
            prev = pw
            for i, c in enumerate(prev):
                nxt[i] += c * v
                nxt[i + 1] += c * u
            pw = nxt
        for i, c in enumerate(pw):
            mono[i] += mono_t[k] * c
    # Cosine-transform dust (|c| < 1e-12, e.g. the odd x^3 term of the
    # near-even GELU fit) is zeroed so both paths share identical mono and
    # the gain computation ignores it.
    mono = [0.0 if abs(c) < 1e-12 else c for c in mono]
    return cheb, mono


def cheb_max_abs_error(mono: List[float], a: float = CHEB_A,
                       b: float = CHEB_B, grid: int = CHEB_GRID) -> float:
    """Max |poly(x) - gelu(x)| on a uniform grid over [a, b]."""
    worst = 0.0
    for g in range(grid):
        x = a + (b - a) * g / (grid - 1)
        worst = max(worst, abs(_poly_eval(mono, x) - gelu(x)))
    return worst


def activation_gain(mono: List[float]) -> float:
    """Rescale gain G so the smallest nonzero coeff survives int rounding.

    Term k is encoded at scale P4*G/Pk; term deg needs |c_deg|*G >> 1.
    Adaptive, deterministic, floored at 2^10.
    """
    mags = [abs(c) for c in mono[1:] if c != 0.0]
    if not mags:
        return float(1 << 10)
    need = 64.0 / min(mags)
    return float(2 ** max(10, int(math.ceil(math.log2(need)))))


# ---------------------------------------------------------------------------
# 2. Seeded two-spiral dataset (stdlib only).
# ---------------------------------------------------------------------------

def gen_spiral(n_per_class: int, seed: int = SEED_DATA,
               jitter: float = 0.06) -> Tuple[List[Vec], List[int]]:
    """Two interleaved spirals, 1.5 turns, deterministic via DetRNG."""
    rng = ckks.DetRNG(seed)
    pts: List[Vec] = []
    lab: List[int] = []
    for c in (0, 1):
        for i in range(n_per_class):
            t = (i + 0.5) / n_per_class * 3.0 * math.pi
            r = 0.25 + 1.25 * (t / (3.0 * math.pi))
            ang = t + c * math.pi
            jx = (rng.uniform_float() * 2.0 - 1.0) * jitter
            jy = (rng.uniform_float() * 2.0 - 1.0) * jitter
            pts.append([r * math.cos(ang) + jx, r * math.sin(ang) + jy])
            lab.append(c)
    return pts, lab


def train_test_split(pts: List[Vec], lab: List[int], test_frac: float,
                     seed: int) -> Tuple[List[Vec], List[int], List[Vec], List[int]]:
    """Seeded Fisher-Yates shuffle, then a trailing held-out test block."""
    rng = ckks.DetRNG(seed + 999)
    idx = list(range(len(pts)))
    for i in range(len(idx) - 1, 0, -1):
        j = rng.next64() % (i + 1)
        idx[i], idx[j] = idx[j], idx[i]
    n_test = int(round(len(pts) * test_frac))
    te = idx[:n_test]
    tr = idx[n_test:]
    return ([pts[i] for i in tr], [lab[i] for i in tr],
            [pts[i] for i in te], [lab[i] for i in te])


# ---------------------------------------------------------------------------
# 3. Pure-Python MLP (Xavier init, polynomial activation, Adam, NAT noise).
# ---------------------------------------------------------------------------

def _gauss(rng: ckks.DetRNG) -> float:
    """~N(0,1) float via Irwin-Hall-12 (variance exactly 1)."""
    return sum(rng.uniform_float() for _ in range(12)) - 6.0


class MLP:
    """Fully connected net; hidden activation = GELU Chebyshev polynomial."""

    def __init__(self, dims: List[int], seed: int = SEED_INIT) -> None:
        rng = ckks.DetRNG(seed)
        self.dims = list(dims)
        self.W: List[Mat] = []
        self.b: List[Vec] = []
        for din, dout in zip(dims[:-1], dims[1:]):
            lim = math.sqrt(6.0 / (din + dout))
            self.W.append([[(rng.uniform_float() * 2.0 - 1.0) * lim
                            for _ in range(din)] for _ in range(dout)])
            self.b.append([0.0] * dout)

    def forward(self, x: Vec, mono: List[float],
                noise_rng: Optional[ckks.DetRNG] = None,
                sigma: float = 0.0) -> Tuple[Vec, List[Tuple[Vec, Vec]]]:
        """Logits + per-layer (noisy-z, activation) cache for backprop."""
        dmono = _poly_deriv(mono)  # noqa: F841 (kept for symmetry w/ backward)
        a = list(x)
        cache: List[Tuple[Vec, Vec]] = []
        for li in range(len(self.W)):
            z = [sum(w * av for w, av in zip(row, a)) + bv
                 for row, bv in zip(self.W[li], self.b[li])]
            if noise_rng is not None and sigma > 0.0:
                z = [v + _gauss(noise_rng) * sigma for v in z]
            if li == len(self.W) - 1:
                cache.append((z, z))
                a = z
            else:
                cache.append((z, [_poly_eval(mono, v) for v in z]))
                a = cache[-1][1]
        return a, cache

    @staticmethod
    def softmax(logits: Vec) -> Vec:
        m = max(logits)
        ex = [math.exp(v - m) for v in logits]
        s = sum(ex)
        return [v / s for v in ex]


def _clip_norm(grads: List[float], cap: float) -> List[float]:
    n = math.sqrt(sum(g * g for g in grads))
    if n > cap:
        return [g * cap / n for g in grads]
    return grads


def train_mlp(mlp: MLP, mono: List[float], X: List[Vec], Y: List[int],
              epochs: int, lr: float, sigma: float,
              seed: int = SEED_NOISE, l2: float = 1e-3) -> List[float]:
    """Full-batch Adam with Noise-Aware Training. Returns loss history.

    ``l2`` adds ``l2 * param`` to each gradient (keeps weights small, which
    directly caps encrypted-evaluation noise growth through x^4 and the
    level-1 modulus load of the final layer).
    """
    n = len(X)
    npar = sum(mlp.dims[l + 1] * mlp.dims[l] for l in range(len(mlp.W)))
    npar += sum(mlp.dims[1:])
    m = [0.0] * npar
    v = [0.0] * npar
    b1, b2, eps = 0.9, 0.999, 1e-8
    dmono = _poly_deriv(mono)
    hist: List[float] = []
    for ep in range(1, epochs + 1):
        noise_rng = ckks.DetRNG(seed + ep) if sigma > 0.0 else None
        gW: List[Mat] = [[[0.0] * mlp.dims[l] for _ in range(mlp.dims[l + 1])]
                         for l in range(len(mlp.W))]
        gb: List[Vec] = [[0.0] * mlp.dims[l + 1] for l in range(len(mlp.W))]
        loss = 0.0
        for x, y in zip(X, Y):
            logits, cache = mlp.forward(x, mono, noise_rng, sigma)
            probs = MLP.softmax(logits)
            loss += -math.log(max(probs[y], 1e-300))
            dz: Vec = [p - (1.0 if i == y else 0.0) for i, p in enumerate(probs)]
            for li in reversed(range(len(mlp.W))):
                z, _aval = cache[li]
                ain_v: Vec = list(x) if li == 0 else cache[li - 1][1]
                for o in range(mlp.dims[li + 1]):
                    gb[li][o] += dz[o]
                    row = gW[li][o]
                    for j in range(mlp.dims[li]):
                        row[j] += dz[o] * ain_v[j]
                if li > 0:
                    zp = cache[li - 1][0]
                    dz = [sum(mlp.W[li][o][j] * dz[o]
                              for o in range(mlp.dims[li + 1]))
                          * _poly_eval(dmono, zp[j])
                          for j in range(mlp.dims[li])]
        loss /= n
        flat: List[float] = []
        for li in range(len(mlp.W)):
            for o in range(mlp.dims[li + 1]):
                flat.extend([g / n + l2 * w
                             for g, w in zip(gW[li][o], mlp.W[li][o])])
            flat.extend([g / n for g in gb[li]])
        flat = _clip_norm(flat, 5.0)
        t = ep
        for i, g in enumerate(flat):
            m[i] = b1 * m[i] + (1 - b1) * g
            v[i] = b2 * v[i] + (1 - b2) * g * g
            step = (lr * (m[i] / (1 - b1 ** t))
                    / (math.sqrt(v[i] / (1 - b2 ** t)) + eps))
            flat[i] = step
        it = iter(flat)
        for li in range(len(mlp.W)):
            for o in range(mlp.dims[li + 1]):
                for j in range(mlp.dims[li]):
                    mlp.W[li][o][j] -= next(it)
            for o in range(mlp.dims[li + 1]):
                mlp.b[li][o] -= next(it)
        hist.append(loss)
    return hist


def accuracy(mlp: MLP, mono: List[float], X: List[Vec], Y: List[int]) -> float:
    """Plaintext accuracy (no injected noise)."""
    ok = 0
    for x, y in zip(X, Y):
        logits, _ = mlp.forward(x, mono, None, 0.0)
        if max(range(len(logits)), key=lambda i: logits[i]) == y:
            ok += 1
    return ok / len(X) if X else 0.0


def plain_intermediates(mlp: MLP, mono: List[float],
                        X: List[Vec]) -> Tuple[List[Vec], List[Vec], List[Vec]]:
    """Plaintext per-block outputs (post-activation) + logits for B samples."""
    a1, a2, lg = [], [], []
    for x in X:
        logits, cache = mlp.forward(x, mono, None, 0.0)
        a1.append(list(cache[0][1]))
        a2.append(list(cache[1][1]))
        lg.append(list(logits))
    return a1, a2, lg


# ---------------------------------------------------------------------------
# 4. Encrypted evaluation helpers (built on the ckks core API only).
# ---------------------------------------------------------------------------

def _tile(base: List[float], total: int) -> List[float]:
    assert total % len(base) == 0, "pattern must divide the slot count"
    return base * (total // len(base))


def pack_batch(X: List[Vec], n: int, din: int) -> List[complex]:
    """Feature-major packing: slot j*B+b = feature j of sample b, tiled."""
    bcount = len(X)
    base: List[float] = []
    for j in range(n):
        for b in range(bcount):
            base.append(X[b][j] if j < din else 0.0)
    return [complex(v, 0.0) for v in _tile(base, ckks.SLOTS)]


def unpack_batch(slots: List[complex], n: int, bcount: int,
                 nfeat: int) -> List[Vec]:
    """Inverse of pack_batch: first nfeat features of each sample."""
    base_len = n * bcount
    out: List[Vec] = [[0.0] * nfeat for _ in range(bcount)]
    for j in range(nfeat):
        for b in range(bcount):
            out[b][j] = slots[(j * bcount + b) % base_len].real
    return out


def mult_plain(ctx: ckks.RNSContext, ct: ckks.Ciphertext,
               pt: ckks.Plaintext) -> ckks.Ciphertext:
    """Ciphertext-plaintext product (no key-switch needed; scale multiplies)."""
    assert ct.level == pt.level, "level mismatch"
    c0: List[List[int]] = []
    c1: List[List[int]] = []
    for i in range(ct.level + 1):
        pi = ctx.primes[i]
        a0 = ckks.negacyclic_forward(ct.c0[i], pi)
        a1 = ckks.negacyclic_forward(ct.c1[i], pi)
        b = ckks.negacyclic_forward(pt.limbs[i], pi)
        c0.append(ckks.negacyclic_inverse(
            [pi.mul(x, y) for x, y in zip(a0, b)], pi))
        c1.append(ckks.negacyclic_inverse(
            [pi.mul(x, y) for x, y in zip(a1, b)], pi))
    return ckks.Ciphertext(c0, c1, ct.level, ct.scale * pt.scale)


def mult_nocheck(ctx: ckks.RNSContext, a: ckks.Ciphertext,
                 b: ckks.Ciphertext, rlk: ckks.KeySwitchKey) -> ckks.Ciphertext:
    """Core tensor+relinerize product without the equal-scale assertion.

    Same arithmetic as ``ckks.multiply`` (same NTT machinery, same
    relinearization key API); scales simply multiply, which the lazy-rescale
    activation bookkeeps explicitly.
    """
    assert a.level == b.level and rlk.level == a.level, "level mismatch"
    level = a.level
    d0: List[List[int]] = []
    d1: List[List[int]] = []
    d2: List[List[int]] = []
    for i in range(level + 1):
        pi = ctx.primes[i]
        a0n = ckks.negacyclic_forward(a.c0[i], pi)
        a1n = ckks.negacyclic_forward(a.c1[i], pi)
        b0n = ckks.negacyclic_forward(b.c0[i], pi)
        b1n = ckks.negacyclic_forward(b.c1[i], pi)
        d0.append(ckks.negacyclic_inverse(
            [pi.mul(x, y) for x, y in zip(a0n, b0n)], pi))
        d1.append(ckks.negacyclic_inverse(
            [(pi.mul(x1, y1) + pi.mul(x2, y2)) % pi.q
             for x1, y1, x2, y2 in zip(a0n, b1n, a1n, b0n)], pi))
        d2.append(ckks.negacyclic_inverse(
            [pi.mul(x, y) for x, y in zip(a1n, b1n)], pi))
    c0, c1 = ckks.relinearize(ctx, d0, d1, d2, rlk, level)
    return ckks.Ciphertext(c0, c1, level, a.scale * b.scale)


def pad_square(W: Mat, b: Vec, n: int, din: int, dout: int) -> Tuple[Mat, Vec]:
    """Zero-pad a (dout x din) layer to (n x n) for the square diagonal trick."""
    Wp = [[0.0] * n for _ in range(n)]
    for i in range(dout):
        for j in range(din):
            Wp[i][j] = W[i][j]
    bp = [b[i] if i < dout else 0.0 for i in range(n)]
    return Wp, bp


def enc_linear(ctx: ckks.RNSContext, codec: ckks.Codec, ct: ckks.Ciphertext,
               Wp: Mat, bp: Vec, n: int, bcount: int,
               rotkeys: Dict[int, Tuple[ckks.KeySwitchKey, int]],
               sp: Optional[float] = None) -> ckks.Ciphertext:
    """Halevi-Shoup y = Wp x + bp over the feature-major batch packing.

    ``sp`` is the weight-mask plaintext scale (default: ``q_last`` of the
    level, which restores the input scale after rescaling). The final layer
    passes a small range-matched ``sp`` chosen by the caller: its input
    already sits at scale ~2^97 from the lazy-rescale activation, so a
    full ``q_last`` mask would overflow the level-1 modulus before its
    rescale.
    """
    level = ct.level
    Sp = float(ctx.primes[level].q) if sp is None else sp
    acc: Optional[ckks.Ciphertext] = None
    for k in range(n):
        if k == 0:
            src = ct
        else:
            rk, t = rotkeys[k]
            src = ckks.rotate(ctx, ct, k * bcount, rk, t)
        base = [Wp[i][(i + k) % n] for i in range(n) for _ in range(bcount)]
        pt = ckks.encode_plaintext(
            ctx, codec,
            [complex(v, 0.0) for v in _tile(base, ckks.SLOTS)], Sp, level)
        term = mult_plain(ctx, src, pt)
        acc = term if acc is None else ckks.add(ctx, acc, term)
    assert acc is not None
    out = ckks.rescale(ctx, acc)
    bbase = [bp[j] for j in range(n) for _ in range(bcount)]
    bpt = ckks.encode_plaintext(
        ctx, codec, [complex(v, 0.0) for v in _tile(bbase, ckks.SLOTS)],
        out.scale, out.level)
    return ckks.add_plain(ctx, out, bpt)


def enc_gelu_poly(ctx: ckks.RNSContext, codec: ckks.Codec,
                  ct: ckks.Ciphertext, mono: List[float], gain: float,
                  rlk: ckks.KeySwitchKey) -> ckks.Ciphertext:
    """Encrypted degree-4 polynomial, lazy rescale (one rescale at the end).

    Powers z^2, z^3, z^4 are formed at the input level with raw multiplied
    scales P2, P3, P4; coefficient plaintexts carry compensating scales
    P4*G/Pk so every term lands exactly on P4*G (scale label set explicitly
    to dodge float-associativity dust), then one rescale closes the block.
    """
    level = ct.level
    S1 = ct.scale
    P2 = S1 * S1
    P3 = P2 * S1
    P4 = P2 * P2
    target = P4 * gain
    have = {k for k in range(2, 5) if mono[k] != 0.0}
    x2 = x3 = x4 = None
    if have & {2, 3, 4}:
        x2 = mult_nocheck(ctx, ct, ct, rlk)
        x2.scale = P2
    if 3 in have:
        assert x2 is not None
        x3 = mult_nocheck(ctx, x2, ct, rlk)
        x3.scale = P3
    if 4 in have:
        assert x2 is not None
        x4 = mult_nocheck(ctx, x2, x2, rlk)
        x4.scale = P4
    by_pow = {1: (ct, S1), 2: (x2, P2), 3: (x3, P3), 4: (x4, P4)}
    acc: Optional[ckks.Ciphertext] = None
    for k in range(1, 5):
        ck = mono[k]
        if ck == 0.0:
            continue
        pwct, pk_scale = by_pow[k]
        assert pwct is not None
        cpt = ckks.encode_plaintext(
            ctx, codec, [complex(ck, 0.0)] * ckks.SLOTS,
            target / pk_scale, level)
        term = mult_plain(ctx, pwct, cpt)
        term.scale = target
        acc = term if acc is None else ckks.add(ctx, acc, term)
    assert acc is not None
    c0pt = ckks.encode_plaintext(
        ctx, codec, [complex(mono[0], 0.0)] * ckks.SLOTS, target, level)
    return ckks.rescale(ctx, ckks.add_plain(ctx, acc, c0pt))


# ---------------------------------------------------------------------------
# 5. End-to-end encrypted inference + precision accounting.
# ---------------------------------------------------------------------------

def _bits(plain: List[Vec], dec: List[Vec]) -> Tuple[float, float, float]:
    """(max_abs_plain, max_abs_err, effective bits = log2 ratio)."""
    peak = max(abs(v) for row in plain for v in row)
    err = max(abs(p - d) for pr, dr in zip(plain, dec)
              for p, d in zip(pr, dr))
    bits = math.log2(peak / err) if peak > 0 and err > 0 else float("inf")
    return peak, err, bits


def encrypted_inference(mlp: MLP, mono: List[float], gain: float,
                        Xsub: List[Vec], verbose: bool = True
                        ) -> Dict[str, object]:
    """Run the full network on packed encrypted inputs; return metrics."""
    t_all = time.time()
    ctx = ckks.RNSContext()
    codec = ckks.Codec()
    top = ctx.nprimes - 1
    n = max(mlp.dims)
    bcount = len(Xsub)
    assert 512 % (n * bcount) == 0, "n*B must divide SLOTS"
    din = mlp.dims[0]

    def log(msg: str) -> None:
        if verbose:
            print(msg, flush=True)

    sk, pk = ckks.keygen(ctx, seed=SEED_KEY)
    log("keys: keygen done")
    rlk = ckks.relin_keygen(ctx, sk, seed=SEED_RLK, level=2)
    log("keys: relin key (level 2) done")
    rot3: Dict[int, Tuple[ckks.KeySwitchKey, int]] = {}
    for k in range(1, n):
        rot3[k] = ckks.rotate_keygen(ctx, sk, k * bcount, SEED_ROT3 + k,
                                     level=3)
    log("keys: %d rotation keys (level 3) done" % (n - 1))
    rot1: Dict[int, Tuple[ckks.KeySwitchKey, int]] = {}
    for k in range(1, n):
        rot1[k] = ckks.rotate_keygen(ctx, sk, k * bcount, SEED_ROT1 + k,
                                     level=1)
    log("keys: %d rotation keys (level 1) done" % (n - 1))

    W1p, b1p = pad_square(mlp.W[0], mlp.b[0], n, mlp.dims[0], mlp.dims[1])
    W2p, b2p = pad_square(mlp.W[1], mlp.b[1], n, mlp.dims[1], mlp.dims[2])
    W3p, b3p = pad_square(mlp.W[2], mlp.b[2], n, mlp.dims[2], mlp.dims[3])

    pt = ckks.encode_plaintext(ctx, codec, pack_batch(Xsub, n, din), S0, top)
    ct = ckks.encrypt(ctx, pt, pk, seed=SEED_ENC)
    log("block1: input encrypted (level %d, scale 2^%.1f)"
        % (ct.level, math.log2(ct.scale)))

    ct = enc_linear(ctx, codec, ct, W1p, b1p, n, bcount, rot3)
    log("block1: linear done (level %d)" % ct.level)
    ct = enc_gelu_poly(ctx, codec, ct, mono, gain, rlk)
    log("block1: activation done (level %d)" % ct.level)
    dec1_full = ckks.decrypt(ctx, codec, ct, sk)
    a1e = unpack_batch(dec1_full, n, bcount, mlp.dims[1])

    # Interactive refresh (bootstrapping stand-in): back to top level/scale.
    ct = ckks.encrypt(
        ctx, ckks.encode_plaintext(ctx, codec, dec1_full, S0, top),
        pk, seed=SEED_REFRESH)
    log("refresh: re-encrypted at level %d" % ct.level)

    ct = enc_linear(ctx, codec, ct, W2p, b2p, n, bcount, rot3)
    log("block2: linear done (level %d)" % ct.level)
    ct = enc_gelu_poly(ctx, codec, ct, mono, gain, rlk)
    log("block2: activation done (level %d)" % ct.level)
    dec2_full = ckks.decrypt(ctx, codec, ct, sk)
    a2e = unpack_batch(dec2_full, n, bcount, mlp.dims[2])

    # Final layer, range-matched: the plaintext logit peak is known up
    # front, so pick the largest power-of-two mask scale that keeps
    # peak * ct.scale * sp inside the level-1 modulus with LIN3_MARGIN
    # headroom. Deterministic (fixed rule, plaintext peak, live scale).
    a1p, a2p, lgp = plain_intermediates(mlp, mono, Xsub)
    plain_peak = max(abs(v) for row in lgp for v in row)
    q1 = ctx.modulus(1)
    sp3 = 2.0 ** math.floor(math.log2(q1 / (plain_peak * ct.scale
                                           * LIN3_MARGIN)))
    sp3 = min(max(sp3, 8.0), float(ctx.primes[1].q))
    log("lin3: plaintext peak=%.3f scale=2^%.1f mask scale=2^%.0f" %
        (plain_peak, math.log2(ct.scale), math.log2(sp3)))
    ct = enc_linear(ctx, codec, ct, W3p, b3p, n, bcount, rot1, sp=sp3)
    log("logits: linear done (level %d)" % ct.level)
    lge = unpack_batch(ckks.decrypt(ctx, codec, ct, sk), n, bcount,
                       mlp.dims[-1])

    p1, e1, bits1 = _bits(a1p, a1e)
    p2, e2, bits2 = _bits(a2p, a2e)
    p3, e3, bits3 = _bits(lgp, lge)
    log("precision: act1 peak=%.4f err=%.3e bits=%.2f" % (p1, e1, bits1))
    log("precision: act2 peak=%.4f err=%.3e bits=%.2f" % (p2, e2, bits2))
    log("precision: logits peak=%.4f err=%.3e bits=%.2f" % (p3, e3, bits3))
    log("encrypted inference: %.1fs" % (time.time() - t_all))
    return {"a1e": a1e, "a2e": a2e, "lge": lge,
            "a1p": a1p, "a2p": a2p, "lgp": lgp,
            "lin3_sp": sp3, "lin3_margin": LIN3_MARGIN,
            "bits": {"act1": bits1, "act2": bits2, "logits": bits3},
            "peak": {"act1": p1, "act2": p2, "logits": p3},
            "err": {"act1": e1, "act2": e2, "logits": e3},
            "seconds": time.time() - t_all}


def subset_accuracy(logits: List[Vec], Y: List[int]) -> float:
    ok = sum(1 for lg, y in zip(logits, Y)
             if max(range(len(lg)), key=lambda i: lg[i]) == y)
    return ok / len(Y) if Y else 0.0


# ---------------------------------------------------------------------------
# 6. Artifacts + CLI.
# ---------------------------------------------------------------------------

def artifact_paths() -> Tuple[str, str]:
    here = os.path.dirname(os.path.abspath(__file__))
    return (os.path.join(here, "nn_weights.json"),
            os.path.join(here, "nn_results.json"))


def run_pipeline(n_per_class: int, epochs: int, enc_subset: int,
                 arch: List[int], verbose: bool = True) -> Dict[str, object]:
    """Train + evaluate + return the full report dict (no files written)."""
    t_all = time.time()
    _, mono = chebyshev_fit_gelu(CHEB_A, CHEB_B, CHEB_DEG)
    gain = activation_gain(mono)
    cerr = cheb_max_abs_error(mono, CHEB_A, CHEB_B, CHEB_GRID)

    pts, lab = gen_spiral(n_per_class, SEED_DATA)
    Xtr, Ytr, Xte, Yte = train_test_split(pts, lab, TEST_FRAC, SEED_DATA)
    mlp = MLP(arch, SEED_INIT)
    hist = train_mlp(mlp, mono, Xtr, Ytr, epochs, TRAIN_LR,
                     TRAIN_NOISE_SIGMA, SEED_NOISE, TRAIN_L2)
    train_acc = accuracy(mlp, mono, Xtr, Ytr)
    test_acc = accuracy(mlp, mono, Xte, Yte)

    Xsub, Ysub = Xte[:enc_subset], Yte[:enc_subset]
    assert len(Xsub) == enc_subset, "need >= enc_subset test samples"
    enc = encrypted_inference(mlp, mono, gain, Xsub, verbose)
    enc_acc = subset_accuracy(enc["lge"], Ysub)  # type: ignore[arg-type]
    plain_sub = subset_accuracy(enc["lgp"], Ysub)  # type: ignore[arg-type]

    if verbose:
        print("chebyshev: deg=%d interval=[%.1f, %.1f] maxerr=%.3e gain=2^%.0f"
              % (CHEB_DEG, CHEB_A, CHEB_B, cerr, math.log2(gain)), flush=True)
        print("train: loss %.4f -> %.4f, acc=%.4f (n=%d, %depochs, lr=%g, "
              "noise_sigma=%g, l2=%g)" % (hist[0], hist[-1], train_acc,
                                          len(Xtr), epochs, TRAIN_LR,
                                          TRAIN_NOISE_SIGMA, TRAIN_L2),
              flush=True)
        print("test: plaintext acc=%.4f (n=%d); subset plain=%.4f enc=%.4f "
              "(n=%d)" % (test_acc, len(Xte), plain_sub, enc_acc, enc_subset),
              flush=True)
    return {"arch": arch, "cheb_interval": [CHEB_A, CHEB_B],
            "cheb_degree": CHEB_DEG, "cheb_mono": mono, "gain": gain,
            "cheb_max_err": cerr, "cheb_grid": CHEB_GRID,
            "train": {"n": len(Xtr), "epochs": epochs, "lr": TRAIN_LR,
                      "noise_sigma": TRAIN_NOISE_SIGMA, "l2": TRAIN_L2,
                      "loss_first": hist[0],
                      "loss_last": hist[-1], "acc": train_acc},
            "test": {"n": len(Xte), "plain_acc": test_acc,
                     "subset_n": enc_subset, "subset_plain_acc": plain_sub,
                     "subset_enc_acc": enc_acc},
            "bits": enc["bits"], "peak": enc["peak"], "err": enc["err"],
            "lin3_sp": enc["lin3_sp"], "lin3_margin": enc["lin3_margin"],
            "enc_seconds": enc["seconds"],
            "seeds": {"data": SEED_DATA, "init": SEED_INIT,
                      "noise": SEED_NOISE, "key": SEED_KEY, "enc": SEED_ENC,
                      "rlk": SEED_RLK, "rot3": SEED_ROT3, "rot1": SEED_ROT1,
                      "refresh": SEED_REFRESH},
            "mlp": mlp, "Xsub": Xsub, "Ysub": Ysub,
            "lge": enc["lge"], "lgp": enc["lgp"],
            "total_seconds": time.time() - t_all}


def save_artifacts(rep: Dict[str, object]) -> Tuple[str, str]:
    """Write nn_weights.json + nn_results.json next to this file."""
    wpath, rpath = artifact_paths()
    mlp = rep["mlp"]
    assert isinstance(mlp, MLP)
    with open(wpath, "w") as f:
        json.dump({"arch": rep["arch"], "W": mlp.W, "b": mlp.b,
                   "cheb_interval": rep["cheb_interval"],
                   "cheb_degree": rep["cheb_degree"],
                   "cheb_mono": rep["cheb_mono"], "gain": rep["gain"],
                   "seeds": rep["seeds"]}, f)
    with open(rpath, "w") as f:
        json.dump(
            {"arch": rep["arch"], "cheb_interval": rep["cheb_interval"],
             "cheb_degree": rep["cheb_degree"],
             "cheb_mono": rep["cheb_mono"], "gain": rep["gain"],
             "cheb_max_err": rep["cheb_max_err"],
             "cheb_grid": rep["cheb_grid"],
             "train": rep["train"], "test": rep["test"],
             "per_layer_bits": rep["bits"], "per_layer_peak": rep["peak"],
             "per_layer_err": rep["err"],
             "lin3_sp": rep["lin3_sp"], "lin3_margin": rep["lin3_margin"],
             "enc_seconds": rep["enc_seconds"],
             "total_seconds": rep["total_seconds"],
             "seeds": rep["seeds"],
             "samples": [{"y": y,
                          "plain_logits": lgp, "enc_logits": lge}
                         for y, lgp, lge in
                         zip(rep["Ysub"], rep["lgp"], rep["lge"])][:8]}, f)
    return wpath, rpath


def selftest() -> int:
    failures: List[str] = []

    def check(name: str, cond: bool, detail: str) -> None:
        print(("PASS " if cond else "FAIL ") + name + " | " + detail,
              flush=True)
        if not cond:
            failures.append(name)

    # -- Stage 1: Chebyshev GELU fit quality + determinism.
    _, mono = chebyshev_fit_gelu()
    _, mono2 = chebyshev_fit_gelu()
    cerr = cheb_max_abs_error(mono)
    check("cheb-determinism", mono == mono2, "two fits bit-identical")
    check("cheb-degree", len(mono) == CHEB_DEG + 1,
          "monomial coeffs=%d" % len(mono))
    check("cheb-error", cerr < 0.15,
          "max abs err vs GELU on [%g,%g] grid=%d: %.3e (bound 0.15)"
          % (CHEB_A, CHEB_B, CHEB_GRID, cerr))
    print("cheb coeffs: " + str(["%.6g" % c for c in mono]), flush=True)

    # -- Stage 2: Halevi-Shoup matvec vs plaintext (small, direct level-1).
    ctx = ckks.RNSContext()
    codec = ckks.Codec()
    n, B = 4, 8
    rng = ckks.DetRNG(4242)
    Wt = [[(rng.uniform_float() * 2 - 1) for _ in range(n)] for _ in range(n)]
    bt = [(rng.uniform_float() * 2 - 1) * 0.5 for _ in range(n)]
    X = [[(rng.uniform_float() * 2 - 1) * 1.5 for _ in range(2)]
         for _ in range(B)]
    sk, pk = ckks.keygen(ctx, seed=4343)
    rk: Dict[int, Tuple[ckks.KeySwitchKey, int]] = {}
    for k in range(1, n):
        rk[k] = ckks.rotate_keygen(ctx, sk, k * B, 4400 + k, level=1)
    pt = ckks.encode_plaintext(ctx, codec, pack_batch(X, n, 2), S0, 1)
    ct = ckks.encrypt(ctx, pt, pk, seed=4545)
    got = unpack_batch(
        ckks.decrypt(ctx, codec,
                     enc_linear(ctx, codec, ct, Wt, bt, n, B, rk), sk),
        n, B, n)
    want = [[sum(Wt[i][j] * (X[b][j] if j < 2 else 0.0) for j in range(n))
             + bt[i] for i in range(n)] for b in range(B)]
    err = max(abs(g - w) for gr, wr in zip(got, want)
              for g, w in zip(gr, wr))
    check("matvec", err < 1e-3,
          "max slot err=%.3e (bound 1e-3), n=%d B=%d" % (err, n, B))

    # -- Stage 3: tiny train + tiny end-to-end encrypted eval.
    rep = run_pipeline(n_per_class=20, epochs=400, enc_subset=8,
                       arch=[2, 4, 4, 2], verbose=False)
    check("tiny-train", rep["train"]["acc"] >= 0.70,  # type: ignore[index]
          "train acc=%.4f (bound 0.70)" % rep["train"]["acc"])  # type: ignore[index]
    check("tiny-enc-acc", rep["test"]["subset_enc_acc"] >= 0.60,  # type: ignore[index]
          "enc acc=%.4f plain=%.4f (bound 0.60)"  # type: ignore[index]
          % (rep["test"]["subset_enc_acc"],  # type: ignore[index]
             rep["test"]["subset_plain_acc"]))  # type: ignore[index]
    bits = rep["bits"]
    assert isinstance(bits, dict)
    check("tiny-bits", all(float(bits[k]) > 6.0 for k in ("act1", "act2", "logits")),
          "bits=%s (bound >6)" % {k: round(float(bits[k]), 2) for k in bits})

    # -- Stage 4: determinism (same seed -> identical first weight).
    mlp_a = MLP([2, 4, 4, 2], SEED_INIT)
    mlp_b = MLP([2, 4, 4, 2], SEED_INIT)
    check("init-determinism", mlp_a.W[0][0][0] == mlp_b.W[0][0][0],
          "w000=%.6g bit-identical" % mlp_a.W[0][0][0])

    print("selftest: %s" % ("ALL PASS" if not failures
                            else "FAILURES: " + ",".join(failures)),
          flush=True)
    return 1 if failures else 0


def train() -> int:
    rep = run_pipeline(TRAIN_N_PER_CLASS, TRAIN_EPOCHS, ENC_SUBSET, ARCH,
                       verbose=True)
    wpath, rpath = save_artifacts(rep)
    print("wrote %s" % wpath, flush=True)
    print("wrote %s" % rpath, flush=True)
    ok = (rep["test"]["plain_acc"] >= 0.80  # type: ignore[index]
          and rep["test"]["subset_enc_acc"] >= 0.70)  # type: ignore[index]
    print("train: %s (plain=%.4f enc=%.4f)"  # type: ignore[index]
          % ("PASS" if ok else "BELOW BAR",
             rep["test"]["plain_acc"],  # type: ignore[index]
             rep["test"]["subset_enc_acc"]), flush=True)  # type: ignore[index]
    return 0 if ok else 1


def main(argv: List[str]) -> int:
    if len(argv) == 2 and argv[1] == "selftest":
        return selftest()
    if len(argv) == 2 and argv[1] == "train":
        return train()
    print("usage: python3 nn.py [selftest|train]", flush=True)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
