#!/usr/bin/env python3
"""HRVSTFHE.selftest -- adversarial verification (Stage 4, skeptic).

Deterministic, seeded, standard library only (``ckks`` core). Re-derives
nothing: it attacks the implementation from the outside and prints every
measured number next to the bound it is tested against.

What it proves:
  (a) decryption correctness: fresh encrypt/decrypt matches the plaintext
      within the stated 1e-6-per-slot bound;
  (b) measured noise growth across successive ciphertext-ciphertext
      multiplications (each followed by rescale) stays under an explicit
      theoretical bound derived from the Stage-1 stated per-op budgets;
  (c) the failure threshold: the chain (L=3 rescalings, ~60-bit limbs,
      fresh scale D=2^50) stops yielding usable decryptions at depth 3,
      and a 4th multiply+rescale is structurally refused.

Theoretical bound used in (b). Let M = max slot magnitude, Ef = 1e-6 the
stated fresh-decrypt budget, Em = 1e-3 the stated per-mult (+relinearize +
rescale) budget. For y_{k+1} = rescale(y_k (*) fresh(m)) the textbook
recurrence is  E_{k+1} = M*E_k + |y_k|*Ef + Em  with |y_k| <= M^{k+1}:
each product contributes the amplified error of both inputs plus one
fresh step budget. E_0 = Ef. With M = 0.5 this converges, so the bound is
tight, not vacuous (depth 2 passes with only ~1.6x margin).

Why depth 3 must break (diagnosis, not excuse): rescale divides the scale
by q_last ~= 2^60 while the product only squares it, so the output scale
walks 2^50 -> 2^40 -> 2^20 -> 2^-20. A sub-1.0 output scale amplifies
every coefficient-level rounding/key-switch residue by 1/scale ~= 2^20,
which no bound of the form above can cover. Depth 4 then has no limb
left to drop: ``rescale`` at level 0 raises AssertionError.

Usage:
  python3 selftest.py            # full adversarial check, exit 0 iff green
"""

from __future__ import annotations

import math
import sys
import time
from typing import List

import ckks

# ---------------------------------------------------------------------------
# Fixed parameters (all part of the report; nothing random, nothing hidden).
# ---------------------------------------------------------------------------

SEED_KEY: int = 1001
SEED_FRESH: int = 2002
SEED_FRESH_K: int = 3000   # fresh operand at chain step k uses SEED_FRESH_K + k
SEED_RLK_L: int = 4000     # relin key at level l uses SEED_RLK_L + l
SEED_DET: int = 7777       # determinism probe seed

BOUND_FRESH: float = 1e-6  # stated fresh enc/dec budget (Stage 1: enc-dec)
BOUND_MULT: float = 1e-3   # stated per mult+relin+rescale budget (Stage 1)
BOUND_BREAK: float = 1.0   # an error above this on |m|<=0.5 data is garbage


def _message(nslots: int) -> List[complex]:
    """Small-magnitude deterministic slot vector, M = 0.5 exactly."""
    return [complex(0.5 * ((i % 4) - 1.5) / 1.5, 0.0)
            for i in range(nslots)]


def _max_abs_err(got: List[complex], want: List[complex]) -> float:
    return max(abs(g - w) for g, w in zip(got, want))


def _fresh(ctx: ckks.RNSContext, pk: ckks.PublicKey,
           codec: ckks.Codec, msg: List[complex],
           scale: float, level: int, seed: int) -> ckks.Ciphertext:
    pt = ckks.encode_plaintext(ctx, codec, msg, scale, level)
    return ckks.encrypt(ctx, pt, pk, seed=seed, debug_deterministic=True)


def main() -> int:
    failures: List[str] = []
    t_all: float = time.time()

    def check(name: str, cond: bool, detail: str) -> None:
        print(("PASS " if cond else "FAIL ") + name + " | " + detail,
              flush=True)
        if not cond:
            failures.append(name)

    # Phase-1 parameter gate: the default chain must verify (128-bit).
    rep = ckks.verify_chain(ckks.DEFAULT_CHAIN,
                            list(ckks.DEFAULT_DATA_PRIMES),
                            ckks.DEFAULT_SPECIAL_PRIME)
    print("phase1 chain: n=%d limbs=%s special=%d-bit log2Q=%.4f "
          "log2QP=%.4f he128-bound=%.0f margin=%.2f qsieve-bound=%.0f" % (
              ckks.DEFAULT_CHAIN.n,
              [b for b in ckks.DEFAULT_CHAIN.data_bits],
              ckks.DEFAULT_CHAIN.special_bits, rep["log2_Q"],
              rep["log2_QP"], rep["he_bound"], rep["margin"],
              rep["qsieve_bound"]), flush=True)
    check("phase1-params", rep["log2_QP"] <= rep["he_bound"]
          and rep["margin"] > 0 and rep["levels"] == 17.0,
          "log2QP=%.4f <= 881, levels=%.0f" % (rep["log2_QP"],
                                              rep["levels"]))
    check("phase1-qsieve-advisory", rep["log2_QP"] > rep["qsieve_bound"],
          "log2QP=%.4f exceeds conservative qsieve 827 by %.2f bits "
          "(documented; Task criterion is Table-1 <= 881)"
          % (rep["log2_QP"], rep["log2_QP"] - rep["qsieve_bound"]))

    # Adversarial stages run on the legacy toy chain (fast, deterministic).
    lchain = ckks.LEGACY_CHAIN
    lscale: float = float(1 << lchain.scale_bits)
    ctx: ckks.RNSContext = ckks.RNSContext(chain=lchain)
    codec: ckks.Codec = ckks.Codec(ctx.n)
    legacy_rep = ckks.verify_chain(lchain, ctx.data_primes, None)
    check("legacy-toy-margin", legacy_rep["margin"] < 0,
          "legacy log2Q=%.1f >> bound 27: toy only, margin=%.1f"
          % (legacy_rep["log2_Q"], legacy_rep["margin"]))

    msg = _message(codec.slots)
    m_abs: float = max(abs(x) for x in msg)
    print("message M=max|slot|=%.17g, slots=%d" % (m_abs, len(msg)),
          flush=True)
    check("message-magnitude", m_abs == 0.5, "M=%.17g" % m_abs)

    top: int = ctx.nprimes - 1
    print("modulus bits: %d (chain levels L=%d), limbs=%s"
          % (ctx.Qs[top].bit_length(), top,
             [p.q.bit_length() for p in ctx.primes]), flush=True)
    print("fresh scale D=2^%d, q_last~=2^%.1f" % (
        int(math.log2(lscale)),
        math.log2(ctx.primes[top].q)), flush=True)

    sk, pk = ckks.keygen(ctx, seed=SEED_KEY, debug_deterministic=True)

    # -- (a) decryption correctness with explicit error bound. -------------
    ct0 = _fresh(ctx, pk, codec, msg, lscale, top, SEED_FRESH)
    err0 = _max_abs_err(ckks.decrypt(ctx, codec, ct0, sk), msg)
    check("fresh-decrypt", err0 < BOUND_FRESH,
          "max slot err=%.3e (bound %.0e)" % (err0, BOUND_FRESH))

    # -- determinism: same seed -> bit-identical ciphertext limbs. ---------
    ct0b = _fresh(ctx, pk, codec, msg, lscale, top, SEED_FRESH)
    check("determinism",
          ct0b.c0 == ct0.c0 and ct0b.c1 == ct0.c1,
          "re-encrypt with seed=%d bit-identical" % SEED_FRESH)
    ct0c = _fresh(ctx, pk, codec, msg, lscale, top, SEED_DET)
    check("determinism-differs",
          ct0c.c0 != ct0.c0 or ct0c.c1 != ct0.c1,
          "different seed=%d gives different limbs" % SEED_DET)

    # -- (a2) CSPRNG production behavior: fresh draws differ; the seed
    # gate refuses test-only seeds outside debug_deterministic mode. --
    pt_live = ckks.encode_plaintext(ctx, codec, msg, lscale, top)
    ca = ckks.encrypt(ctx, pt_live, pk)
    cb = ckks.encrypt(ctx, pt_live, pk)
    check("csprng-live-differs",
          ca.c0 != cb.c0 or ca.c1 != cb.c1,
          "two production encrypts differ (fresh entropy)")
    gate_seed = False
    try:
        ckks.keygen(ctx, seed=5)
    except ValueError:
        gate_seed = True
    check("seed-gate", gate_seed,
          "seed without debug_deterministic=True raises ValueError")
    gate_noseed = False
    try:
        ckks.keygen(ctx, debug_deterministic=True)
    except ValueError:
        gate_noseed = True
    check("seed-required", gate_noseed,
          "debug_deterministic=True without seed raises ValueError")

    # -- (b)+(c) chained mults vs the theoretical recurrence. --------------
    rlk = {l: ckks.relin_keygen(ctx, sk, seed=SEED_RLK_L + l, level=l,
                                debug_deterministic=True)
           for l in range(top + 1)}
    theory: float = BOUND_FRESH  # E_0
    y: ckks.Ciphertext = ct0
    mpow: List[complex] = list(msg)  # y currently ~= m^1
    measured = {}
    for depth in (1, 2, 3):
        mpow = [a * b for a, b in zip(mpow, msg)]  # y will ~= m^(depth+1)
        f = _fresh(ctx, pk, codec, msg, y.scale, y.level,
                   SEED_FRESH_K + depth)
        y = ckks.rescale(ctx, ckks.multiply(ctx, y, f, rlk[y.level]))
        theory = (m_abs * theory
                  + (m_abs ** (depth + 1)) * BOUND_FRESH
                  + BOUND_MULT)
        dec = ckks.decrypt(ctx, codec, y, sk)
        err = _max_abs_err(dec, mpow)
        measured[depth] = err
        print("depth=%d level=%d scale=2^%.2f meas=%.3e theory=%.3e"
              % (depth, y.level, math.log2(y.scale), err, theory),
              flush=True)
        if depth <= 2:
            check("depth%d-within-theory" % depth, err < theory,
                  "meas=%.3e theory=%.3e margin=%.2fx"
                  % (err, theory, theory / err if err > 0 else float("inf")))
        else:
            check("depth3-breaks", err > theory,
                  "meas=%.3e exceeds theory=%.3e by %.1fx "
                  "(scale 2^%.2f < 1 amplifies residues by 1/scale=%.2e)"
                  % (err, theory, err / theory, math.log2(y.scale),
                     1.0 / y.scale))

    # -- (c) structural refusal: no limb left for a 4th rescale. -----------
    assert y.level == 0, "chain should be exhausted, level=%d" % y.level
    try:
        ckks.rescale(ctx, y)
        check("rescale-at-level0-refused", False,
              "rescale at level 0 succeeded (chain guard missing!)")
    except AssertionError as exc:
        check("rescale-at-level0-refused", True,
              "AssertionError: %s" % exc)

    # -- (c) informational: a 4th multiply still decrypts to garbage. ------
    rlk0 = ckks.relin_keygen(ctx, sk, seed=SEED_RLK_L + 100, level=0,
                             debug_deterministic=True)
    f4 = _fresh(ctx, pk, codec, msg, y.scale, 0, SEED_FRESH_K + 4)
    y4 = ckks.multiply(ctx, y, f4, rlk0)  # no rescale possible
    mpow5 = [a * b for a, b in zip(mpow, msg)]
    err4 = _max_abs_err(ckks.decrypt(ctx, codec, y4, sk), mpow5)
    print("depth=4 (no rescale) level=%d scale=2^%.2f meas=%.3e"
          % (y4.level, math.log2(y4.scale), err4), flush=True)
    check("depth4-unusable", err4 > BOUND_BREAK,
          "meas=%.3e (garbage threshold %.0e; true |m^5|<=%.3f)"
          % (err4, BOUND_BREAK, m_abs ** 5))

    print("selftest: %s in %.1fs"
          % ("ALL PASS" if not failures else
             "FAILURES: " + ",".join(failures), time.time() - t_all),
          flush=True)
    print("stated findings: fresh decrypt < %.0e; depth-1/2 mults within "
          "M-recurrence theory (%.0e/%.0e budgets); decryption FAILS at "
          "depth 3 (chain L=3 exhausted, output scale < 1); depth 4 "
          "structurally refused." % (BOUND_FRESH, BOUND_FRESH, BOUND_MULT),
          flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
