---
name: rns-ckks-fhe
description: Implements, verifies, and explains the HRVSTFHE RNS-CKKS homomorphic encryption engine (RNS/NTT/CRT codec, key-switching, rotations, non-interactive bootstrapping) plus its encrypted 8x8-digits MLP pipeline in nn.py. Use when editing or running ckks.py or nn.py, running selftest/bench/eval-digits10 gates, checking fast (NumPy/Numba) vs CKKS_NO_FAST=1 pure-Python parity, reasoning about CKKS parameter chains, scales, noise, or multiplicative level budgets, or syncing the skill copies with the root project.
---

# RNS-CKKS FHE (HRVSTFHE)

Stdlib-only (+ optional NumPy/Numba acceleration) RNS-CKKS engine
with an encrypted neural-network demo. Root project files are the
source of truth; this skill mirrors them for portable use.

## Layout

- `scripts/ckks.py` — core engine. CLI: `selftest`, `bench`,
  `eval-digits10 [N]`.
- `scripts/nn.py` — noise-aware MLP (64->8->8->10), degree-4
  Chebyshev GELU, encrypted inference. CLI: `selftest`, `train`,
  `eval-digits10 [N]`. Loads `nn_weights.json` (in `scripts/`) for
  eval; `train` regenerates weights/results next to `nn.py`.
- `scripts/sync_skill.py` — guarded root <-> skill sync (below).
- `references/MATH.md` — full math handbook (params, RNS/CRT/NTT,
  noise growth, bootstrapping, security). Read the relevant
  chapter before changing constants; verify every number against
  `ckks.py`/`nn.py` first.
- `references/architecture.md` — module map, chain table, slot
  packing, preprocessing, precision budgets, known limitations.
- `assets/digits10.json` — vendored digits (300 train / 100 test,
  both labeled; copy next to `nn.py` when running standalone).

## Commands (run in the directory holding ckks.py + nn.py)

```bash
python3 ckks.py selftest                 # fast path, ALL PASS required
CKKS_NO_FAST=1 python3 ckks.py selftest  # pure-Python reference path
python3 ckks.py bench                    # per-op timings (slow; full-N)
python3 ckks.py eval-digits10            # plain vs encrypted digits eval
python3 nn.py selftest                   # tiny deterministic NN checks
python3 nn.py train                      # retrain + rewrite weights/results (~3-4 min)
```

`eval-digits10 [N]`: plaintext accuracy on the full labeled test
split plus encrypted inference on N evenly spaced test samples
(default 8; spacing matters, the split is class-ordered). Prints
subset accuracies, prediction agreement, max/mean logit error
(absolute + peak-relative), levels consumed/remaining, and a
keygen/encrypt+bootstrap/eval/decrypt timing breakdown. Pass =
agreement 1.0 and peak-relative logit error < 1e-2. Needs
`nn_weights.json` + `digits10.json` beside `nn.py`; never retrains
and never passes debug seeds (production CSPRNG entropy, so exact
seconds/errors vary per run).

## Verification rules (never violate)

- Both paths must pass: fast and `CKKS_NO_FAST=1` execute the same
  real math; parity stages assert bit-identical NTT/multiply and
  limb-identical multiply/rotate. Never stub or skip the pure path.
- Never delete/loosen existing selftest assertions or bounds to
  make a run green. Fix the root cause.
- RNG: explicit seeds raise unless `debug_deterministic=True`
  (which then requires a seed). Deterministic mode is test-only —
  never for security claims or benchmarks.
- Ground docs in code: parameter/noise/scale numbers in MATH.md or
  architecture.md must be read from `ckks.py`/`nn.py`.
- Commit small verified milestones; keep a timestamped backup
  outside the edit flow before large changes.

## Key facts (verify in code before relying on them)

- `DEFAULT_CHAIN`: N=32768, 18 data limbs (60 + 44x17) + 60-bit
  special, log2(QP)=868 <= 881 (HE.org Table-1, 128-bit, ternary),
  scale 2^40, relin base 2^32, sigma 3.2, L=17 levels.
- Toy chains (`legacy-toy`, `bootstrap-demo`, `nn-toy64/128`,
  `nn-toy128-L7`, `nn-boot128`) are not 128-bit secure.
  `nn-boot128`: N=128, 40 + 60x23, L=23; bootstrap consumes
  BOOT_D=16, pipeline 7 -> 0.
- Packing: feature-major, slot `j*B+b` = feature j of sample b,
  `B = slots // n` (n = padded square width; B=1 at n=128).
- Known limits: full-N inference blocked on key storage (needs
  NumPy-backed keys + hybrid key-switching); encrypted 8-sample
  inference ~3 min, bootstrap-dominated.

## Syncing root <-> skill

```bash
python3 scripts/sync_skill.py --dry-run   # show drift, copy nothing
python3 scripts/sync_skill.py --verify    # drift + fast selftest in scripts/
python3 scripts/sync_skill.py             # root -> skill, selftest-gated
python3 scripts/sync_skill.py --from-skill  # skill -> root (same guards)
```

Sync refuses to overwrite a destination newer than its source
unless `--force`, and aborts unless the source tree passes
`ckks.py selftest` (skip with `--skip-test` only deliberately).
