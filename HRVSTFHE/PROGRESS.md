# PROGRESS.md — HRVSTFHE multi-phase workflow log

Project: `/Users/satvik/HrvstCollection/HRVSTFHE` (git repo root is the
parent `HrvstCollection`). Baseline commit before this workflow:
`61929c4d` ("HRVSTFHE production upgrade: 128-bit params, CSPRNG,
bootstrapping, digits benchmark") — `ckks.py`, `nn.py`, `MATH.md`,
`digits10.json`, `nn_weights.json`, `nn_results.json` already existed
and were committed, so no new baseline commit was needed.
Timestamped backup (outside edit flow, intentionally uncommitted):
`../backup_ckks_20261217_184931/` (`ckks.py`, `digits10.json`,
`nn.py`, `MATH.md`).

## Phase 0 — Baseline inspection (completed)

- Chains in `ckks.py`: `DEFAULT_CHAIN` (N=32768, 60+44×17 + 60 special,
  L=17, scale 2^40, base 2^32, σ=3.2, log2(QP)=868.0 ≤ 881), `LEGACY_CHAIN`
  (N=1024, L=3), `BOOTSTRAP_CHAIN` (N=64, 40+60×21, L=21, BOOT_D=16),
  `NN64_CHAIN`/`NN128_CHAIN` (L=6), `NN128_L7_CHAIN` (L=7),
  `NN128_BOOT_CHAIN` (N=128, 40+60×23, L=23, bootstrap 0→7).
  Globals: `SLOTS=16384`, `PRIME_BITS=60`, `MID_BITS=44`,
  `SPECIAL_BITS=60`, `SCALE_BITS=40`, `RELIN_BASE=2^32`,
  `NOISE_SIGMA=3.2`, `BOOT_R=7`, `BOOT_DEG=7`, `BOOT_D=16`.
- Paths: fast (NumPy/Numba, `USE_FAST`) vs pure-Python reference
  (`CKKS_NO_FAST=1`); parity asserted inside `selftest`
  (`fast-ntt-matches-ref` bit-identical, `accel-*-limbs`). Pure path
  skips full-N/bootstrap-circuit stages with explicit
  `accelerator off; skip` messages (pre-existing documented behavior).
- RNG gate: `ckks._rng_for` — explicit seed without
  `debug_deterministic=True` raises `ValueError` (asserted by
  `seed-gate` stage).
- CLI before: `ckks.py [selftest|bench]`, `nn.py [selftest|train]`.
- `digits10.json`: keys `source, note, prep, train_X_raw (300×64),
  train_y (300), test_X_raw (100×64), test_y (100, labeled), mean, std`.
  Pixel range 0–16 both splits; 30 train + 10 test per class; test
  split is class-ordered (first 10 labels all 0). No zero-variance pixels.

## Phase 1 — nn.py pipeline + eval-digits10 (completed)

`nn.py`/`MATH.md` pipeline already existed and passed `nn.py selftest`
(tiny logit err 1.885e-04 < 1e-2). Added in this workflow:

- `nn.eval_digits10(subset=8)` + `eval_digits10_main` and
  `ckks.eval_digits10` delegation (`python3 ckks.py eval-digits10 [N]`,
  also `python3 nn.py eval-digits10 [N]`). Loads saved
  `nn_weights.json` (never retrains), plaintext accuracy on the full
  labeled test split, encrypted inference (`nn-boot128` + in-run
  bootstrap, production CSPRNG) on evenly spaced subset indices.
- Timing accumulators in `nn.encrypted_inference` (additive only):
  returns `timing = {keygen, encrypt (incl. bootstrap circuit), eval,
  decrypt}`; eval prints the breakdown.
- Fixed level accounting from run logs: pipeline 7→0 (consumed 7,
  final 0, remaining 0); corrected stale "7 → 1" doc phrases in
  `nn.py`/`MATH.md` to match code/logs.
- Pass criterion (new command only; no existing assertion loosened):
  agreement == 1.0 and peak-relative logit error < 1e-2. Absolute
  errors always printed. Rationale: `train()`'s absolute 1e-2 bound
  was calibrated on the class-0 prefix subset (|logits| ≤ ~9);
  cross-class evenly spaced samples reach |logits| ≈ 109 (degree-4
  GELU extrapolation outside [-4, 4]) at the same ~1e-3 relative
  precision.

Observed eval runs (production entropy; seconds/errors vary per run):
run 1 — plain 0.8300, subset plain/enc 0.7500/0.7500, agreement 1.0,
logit max 1.367e-01 mean 8.897e-03 peak 109.340 rel 1.25e-03, timing
keygen 33.6s encrypt+bootstrap 119.9s eval 12.4s decrypt 0.1s total
166.1s. Run 2 (Phase 4 gate) — see Phase 4 below.

## Phase 2 — Hardening & MATH.md (completed)

- Parity re-verified: both selftest paths PASS (below); fast/ref
  stages bit-identical. No key-switch/Codec optimization made:
  no safe trivial win without risking precision/tests (documented
  next step remains NumPy-backed key storage + hybrid key-switching).
- `MATH.md`: all constants cross-checked programmatically against
  `ckks.py`/`nn.py` (chains, log2(QP)=868.0000, BOOT_D=16, TRAIN_S0
  2^34, GAIN 2^19, results values). Added Chapter 22 (eval-digits10,
  observed run numbers labeled as one run).
- `architecture.md` (new, root): module layout, chain table, slot
  packing (feature-major, slot j*B+b, B=slots//n, B=1 at n=128),
  preprocessing (train mean/std standardization), precision budgets,
  known limitations.

## Phase 3 — Claude Code skill (completed)

`.claude/skills/rns-ckks-fhe/` (root files untouched in place):
`SKILL.md` (93 lines, frontmatter `name: rns-ckks-fhe` + third-person
description; commands, both-path verification, RNG rules, sync docs),
`scripts/{ckks.py, nn.py, nn_weights.json, sync_skill.py}`,
`references/{MATH.md, architecture.md}`, `assets/digits10.json`.
`sync_skill.py`: root<->skill sync gated on source `selftest`,
refuses destinations newer than source without `--force`;
`--dry-run` and `--verify` modes tested (dry-run: all `same`;
verify: skill selftest ALL PASS 29.1s; `cmp` MATCH on all 6 files).

## Phase 4 — Final verification (exact outputs, this machine)

Commits: Phase 1+2 `f7ecde06`, Phase 3 `8ab55407`, Phase 4 = this file.

1. `python3 ckks.py selftest` → `selftest: ALL PASS in 27.8s`
   (bounds: enc/dec/add 1e-6, mult+rescale 1e-3, depth-2 1e-2,
   rotation 1e-6, bootstrap 1e-2, observed bootstrap 4.510e-03).
2. `CKKS_NO_FAST=1 python3 ckks.py selftest` → `selftest: ALL PASS in 10.6s`
   (full-N/bootstrap-circuit stages `accelerator off; skip` as designed;
   all parity stages run real math).
3. `python3 ckks.py bench` → `bench: done in 14.7s`, USE_FAST=True.
   Highlights: legacy keygen 0.0092s/op, encrypt 0.0179s, keyswitch
   0.0369s, rotate 0.0197s, nn64 tiny-inference 1.6004s; fullN NTT
   roundtrip 0.0629s, poly_mul 0.0914s, codec 0.3239s,
   keygen+enc+dec 5.5791s (err 5.582e-07), relin-keygen(L1) 1.3134s,
   keyswitch(multiply,L1) 0.5736s, rotate(L1) 0.2033s.
4. `python3 ckks.py eval-digits10` → PASS:
   `plain_acc=0.8300 (n=100)`, subset indices
   `[0, 14, 28, 42, 57, 71, 85, 99]` labels `[0, 1, 2, 4, 5, 7, 8, 9]`,
   subset plain 0.7500 enc 0.7500 agreement 1.0000,
   logit err max 1.879e-01 mean 1.223e-02 peak 109.340 rel 1.718e-03,
   levels `top=23 bootstrap 0->7 (consumed 16) pipeline base=7
   consumed=7 final=0 remaining=0`,
   timing `keygen=34.2s encrypt+bootstrap=122.6s eval=12.8s
   decrypt=0.1s encrypted_total=169.7s`.
   Per-layer: act1 peak 8.5457 err 4.760e-03, act2 peak 102.7546 err
   1.894e-01, logits peak 109.3400 err 1.879e-01, bootstrap refresh
   max err 3.739e-04.

Integrity check: `git diff 61929c4d` touches no selftest assertion,
bound, or seed gate (only additive CLI/timing/doc changes; deletions
are usage strings, one unpack line restructured for timing, and the
"7 -> 1" doc fixes).

## Caveats / next steps

- Absolute logit error > 1e-2 cross-class (peak ~109) despite 1.0
  agreement; relative error ~1.7e-3. Improving activation range
  handling (clipping / wider-interval fit) is future work.
- Encrypted inference ~170 s / 8 samples (bootstrap-dominated);
  <1 s target not met. Full-N inference still blocked on key storage.
- Eval uses production CSPRNG entropy: exact errors/timings vary
  run to run (two runs observed; agreement/accuracy stable).
- Toy chains are not 128-bit secure; only `DEFAULT_CHAIN` carries
  the Table-1 claim (qsieve advisory exceeded, documented).
