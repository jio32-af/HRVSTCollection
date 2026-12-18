# HRVSTFHE architecture & precision reference

Code-grounded map of the root project (`ckks.py`, `nn.py`,
`digits10.json`). Every constant below was read from the sources;
`MATH.md` (Chapters 1–22) is the full mathematical treatment.

## Module layout

| File | Role |
|---|---|
| `ckks.py` | RNS-CKKS core: `ChainParams` sets, `RNSContext`, `Codec`, keygen/encrypt/decrypt, `add`/`add_plain`/`multiply`/`relinearize`/`rescale`, Galois `rotate`/`conjugate` key-switching, `bootstrap` (`modraise`, `coeffs_to_slots`, EvalMod, `slots_to_coeffs`). CLI: `selftest`, `bench`, `eval-digits10`. |
| `nn.py` | Noise-aware MLP (arch `[64, 8, 8, 10]`), degree-4 Chebyshev GELU on `[-4, 4]`, feature-major slot packing, encrypted inference with optional in-run bootstrap. CLI: `selftest`, `train`, `eval-digits10 [N]`. |
| `digits10.json` | Vendored 8×8 digits: `train_X_raw` 300×64, `train_y` 300, `test_X_raw` 100×64, `test_y` 100 (labeled), stored train `mean`/`std` (64 each). Raw pixels 0–16. |
| `nn_weights.json` / `nn_results.json` | Saved trained weights + last `train()` report (produced by `nn.py train`; `eval-digits10` loads the weights, never retrains). |
| `selftest.py`, `index.html` | Standalone checks / visualizer (not part of the CLI gates). |

## Parameter chains (`ckks.ChainParams`, read from `ckks.py`)

| Chain (`name`) | N | data limbs (bits) | L | scale | relin base | σ | 128-bit? |
|---|---|---|---|---|---|---|---|
| `DEFAULT_CHAIN` (`phase1-128bit`) | 32768 | 60 + 44×17 (+60 special) | 17 | 2^40 | 2^32 | 3.2 | Yes: log2(Q·P)=868.0 ≤ 881 (HE.org Table-1 sieve bound for N=32768; qsieve advisory bound 827 exceeded by 41, documented) |
| `LEGACY_CHAIN` (`legacy-toy`) | 1024 | 60×4 | 3 | 2^50 | 2^10 | 3.2 | No (toy) |
| `BOOTSTRAP_CHAIN` (`bootstrap-demo`) | 64 | 40 + 60×21 | 21 | 2^30 | 2^8 | 3.2 | No (toy) |
| `NN64_CHAIN` (`nn-toy64`) | 64 | 60×7 | 6 | 2^36 | 2^8 | 3.2 | No (toy) |
| `NN128_CHAIN` (`nn-toy128`) | 128 | 60×7 | 6 | 2^36 | 2^8 | 3.2 | No (toy) |
| `NN128_L7_CHAIN` (`nn-toy128-L7`) | 128 | 60×8 | 7 | 2^36 | 2^8 | 3.2 | No (toy) |
| `NN128_BOOT_CHAIN` (`nn-boot128`) | 128 | 40 + 60×23 | 23 | 2^30 | 2^8 | 3.2 | No (toy) |

Globals in `ckks.py`: `N=32768`, `SLOTS=16384`, `NPRIMES=18`,
`LEVELS=17`, `PRIME_BITS=60`, `MID_BITS=44`, `SPECIAL_BITS=60`,
`SCALE_BITS=40` (`DEFAULT_SCALE=2^40`), `RELIN_BASE=2^32`,
`NOISE_SIGMA=3.2`, `BOOT_D=16` (`1 + 7 Taylor-Horner + BOOT_R=7
double-angle + 1`), `BOOT_DEG=7`.

## Fast vs pure-Python paths

`USE_FAST` is on when NumPy+Numba import and `CKKS_NO_FAST != "1"`
(`ckks.py` header). The accelerated NTT/CRT/codec/key-switch limbs
must match the pure-Python reference bit-for-bit where the math is
exact (`fast-ntt-matches-ref`, `fast-mul-matches-ref`,
`accel-mult-limbs`, `accel-rotate-limbs` in `selftest`); codec
encode may differ by ≤1 ULP at `.5` rounding boundaries (asserted).
With `CKKS_NO_FAST=1` the full-N spot checks and the bootstrap
circuit stages report `accelerator off; skip` (existing documented
behavior); all other stages run identical real math.

## RNG / security invariant

`ckks._rng_for(seed, debug_deterministic)`: explicit seeds raise
`ValueError` unless `debug_deterministic=True` is passed (and that
flag requires a seed). Production keygen/encrypt/key-switch use a
ChaCha20-DRBG CSPRNG seeded from OS entropy (`CSPRNG`); `DetRNG`
(SplitMix64) is test-only. Never use deterministic mode for
security claims or benchmarks — `eval-digits10` runs production
mode (`debug_deterministic=False`), so its timings/errors vary
run to run; accuracy/agreement are the stable quantities.

## digits10 preprocessing & slot packing

- Preprocessing (`nn.load_digits10`): standardize each pixel with
  the stored train mean/std: `(v - mean[j]) / std[j]` (zero-variance
  pixels → 0.0; none occur in the vendored file). Raw range 0–16
  becomes roughly `[-2, 4]` standardized values; hidden
  pre-activations are trained (noise-aware, σ=0.01 injected) to stay
  mostly inside the Chebyshev fit interval `[-4, 4]`.
- Packing (`nn.pack_batch`): feature-major SIMD (Halevi–Shoup
  diagonals). Weights are padded to a square `n×n` (`n=128` for the
  demo arch on `nn-boot128`, `codec.slots=64` → batch `B=1` per
  chunk); slot `j*B+b` holds feature `j` of sample `b`. A linear
  layer is `sum_k mask_k .* rot(ct, k*B)` via `rotate_keygen`/
  `rotate`; `unpack_batch` inverts the layout. `B = slots // n`
  samples per ciphertext; chunks share one key set.
- Level flow (`nn-boot128`, bootstrap in-run): encrypt level 0 at
  scale `2^34` (`TRAIN_S0`; chain scale `2^30`, `TRAIN_GAIN=2^19`
  pins `S0^4·G`) → bootstrap 0→7 (consumes `BOOT_D=16` of top 23)
  → lin1 7→6, act1 6→5, lin2 5→4, normalize 4→3, act2 3→2,
  pre-lin3 normalize 2→1, lin3 1→0, decrypt. Final level 0,
  remaining 0.

## Precision budgets (asserted in `ckks.py selftest`)

Per-slot bounds printed by `selftest`: encrypt/decrypt and add
≤ 1e-6; multiply+rescale ≤ 1e-3; depth-2 multiply ≤ 1e-2; rotation
≤ 1e-6 (observed ~1e-7); bootstrap ≤ 1e-2 (observed ~4.5e-3 on the
demo chain). Codec roundtrip ≤ 1e-9 (observed ~9e-11 legacy,
~1.2e-8 full-N vs 5e-8 bound).

NN level (`nn.py`): measured per-layer errors vs plaintext —
training-subset run (class-0 prefix, `nn_results.json`): act1
1.30e-3, act2 1.40e-3, logits 2.63e-3 at peaks (3.94, 3.94, 9.06),
≈11.5–11.7 bits of precision. `eval-digits10` (evenly spaced,
cross-class): act1 4.09e-3, act2/logits ≈1.4e-1 absolute at peaks
≈103/109 (degree-4 extrapolation outside [-4, 4]), peak-relative
≈1.25e-3, agreement 1.0. `train()` gates: plain ≥ 0.80, encrypted
subset ≥ 0.70, absolute logit err < 1e-2 (on its prefix subset).

## Known limitations (documented in code, not hidden)

- Full-N (`N=32768`) encrypted *inference* does not fit plain-list
  key storage (key-switching keys at `RELIN_BASE=2^32` are huge);
  the 128-bit chain is exercised by selftest probes, inference runs
  on toy `nn-boot128`. Next step per `MATH.md`: NumPy-backed key
  storage + hybrid (RNS-decomposition) key-switching.
- Encrypted inference latency ~166–209 s for 8 samples
  (bootstrap-dominated); the <1 s target in the original brief is
  explicitly not met.
- Toy chains are far from 128-bit secure; only `DEFAULT_CHAIN`
  claims Table-1 128-bit parameters, and even there the conservative
  qsieve bound is exceeded (documented in `ckks.py`/`MATH.md` Ch. 18).
