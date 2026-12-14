# HRVSTFHE — MATH.md: the teach-everything handbook

A ground-up explanation of **all** the mathematics and **every** module in
this folder. Written for someone who wants it cold: each section gives the
**definition**, then the **intuition**, then the **exact equations as
implemented** (code symbols match: `ckks.py`, `nn.py`, `selftest.py`,
`index.html`). Parameters below are the running values, not examples.

Running parameters (see `ckks.py` top): `N = 1024`, `M = 2N = 2048`,
`SLOTS = N//2 = 512`, `NPRIMES = 4` limbs (`LEVELS = 3`, chain L=3),
`PRIME_BITS = 60`, `SCALE_BITS = 50` (`DEFAULT_SCALE = 2^50`),
`RELIN_BASE = 2^10`, `NOISE_SIGMA = 3.2`. Inference scale `S0 = 2^36`
(see `nn.py`). Modulus is ~240 bits (`ckks.py selftest` prints it).

How to read: Chapters 1–2 set up the ring. Chapters 3–5 are the three
integer-arithmetic tricks (RNS, NTT, Barrett). Chapter 6 is the CKKS
encoding. Chapters 7–10 are the cryptosystem (RLWE, key switching,
rescale/levels, rotations). Chapters 11–14 are the neural-network-on-FHE
half (diagonals, Chebyshev, noise-aware training, encrypted pipeline).
Chapter 15 maps every symbol back to its file and function. Chapter 16
tells you how to reproduce every number quoted here.

Contents: 1 Big picture · 2 Cyclotomic rings · 3 RNS/CRT · 4 NTT ·
5 Barrett · 6 Canonical embedding · 7 RLWE · 8 Key switching ·
9 Rescale/levels · 10 Galois rotations · 11 Halevi-Shoup diagonals ·
12 Chebyshev · 13 Noise-aware training · 14 Encrypted inference ·
15 Module map · 16 Reproduction · 17 Symbol glossary.

---

## 1. Big picture: what this codebase proves

CKKS encrypts a vector of up to 512 complex numbers ("slots") into two
polynomials `(c0, c1)` so that adding and multiplying ciphertexts adds and
multiplies the slot vectors — approximately. Every operation adds a little
error; a fixed chain of 4 primes gives 3 "rescalings" (multiplicative
depth ~2 usable products plus linear layers), after which error swamps the
signal. `nn.py` trains a 2→8→8→2 MLP whose activation is a degree-4
polynomial, because FHE can only add and multiply: inference runs the whole
network on encrypted spirals data with zero decryptions in the middle
(except one documented refresh stand-in), reaching test plain acc 1.0 and
encrypted-subset acc 1.0 (`nn_results.json`).

The dependency chain is linear: ring → RNS limbs → NTT multiply →
encode → RLWE encrypt → tensor+relinearize+rescale → rotations →
diagonal matvec → Chebyshev activation → noisy training → encrypted
pipeline. Each chapter below adds exactly one link.

## 2. Cyclotomic rings, and why `X^N + 1`

**Definition.** The ring is `R = Z[X]/(X^N+1)` with `N = 1024` a power of
two, and `R_Q = R / Q*R` reduces every coefficient modulo `Q`. An element
is a polynomial of degree < N. Addition is coefficient-wise; multiplication
is convolution followed by the wrap rule `X^N = -1` (terms of degree ≥ N
fold back with a minus sign).

**Intuition.** We need a ring where (a) multiplication is fast via NTT
(needs `X^N+1` with `N` a power of two), (b) the map "polynomial →
evaluations at roots of unity" is an isometry (needs the `2N`-th
cyclotomic polynomial, which for power-of-two `N` is exactly `X^N+1`),
and (c) `X → X^t` for odd `t` permutes slot positions (needs the Galois
group `(Z/2N)×`, only clean for this ring). No other quotient gives all
three at once.

**As implemented.** `N`, `M = 2*N` in `ckks.py`. The wrap rule lives in
two places: the naive reference `_naive_negacyclic` (double loop with
`s -= a[i]*b[j+n]` for wrapped indices) and the fast path
`negacyclic_forward`/`negacyclic_inverse` (psi-twist, Chapter 4).
Secrets are ternary (`sample_ternary_poly`: each coefficient in
`{-1,0,+1}` via `DetRNG.ternary`), noise is small (`sample_noise_poly`),
uniform polynomials come from `sample_uniform_limbs`.

## 3. RNS and CRT: one 240-bit modulus as four 60-bit limbs

**Definition.** Instead of arithmetic mod `Q ≈ 2^240`, pick 4 distinct
primes `q_0..q_3`, each `q_i = k·2N+1` just under `2^60`, and set
`Q_l = prod(q_0..q_l)`. A big integer `x` is stored as its residues
`(x mod q_0, …, x mod q_l)`. The Chinese Remainder Theorem says this
representation is exact for `0 ≤ x < Q_l`.

**Intuition.** 240-bit multiplies overflow float64 and are slow in pure
Python; four 60-bit limbs fit in int arithmetic and every limb can use its
own NTT prime. "Dropping the last limb" (rescale) is then free division —
the whole level system of Chapter 9 falls out of this choice.

**As implemented** (`RNSContext` in `ckks.py`):

- `find_ntt_primes(count=NPRIMES, nbits=PRIME_BITS, n=N)`: deterministic
  search from the top: `start = ((2^60−1)//2N)·2N+1`, step `−2N`, keep
  primes (`is_prime`: trial division by `_SMALL_PRIMES` then Miller-Rabin
  over `_MR_BASES`, valid past 2^64). No factoring is ever needed.
- Per level `l`: `Qs[l] = prod(primes[0..l])`,
  `Ms[l][i] = Q_l/q_i`, `invMs[l][i] = Ms[l][i]^{−1} mod q_i`.
- `crt(residues, level)`: Garner reconstruction
  `X = (Σ r_i · M_i · invM_i) mod Q_l`.
- `to_limbs(x, level) = [x mod q_i]`.
- `center(x, Q_l) = x − Q_l if x > Q_l/2 else x` (signed representative).
- `rescale_value(xc, q_last) = round(xc/q_last)` with symmetric integer
  arithmetic (floor form, sign-aware). Selftest: `crt-roundtrip` 0
  mismatches at every level; `selftest.py` uses `ctx.modulus(level)`.

## 4. NTT butterflies and the negacyclic wrap

**Definition.** The Number Theoretic Transform is the discrete Fourier
transform over a finite field: it maps coefficient vectors to evaluation
vectors so convolution becomes pointwise multiplication. For length `N`
and primitive `N`-th root `ω`: `Â[k] = Σ_j a[j]·ω^{jk}`.

**Intuition.** Naive polynomial multiply is O(N²) = ~10^6 ops per limb per
multiply — times 4 limbs, times hundreds of multiplies in one inference,
this is the whole runtime. NTT makes it O(N log N): transform both
operands, multiply pointwise, transform back. The "negacyclic" problem
(`X^N = −1`, not `+1`) is reduced to the cyclic case by pre-twisting with
`ψ` (a `2N`-th root with `ψ^N = −1`) and post-twisting with `ψ^{−1}`.

**As implemented** (`ckks.py`):

- `find_psi(q, n)`: `expo = (q−1)/2N`; try `ψ = h^expo` for `h = 2,3,…`,
  keep the first with `ψ^N = q−1`. Needs no factorization of `q−1`.
- `ntt_forward_cyclic(a, pi)`: Cooley–Tukey decimation-in-time —
  `bit_reverse`, then stages `length = 2,4,…,N` with
  `wlen = ω^{N/length}`, butterflies `u = a[i+j]`, `v = a[i+j+half]·w`,
  `(u+v, u−v)`. Every `·` is `barrett_mul` (Chapter 5).
- `ntt_inverse_cyclic(a, pi)`: Gentleman–Sande decimation-in-frequency —
  same butterflies with `ω^{−1}` applied in reverse stage order (top-down),
  then `bit_reverse`, then scale by `ninv = N^{−1} mod q`.
- `negacyclic_forward(a, pi) = NTT(a[j]·ψ^j)` using `PrimeInfo.psi_pows`;
  `negacyclic_inverse(A, pi) = INTT(A)[j]·N^{−1}·ψ^{−j}` via `ipsi_pows`.
- `poly_mul_ntt(a, b, pi)`: forward both, pointwise `barrett_mul`,
  inverse once. `poly_add`/`poly_sub` are coefficient-wise mod `q`.
- `PrimeInfo` precomputes per limb: `q, mu, psi, psi_inv,
  omega = ψ², omega_inv, ninv, psi_pows, ipsi_pows`.

Measured: `ntt-roundtrip` diff 0, `ntt-conv` vs `_naive_negacyclic`
diff 0 on every limb (`ckks.py selftest`).

## 5. Barrett reduction

**Definition.** Replace division by `q` with one wide multiply and a shift:
with `μ = ⌊2^128/q⌋`, for `x = a·b < q² < 2^120`,
`t = (x·μ) >> 128` equals `⌊x/q⌋` or one too low, so `r = x − t·q` needs
at most one correction (`while r ≥ q: r −= q`, plus a sign guard).

**Intuition.** The NTT inner loop does ~10 multiplies per coefficient per
transform; Python `%` on every one of them is the bottleneck. Barrett
trades each division for a 128-bit-shift multiply plus almost-always-zero
corrections, computed from a per-limb constant.

**As implemented** (`barrett_mu`, `barrett_mul`, `PrimeInfo.mul`):
`mu = (1 << 128) // q`; `x = a*b`; `t = (x*mu) >> 128`;
`r = x − t*q`; correct. Measured: `barrett` 0/2400 mismatches vs `%`
(`ckks.py selftest`, 600 seeded pairs × 4 limbs).

## 6. Canonical embedding: why CKKS is approximate

**Definition.** The canonical embedding maps `m(X)` to its 512 evaluations
`(m(ζ^{e_0}), …, m(ζ^{e_{511}}))` where `ζ = e^{iπ/N}` is a primitive
`2N`-th root and `e_i = 5^i mod 2N`. Because `5` has order `N/2` mod `2N`,
`{e_i}` runs over the units `≡1 mod 4` and their conjugates over
`≡3 mod 4` — all 1024 odd residues. As a matrix `V[j][k] = ζ^{(2j+1)k}`,
`V^H·V = N·I` (scaled unitary), so encoding is `m = round((Δ/N)·V^H·w)`
and decoding is `w' = V·m/Δ`.

**Intuition (why approximate).** Two roundings are unavoidable: encode
rounds `N` real numbers to integers (error ~0.5 per coefficient), and every
ciphertext carries RLWE noise (Chapter 7). Decoding divides by the scale
`Δ`, so both errors land in the slots at magnitude ~`1/Δ`-relative.
CKKS never promises exact integers — it promises `decrypt(encrypt(m)) ≈ m`
with error controllable by making `Δ` (and hence `Q`) large. That is the
whole "approximate homomorphic encryption" bargain.

**As implemented** (`Codec`):

- `__init__`: `exp = [5^i mod 2N]`, `exp_to_slot` maps each odd residue
  (and its conjugate `2N−e`) to `(slot, ±1)`; `zpow[e] = ζ^e` for
  `e = 0..2N−1` via `cmath.exp(1j·π/N)`.
- `encode(slots, scale)`: build the conjugate-symmetric length-`N` vector
  `w` (slot value or its conjugate per `exp_to_slot`), then for each `k`:
  `S_k = Σ_j conj(V[j][k])·w[j]`, `out[k] = round(S_k·scale/N)`. The
  imaginary dust (~1e-12) is discarded — real CKKS keeps `Re`.
- `decode(coeffs, scale)`: for each `e` in `exp`, Horner-free iterative
  evaluation `Σ_k c_k·(ζ^e)^k` with running twiddle `pw *= ζ^e`,
  divide by `scale`.
- Helper `e_j(k, j, m) = ((2j+1)·k) mod m` documents the index inline.

Measured: `codec-roundtrip` max slot err 8.923e-11 (bound 1e-9) at
`Δ = 2^50` — the floor every later error is measured against.

## 7. RLWE encryption/decryption, with noise-flooding bounds

**Definitions.** Secret `s` ternary; public key
`pk = (−(a·s + e), a)` with uniform `a`, small noise `e` (CLT-16,
σ ≈ 3.2). Encryption of `m` samples ternary `u`, noises `e_0, e_1`:
`ct = (pk_0·u + e_0 + m, pk_1·u + e_1)`.
Decryption: `m' = ct_0 + ct_1·s (mod Q_l)`, CRT + center, decode at
`ct.scale`. Correctness holds because
`ct_0 + ct_1·s = m + (e·u + e_0 + e_1·…)` — the message plus a small
noise term that decoding divides by `Δ`.

**Intuition.** Security: `(a, a·s+e)` is indistinguishable from uniform
(RLWE assumption) — the public key and every ciphertext look random
without `s`. Correctness: everything except `m` is small (`s, u`
ternary, `e` σ=3.2), so the noise term stays tiny next to `Δ·m` as long
as few multiplies have happened. "Noise flooding" bounds make this
quantitative: fresh-decrypt error `Ef = 1e-6`, per-mult(+relinearize+
rescale) budget `Em = 1e-3` — the selftests assert every measured error
against these.

**As implemented** (`keygen`, `encode_plaintext`, `encrypt`, `decrypt`):

- `keygen(ctx, seed)`: `s = sample_ternary_poly(rng)`; per limb
  `a·s + e` via `poly_mul_ntt` (`e` reduced mod `q`); `pk_0 = −(a·s+e)`,
  `pk_1 = a`, all at top level.
- `encode_plaintext(ctx, codec, slots, scale, level)`: `codec.encode`
  then `_residues_of_small` (`x mod q` per limb, negatives handled).
- `encrypt`: per limb `c_0 = pk_0·u + e_0 + m`, `c_1 = pk_1·u + e_1`
  (NTT products); `Ciphertext(c0, c1, level, pt.scale)`.
- `decrypt`: per limb `plain = c_0 + c_1·s_mod` (`poly_mul_ntt`);
  per coefficient CRT over the prefix then `center`, `float(...)`,
  `codec.decode(coeffs_f, ct.scale)`.
- `DetRNG.gaussian`: Box–Muller-free CLT-16 — `S = Σ_{16} U(0,1)`,
  `(S−8)/√(16/12)·σ`, rounded. Deliberate: no trig/transcendentals,
  fully deterministic per seed. Ciphertexts are `(c0, c1, level, scale)`;
  plaintexts `(limbs, level, scale)`.

Measured (`ckks.py selftest`): `enc-dec` 9.096e-11 (bound 1e-6);
`add` 1.211e-10 (1e-6); `mult-rescale` 9.207e-10 (1e-3); determinism:
re-encrypt same seed bit-identical. Adversarial sweep (`selftest.py`):
fresh-decrypt 1.576e-11; depth-1 mult+rescale 9.975e-10 vs theory
1.001e-3 (margin ~1e6×); depth-2 9.149e-04 vs 1.501e-3 (margin 1.64× —
tight, not vacuous).

## 8. Key switching and gadget decomposition

**Definition.** After a tensor product the ciphertext has 3 parts
`(d_0, d_1, d_2)` decryptable as `d_0 + d_1·s + d_2·s²` — but nobody holds
`s²`. A key-switching key encrypts the source secret under the target one
in `dnum` pieces: `ksk[d] ≈ (−(a_d·s + e_d) + B^d·s_src, a_d)` for
`d = 0..dnum−1`, base `B = RELIN_BASE = 2^10`. To switch, decompose the
offending component into base-`B` digits and take the inner product with
the key: `Σ_d digit_d(c) · ksk[d] ≈ c·s_src + (small key-switch noise)`.

**Intuition.** Ciphertext `c_1·s_auto` (rotation) or `d_2` (which is
"`c` decryptable under `s²`") cannot be decrypted by the owner of `s`.
Rather than give out `s²`, publish its encryptions in powers-of-`B` slices;
digits of `c` are small (`< B`), so each slice's noise contribution is
`digit·e_d`, bounded by `B·σ`. Small `B` = many digits (`dnum = 24` at
240-bit `Q` here) but tiny per-digit noise. The codebase deliberately
chose `B = 2^10` after measuring `B = 2^24` (~1e-3 rotation error) and
`B = 2^12` (~4e-7) — `2^10` keeps fresh-ciphertext key-switch noise at
~1e-7/slot (comment at `RELIN_BASE`).

**As implemented** (`KeySwitchKey`, `keyswitch_keygen`, `relin_keygen`,
`_keyswitch`, `relinearize`):

- `_ndigits(ctx, level, base)`: smallest `dnum` with `B^dnum ≥ Q_l`.
- `keyswitch_keygen(ctx, sk, s_src, seed, level, src_desc)`: per digit
  `d`, per limb: `ase = a·s + e` (NTT), target `B^d·s_src`
  (small signed ints mod `q`), `kk_0 = NTT(−ase + target)`,
  `kk_1 = NTT(a)`. Keys are stored NTT-domain.
- `relin_keygen(ctx, sk, seed, level)`: `s²` via `poly_mul_ntt` on limb 0,
  centered to signed ints (`x − q_0 if x > q_0/2`), then
  `keyswitch_keygen(..., "s^2")`.
- `_keyswitch(ctx, poly_limbs, ksk, level)`: per coefficient CRT to
  `[0, Q_l)`, `_digit_decompose` (repeated `% base`, `//= base`),
  forward-NTT each digit vector, pointwise `barrett_mul` against
  `ksk.k0[d][i]`/`k1`, accumulate, `_intt_limbs` back.
- `relinearize(ctx, d_0, d_1, d_2, rlk, level)`: key-switch `d_2`,
  `c_0 = d_0 + ks_0`, `c_1 = d_1 + ks_1`.

## 9. Rescaling and level management (and where the chain breaks)

**Definition.** A product has scale `Δ_a·Δ_b`; to keep scales (and noise)
from exploding, divide by the last limb prime and drop that limb:
`ct' = round(ct / q_last)`, `level −= 1`, `scale /= q_last`. Modulus and
scale walk down together, so the ratio (message-to-noise) is preserved —
until no limbs remain.

**Intuition.** Fresh scale is `2^50`; one multiply squares it to `2^100`,
rescale divides by `q_last ≈ 2^60` back to `≈2^40`. Each rescale spends
one of 3 levels. Because encode rounding and key-switch noise are absolute
while decode divides by the live scale, a sub-1.0 output scale amplifies
every residue by `1/scale` — the hard wall of Chapter 14's depth analysis.

**As implemented** (`multiply`, `rescale`, `_check_compat`, `add`,
`add_plain`):

- `multiply(ctx, a, b, rlk)`: assert same level/scale and `rlk.level`;
  per limb NTT tensor `d_0 = a_0·b_0`, `d_1 = a_0·b_1 + a_1·b_0`,
  `d_2 = a_1·b_1`; `relinearize`; scale `a.scale·b.scale`. No rescale —
  the caller rescales.
- `rescale(ctx, ct)`: assert `level ≥ 1` ("nothing left to rescale"); per
  coefficient CRT over the full prefix, `center`, `rescale_value`
  (round-divide by `q_last`), re-encode limbs at `level−1`;
  scale `/= q_last`.
- `add`/`add_plain`: same-level, same-scale limb adds (plaintext adds
  only touch `c_0`). Scale bookkeeping: `mult_plain` (in `nn.py`) gives
  scale `ct.scale·pt.scale`; the pipeline chooses `pt.scale = q_last` so
  rescale restores the input scale.

Measured breaking point (`selftest.py`, `M = 0.5` recurrence
`E_{k+1} = M·E_k + |y_k|·Ef + Em`): depth-1 and depth-2 within theory;
depth-3 output scale `2^−20 < 1` amplifies residues by `~2^20`, error
8.488e+08 vs theory 1.750e-3 — unusable. A 4th rescale raises
`AssertionError`; a 4th multiply without rescale decrypts to 7.493e+19
garbage (true `|m^5| ≤ 0.031`). Stated finding: chain breaks at depth 3,
structurally refused at 4.

## 10. Galois rotations: slot permutations from `X → X^t`

**Definition.** For odd `t`, the map `κ_t: m(X) ↦ m(X^t) mod (X^N+1)`
sends evaluations at `ζ^e` to evaluations at `ζ^{t·e}` — a permutation of
the slot positions. With `t = 5^h mod 2N` this permutation is exactly a
left rotation by `h` slots, because slot `i` lives at `5^i` (Chapter 6)
and `t·5^i = 5^{i+h}`.

**Intuition.** SIMD needs data movement: the diagonal matvec of Chapter 11
aligns columns by rotating the ciphertext, and rotation is the only
nontrivial permutation FHE supports natively. Everything else (transpose,
gather) must be built from rotations + masks.

**As implemented** (`automorphism`, `rotate_keygen`, `rotate`):

- `automorphism(poly, t, n)`: coefficient `i` moves to `j = (i·t) mod 2N`;
  lands `< N` keep the sign, lands `≥ N` negate into `j − N`
  (the `X^N = −1` fold). Pure index math, no crypto.
- `rotate_keygen(ctx, sk, h, seed, level)`: `t = 5^h mod 2N`,
  `s_auto = automorphism(sk.s, t)`, `keyswitch_keygen(..., "s(X^t)")`;
  returns `(rotkey, t)`.
- `rotate(ctx, ct, h, rotkey, t)`: apply `automorphism` to both limbs'
  time-domain polys, key-switch the `c_1` part from `s(X^t)` to `s`,
  `c_0 = auto_0 + ks_0`. Level and scale unchanged.

Measured: `rotate-h1` 5.809e-08, `rotate-h3` 1.022e-07 (bound 1e-6).
`nn.py` holds two rotation-key sets (`rot3` at level 3, `rot1` at
level 1) since keys are level-bound.

## 11. Halevi–Shoup diagonals: matrix-vector products from rotations

**Definition.** For an `n×n` weight matrix `W`, its `k`-th diagonal is
`diag_k[i] = W[i][(i+k) mod n]`. Then
`y = W·x ⇔ y = Σ_k diag_k ⊙ rot(x, k)` (Halevi–Shoup): each term rotates
the input by `k` and pointwise-multiplies by the `k`-th diagonal mask.

**Intuition.** A dense encrypted matvec cannot index rows — but it can
rotate the whole vector and mask. `n` rotations + `n` plaintext
multiplies + one rescale replace the matvec; batching `B` samples in one
ciphertext amortizes the rotations over the batch.

**As implemented** (`nn.py`: `pack_batch`, `unpack_batch`, `pad_square`,
`mult_plain`, `enc_linear`):

- Feature-major packing: slot `j·B+b` = feature `j` of sample `b`
  (`n·B` divides 512 so tiles never contaminate; `_tile` asserts the
  pattern divides the slot count; `pack_batch`/`unpack_batch` invert).
- `pad_square(W, b, n, din, dout)`: zero-pad each layer to `n×n`
  (`n = max(dims)` = 8), bias padded likewise.
- `enc_linear(ctx, codec, ct, Wp, bp, n, bcount, rotkeys, sp)`:
  for `k in 0..n−1`: `src = ct` (`k = 0`) else
  `rotate(ctx, ct, k·bcount, rk, t)`; `base = Wp[i][(i+k)%n]` tiled;
  `pt = encode_plaintext(..., Sp, level)` (`Sp = q_last` by default);
  `term = mult_plain(ctx, src, pt)`; accumulate with `add`; one `rescale`
  (restores input scale since `Sp = q_last`); bias via `add_plain` at the
  output scale. Costs exactly 1 level.
- `mult_plain`: per-limb `NTT(c)·NTT(mask)` products (no key-switch;
  scale multiplies). The final layer passes range-matched `sp3`
  (Chapter 14).

Measured: small `enc_linear` probe (n=4, B=8) err 6.034e-04 (bound 1e-3);
training config (n=8, B=64) err 1.5e-4 at `2^38`, 6e-4 at the shipped
`2^36` — the deliberate trade of Chapter 14.

## 12. Chebyshev approximation: the only nonlinearity FHE gets

**Theory.** FHE evaluates additions and multiplications only, so the GELU
`gelu(x) = x·Φ(x) = x·(1+erf(x/√2))/2` must be replaced by a polynomial.
Chebyshev interpolation is the right tool: interpolating a smooth `f` at
the `m = deg+1` Chebyshev nodes `t_j = cos(π(2j+1)/2m)` mapped to `[a,b]`
is near-minimax — its max error is within a log factor of the best
possible degree-`deg` uniform approximant (Chebyshev equioscillation
theorem), with no Runge oscillation and no linear solve (discrete
orthogonality gives the coefficients directly).

**Error analysis.** Two errors stack: (i) analytic `‖poly − gelu‖_∞` on
`[−4,4]`, measured on the 801-grid as `cheb_max_err = 0.1223` (bound
0.15 in `nn.py selftest`); (ii) encrypted-evaluation error of the degree-4
poly, which grows like `|c_4|·E^4`-ish through `x^4` — the reason training
must keep weights (hence pre-activations) small (Chapter 13) and the
reason the gain `G` (below) must lift tiny high-degree coefficients above
integer rounding. Outside `[−4,4]` the polynomial diverges from GELU;
noise-aware training keeps activations inside the interval.

**As implemented** (`chebyshev_fit_gelu`, `cheb_max_abs_error`,
`activation_gain`, `_poly_eval`, `gelu`):

- Nodes `x_j = (a+b)/2 + (b−a)/2·cos θ_j`, `fvals = gelu(x_j)`;
  `c_k = (2−δ_{k0})/m · Σ_j fvals_j·cos(kθ_j)` (discrete orthogonality,
  exact, no solver); `T_k` recurrence
  `T_k = 2t·T_{k−1} − T_{k−2}` in monomial form, then affine map
  `t = u·x+v` (`u = 2/(b−a)`, `v = −(a+b)/(b−a)`) to ascending `mono`.
- Cosine dust (`|c| < 1e-12`, e.g. the near-even fit's odd `x³` term) is
  zeroed so both paths share identical `mono`. Shipped fit on `[−4,4]`:
  `mono = [0.0, 0.5, 0.2564370406061348, 0.0, −0.008638873974447781]`,
  `gain = 8192 = 2^13`, `cheb_max_err = 0.1222625455450956`.
- `activation_gain(mono)`: `need = 64/min|c_k|, k ≥ 1`;
  `G = 2^max(10, ⌈log2 need⌉)` — the smallest nonzero term's encoding
  scale `P_4·G/P_k` keeps `|c_deg|·G ≫ 1` so integer rounding of mask
  plaintexts does not erase it. Floored at `2^10`, deterministic.

## 13. Noise-aware training: teaching the MLP the noise it will meet

**Definition.** Full-batch Adam on the two-spiral task with the training
activation **equal to the Chebyshev polynomial** (not true GELU) and with
`N(0, σ²)`, `σ = TRAIN_NOISE_SIGMA = 0.01`, injected into every
pre-activation of every forward pass. Backprop differentiates the same
polynomial (`_poly_deriv`), so plaintext and encrypted inference evaluate
literally the same function.

**Intuition.** Three mismatches would otherwise ambush encrypted accuracy:
(a) GELU-vs-polynomial substitution error, (b) CKKS truncation noise per
level, (c) large weights blowing up `x⁴` terms and the level-1 modulus
load. Training *through* (a) exactly and (b) statistically, with
`l2 = 0.0` (1e-3/1e-2 tried: shrank nothing / stalled training — recorded
honestly in `nn.py`), forces small robust weights that survive (c).

**As implemented** (`gen_spiral`, `train_test_split`, `MLP`,
`train_mlp`, `accuracy`):

- `gen_spiral(n_per_class, seed=20260701, jitter=0.06)`: 1.5-turn spirals,
  `r = 0.25+1.25·t/3π`, classes offset by π, `DetRNG`-jittered.
  `train_test_split`: seeded Fisher–Yates, trailing held-out `TEST_FRAC`.
- `MLP(dims=[2,8,8,2], seed=20260702)`: Xavier
  `lim = √(6/(din+dout))`, zero biases. `forward` caches per-layer
  `(noisy-z, activation)`; last layer linear. `_gauss` is Irwin–Hall-12
  unit-variance floats.
- `train_mlp(..., epochs=400, lr=0.01, sigma=0.01, l2=0.0)`: full-batch
  Adam (`β = (0.9, 0.999)`, `eps = 1e-8`), cross-entropy + softmax,
  gradient clip norm 5.0, per-epoch reseeded `DetRNG(SEED_NOISE+ep)`
  when `σ > 0`. Loss 0.6956 → 0.0009, train acc 1.0.
- init determinism: same seed → bit-identical `W[0][0][0]`.

## 14. End-to-end encrypted inference: spending 3 levels on a depth-5 net

**Level budget.** Chain L=3 (levels 3→0). Each linear costs 1 level, each
lazy-rescale activation 1 level; one `(linear+activation)` block costs 2.
Two blocks need 4 > 3, so the pipeline inserts one interactive
decrypt/re-encrypt **refresh** — documented in `nn.py` as a bootstrapping
stand-in the L=3 chain cannot provide. Flow: lin1 3→2, act1 2→1, refresh
to 3, lin2 3→2, act2 2→1, lin3 1→0, decrypt.

**Lazy-rescale activation** (`enc_gelu_poly`): form `z², z³, z⁴` at the
input level with raw multiplied scales `P_2, P_3, P_4` (`mult_nocheck` —
same NTT tensor + `relinearize` as `ckks.multiply` minus the equal-scale
assertion, scales simply multiply); encode coefficient `c_k` at the
compensating scale `target/P_k` with `target = P_4·G` (scale label set
explicitly to dodge float-associativity dust); sum plus `c_0` at scale
`target`; a single `rescale` closes the block. Output scale is
`S0⁴·G/q_last ≈ 2^97` — the number that forces the final-layer fix below.

**The `S0 = 2^38 → 2^36` load-bearing fix** (recorded in the stage-2
notes): `S0 = 2^38` gave matvec err 1.5e-4 but squeezed the last layer's
mask scale `sp3` to 256, whose DFT-bin rounding cost ~3 logits units.
`S0 = 2^36` (matvec 6e-4, still under 1e-3) leaves room for
`sp3 = 2^14` (mask bins round to 0.04%), better margins everywhere.
`enc_linear`'s default `Sp = q_last` would overflow the ~2^120 level-1
modulus against a `2^97`-scale input, so `encrypted_inference` picks the
largest power of two with `LIN3_MARGIN = 8×` headroom under the live
modulus from the plaintext logit peak (`plain_peak ≈ 59.86`):
`sp3 = 2^⌊log2(Q_1/(peak·scale·8))⌋ = 16384`.

**Measured** (`nn_results.json`, `python3 nn.py train`, 35 s): train acc
1.0 (n=320), test plain 1.0 (n=80), subset plain 1.0 / enc 1.0 (n=64);
per-layer `(peak, err, bits)`: act1 (3.255, 2.42e-2, 7.07), act2
(34.83, 1.069, 5.03), logits (59.86, 1.858, 5.01). `index.html`
panel 2 bars these bits; panel 4 groups plain-vs-decrypted softmax logits
for samples 0–7 (slider).

## 15. Per-file module map

**`ckks.py`** (1093 lines, stdlib `cmath/math/sys/time` only) — the whole
cryptosystem. §0 `DetRNG` (`next64` splitmix64, `uniform_mod` rejection
sampling, `uniform_float`, `ternary`, `gaussian` CLT-16 σ=3.2). §1 primes
(`is_prime`, `find_ntt_primes`, `egcd_inv`, `find_psi`). §2 Barrett
(`barrett_mu`, `barrett_mul`, `PrimeInfo` + `.mul`). §3 NTT
(`bit_reverse`, `ntt_forward_cyclic` DIT, `ntt_inverse_cyclic` DIF,
`negacyclic_forward/inverse`, `poly_mul_ntt`, `poly_add/sub`). §4
`RNSContext` (`crt`, `to_limbs`, `center`, `rescale_value`, `modulus`).
§5 `Codec` (`encode` (scale/N)·V^H, `decode`, `exp/exp_to_slot/zpow`) +
`e_j`. §6 keys/data (`SecretKey`, `PublicKey`, `Plaintext`,
`Ciphertext`, `sample_ternary_poly/noise_poly/uniform_limbs`,
`_residues_of_small`, `keygen`, `encode_plaintext`, `encrypt`,
`decrypt`). §7 evaluation (`add`, `add_plain`, `_digit_decompose`,
`_ndigits`, `KeySwitchKey`, `keyswitch_keygen`, `relin_keygen`,
`_keyswitch`, `relinearize`, `multiply`, `rescale`, `automorphism`,
`rotate_keygen`, `rotate`). §8 `selftest` (10 stages + `main` CLI).

**`nn.py`** (880 lines, stdlib + `ckks` core) — the ML half. §1 GELU +
Chebyshev (`gelu` via `math.erf`, `_poly_eval/deriv`,
`chebyshev_fit_gelu`, `cheb_max_abs_error`, `activation_gain`). §2 data
(`gen_spiral`, `train_test_split`). §3 `MLP` + `train_mlp` (Adam, NAT
noise, clip-5, `l2`) + `accuracy` + `plain_intermediates`. §4 encrypted
ops (`_tile`, `pack_batch/unpack_batch`, `mult_plain`, `mult_nocheck`,
`pad_square`, `enc_linear`, `enc_gelu_poly`). §5 `encrypted_inference`
(keygen/relin/rot keys, block1, refresh, block2, range-matched lin3,
`_bits` accounting) + `subset_accuracy`. §6 artifacts + CLI
(`artifact_paths`, `run_pipeline`, `save_artifacts`, `selftest`,
`train`, `main`). Config block: `ARCH`, `CHEB_A/B/DEG/GRID`, `S0`,
`LIN3_MARGIN`, `TRAIN_*`, `SEED_DATA…SEED_REFRESH`.

**`nn_weights.json`** (2.7 KB) — `arch`, `W`, `b`, `cheb_interval`,
`cheb_degree`, `cheb_mono`, `gain`, `seeds`. The trained model, bit-identical
across reruns (re-train verified).

**`nn_results.json`** (2.1 KB) — `arch/cheb_*`, `train/test` accuracies +
losses, `per_layer_bits/peak/err`, `lin3_sp/margin`, timings, `seeds`,
8 sample `{y, plain_logits, enc_logits}` rows. Every chart number in
`index.html` is verbatim from here.

**`selftest.py`** (189 lines, stdlib + `ckks`) — the skeptic. Fresh-decrypt
bound check; `determinism` / `determinism-differs`; chained depth-1/2/3
mults vs the `E_{k+1} = M·E_k + |y_k|·Ef + Em` recurrence (M = 0.5);
depth-3-breaks assertion (scale `2^−20` amplification); rescale-at-level-0
refusal; depth-4-without-rescale garbage check. Exit 0 iff ALL PASS
(4.8 s).

**`index.html`** (~350 lines, single file, zero deps, no CDN) — four
Canvas/vanilla-JS panels: (1) 8 plaintext slots vs 16 raw `c0/c1` limb-0
coeffs centered mod `q_0` with limb toggle (ciphertext captured by
rerunning the `ckks` API, seeds 20260704/20260705 — decrypts back
exactly); (2) bits bars 7.07/5.03/5.01 + peak/err table; (3) degree-4
Chebyshev vs true GELU on `[−4,4]` with normalized `|err|`,
`max|err| = 0.1223`; (4) softmax grouped bars plain vs decrypted, sample
slider 0–7. Wired into the collection `index.html` (FHE card, counts 8
demos / 11 projects).

## 16. Reproduce every number

```bash
cd /Users/satvik/HrvstCollection/HRVSTFHE
python3 -m py_compile ckks.py nn.py selftest.py   # COMPILE-OK
python3 ckks.py selftest      # ALL PASS ~8 s (bounds 1e-9/1e-6/1e-3/1e-2/1e-6)
python3 nn.py selftest        # ALL PASS (cheb/matvec/tiny-train/tiny-enc/bits)
python3 nn.py train           # ~35 s, writes nn_weights.json + nn_results.json
python3 selftest.py           # ALL PASS ~5 s (depth-3 break + level-0 refusal)
```

Determinism: every RNG call flows from `DetRNG(seed)` (splitmix64; no
`random` module anywhere); rerunning `train` reproduces weights and
results bit-identically (modulo wall-clock timings). Seeds:
data 20260701, init 20260702, noise 20260703, key 20260704, enc 20260705,
rlk 20260706, rot3 20260707, rot1 20260708, refresh 20260709 (plus
`selftest.py`: key 1001, fresh 2002, chain 3000+k, relin 4000+l, det 7777).

## 17. Symbol glossary (code spelling → meaning)

`N` ring degree (1024); `M = 2N` root order; `SLOTS = N/2` (512);
`NPRIMES` limb count (4); `LEVELS = NPRIMES−1` (3); `q_i` limb prime;
`Q_l` prefix product; `psi/omega` `2N`/`N`-th roots mod `q_i`;
`mu` Barrett constant; `Delta/DEFAULT_SCALE` encode scale (`2^50`);
`S0` inference scale (`2^36`); `B/RELIN_BASE` gadget base (`2^10`);
`dnum` digit count; `sigma/NOISE_SIGMA` CLT noise (3.2);
`Ef/BOUND_FRESH` (1e-6), `Em/BOUND_MULT` (1e-3) error budgets;
`t = 5^h` rotation element; `h` slot shift; `n` padded layer width (8);
`B/bcount` batch size (64, or 8 in probes); `Sp/sp3` mask scales
(`q_last` / `2^14`); `G/gain` activation gain (`2^13`);
`mono/cheb_mono` degree-4 coefficients; `P2/P3/P4` lazy power scales;
`a1e/a2e/lge` encrypted vs `a1p/a2p/lgp` plaintext intermediates;
`bits = log2(peak/err)` precision bits.
