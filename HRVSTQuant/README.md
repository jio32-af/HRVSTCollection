# HRVSTQuant — Monte Carlo Powerhouse

A complete, **standalone** options-pricing lab in a single `index.html`.
Pure HTML5 Canvas + vanilla JavaScript. No libraries, no build step,
no network requests — double-click `index.html` and it runs offline.

## Run it

Open `HRVSTQuant/index.html` in any modern browser. Nothing to install.

## Three models, each with MC + analytical benchmark

- **GBM** — risk-neutral Geometric Brownian Motion, exact one-step terminal
  law. Benchmark: closed-form **Black–Scholes** (pure-JS Abramowitz–Stegun
  Φ) with closed-form Δ, Γ, ν (/1%), Θ (/day), Ρ (/1%).
- **Heston stochastic volatility** — `dS=rS·dt+√v·S·dW₁`,
  `dv=κ(θ−v)dt+ξ√v·dW₂`, corr(dW₁,dW₂)=ρ, simulated with full-truncation
  Euler. Benchmark: affine characteristic function + Simpson Fourier
  integral (`S₀P₁−Ke^(−rT)P₂`). The σ slider sets spot vol √v₀.
- **Merton jump diffusion** — GBM + compound Poisson jumps
  (intensity λ, log-jumps ∼N(μⱼ,σⱼ²), −λk drift compensator).
  Benchmark: Poisson-weighted Black–Scholes series with the
  `e^((rₙ−r)T)` compensator factor.

Non-GBM Greeks come from **common-random-number bump revaluation**
(same seed ⇒ stable finite differences), labeled with their bump size.

## Powerhouse features

- **Chunked async engine** — N scales to **200,000 paths** while the page
  stays at 60 fps; a progress bar tracks the run and the convergence chart
  (with ±2 SE band) updates live. Gap is reported **in standard errors**.
- **Antithetic variates** — pairs share every draw except flipped diffusion
  Z (jumps shared in Merton, mirrored browns in Heston). Each leg doubles as
  a crude path, so the **VR factor is measured, not guessed**
  (≈×4 on ATM calls).
- **Seeded RNG** (mulberry32 + Box–Muller) — every run is reproducible;
  🎲 re-rolls the seed. Same seed ⇒ identical paths, stable bump Greeks.
- **Four views** — path fan (ITM green / OTM slate, draggable amber K line
  for mouse + touch), live convergence vs analytical, terminal-price
  histogram (exact lognormal overlay for GBM), 95% CI + ITM probability.
- **Presets** — 🏦 Blue chip, 🚀 Meme stock, 💥 Crash risk, 🌊 Vol cluster.

## Files (everything lives in this folder)

- `index.html` — the whole lab (markup + CSS + JS, no dependencies).
- `README.md` — this file.

## Verification

Math core is DOM-free, so it was validated headlessly by executing the
shipped code: Φ spot values, BS price 10.45058, put–call parity per model,
Merton λ=0 → BS, Heston ξ→0 → BS (2.6e-5), MC vs each benchmark within
3 SE (incl. a 200k-path-scale Heston run), CRN bump Δ vs closed form,
VR ≈ ×4, seed reproducibility. The artifact was also checked for balanced
braces/parens and zero external (`http`/CDN) references. Two real bugs were
caught this way: a mixed-up CDF approximation and a wrong complex term in
the Heston characteristic function.
