# Certified evaluation of the B-process integrals: plan of record

**Status: design decision + lemma statements. Lean progress is tracked at the end.**
This follows `3-10_stationary_phase_order.md`, which found that the dual terms need absolute
accuracy `1/N`, i.e. the leading term plus `K ≥ 5` correction orders.

## 1. Decision: expansion for interior saddles, certified quadrature for the boundary band

The two candidate routes behave differently, depending on whether the B-process terms
are evaluated in bulk or one by one:

* **Interior saddles** (`x_ν` well inside `[1, Y]`). There are about `M = N^{2/5+o(1)}` of
  them, more than `N^{3/10}`, so they can only be afforded through the block evaluator.
  That needs each term's amplitude to be an explicit smooth function of `ν`. A
  stationary-phase expansion to order `K` gives exactly that: the leading amplitude times
  `1 + Σ_{k≤K} c_k(ν)`, smooth on each Chebyshev block. Per-term quadrature does not batch,
  so it is ruled out here.
* **Boundary band** (`x_ν` within a window of `a = Y`). There are only `N^{1/15+o(1)}` such
  terms in total, so they can be evaluated one at a time. On a window of width
  `w = κ^{-1/2} N^{δ}` around the saddle the phase moves by only `O(N^{2δ})`. Composite
  quadrature with an explicit derivative bound therefore reaches error `N^{-A}` with
  `N^{2δ+o(1)}` nodes. The total band cost is `N^{1/15+2δ+o(1)} ≪ N^{3/10}`. This removes
  the incomplete-Fresnel asymptotics altogether: the endpoint is simply a limit of the
  quadrature window.
* **Outside the windows** the phase is non-stationary. Repeated integration by parts
  (Lemma A) gives explicit boundary terms plus a remainder that gains `1/(κw²) = N^{-2δ}`
  per step, so `J = O(A/δ)` steps reach `N^{-A}`.

Direct quadrature of a whole `J_ν` over `[1, Y]` would cost on the order of its total phase
variation, about `nN`, which is far too much. Quadrature is only used inside the saddle
windows.

## 2. Lemmas

With `e(F) = exp(2πiF)`, and `F, g` smooth on `[α, β]`:

**Lemma A (non-stationary IBP, order `J`).** Put `L h := −(h/(2πi F'))'`. If `F' ≠ 0` on
`[α, β]`, then

  `∫_α^β g e(F) = Σ_{j<J} [ (L^j g) e(F) / (2πi F') ]_α^β + ∫_α^β (L^J g) e(F)`,

so the remainder is at most `∫ |L^J g|`. If `|F'| ≥ μ`, `|F''| ≤ μ/ℓ`, and `g^{(i)}` is at
most `G ℓ^{-i}` for `i ≤ J`, then `|L^J g| ≤ C_J G (μℓ)^{-J}`.

**Lemma B (window quadrature).** Composite rule with step `η` on `[u, v]`: the error is at
most `(v − u) η^p sup|(g e(F))^{(p)}| / c_p`. The `p`-th derivative of `g e(F)` is
controlled by `(|F'| + 1/ℓ)^p G`, and inside the window `|F'| ≤ κw`.

**Lemma C (complete saddle, interior).** Take `x₀` the saddle, `κ = |F''(x₀)|`, a smooth
bump `χ` equal to `1` on `|x − x₀| ≤ w` and supported in `|x − x₀| ≤ 2w`, both windows
inside `[α, β]`. Then

  `∫ χ g e(F) = e(F(x₀) − 1/8) κ^{-1/2} [ g(x₀) + Σ_{1≤k≤K} P_k(g, F; x₀) κ^{-k} ] + R_K`,

with `|R_K| ≪ G κ^{-1/2} (x₀ √κ)^{-(2K+2)} N^{O(δ)}`. The `P_k` are the standard
stationary-phase polynomials. The `(1 − χ)` part goes to Lemma A, with no boundary terms
where the bump is smooth.

All three lemmas are classical in form. What is new is the explicit constants and the
uniformity, and those must be proved.

## 3. Lean progress

* `ThreeTen/EulerMaclaurin.lean`: exact truncated-Poisson / Euler–Maclaurin step in `a`. **Done.**
* `ThreeTen/Oscillatory.lean`: the exact one-step integration by parts and the
  first-derivative bound (Lemma A, `J = 1`). **Done.**
* `ThreeTen/Oscillatory.lean`: Lemma A at order `J` (`osc_ibp_iter`, `osc_ibp_iter_bound`).
* `ThreeTen/Quadrature.lean`: Lemma B, certified trapezoid rule (unit exact identity, unit
  bound `η³C/8`, composite bound `nη³C/8`) for complex-valued `C²` functions.
* `ThreeTen/StationaryPhaseInput.lean`: Lemma C is taken as a **classical input**,
  `HormanderSP` (Hörmander, *ALPDO I*, Thm 7.7.5, one variable, real phase), with the
  coefficients `L_j` written out (`spCoeff`, `spCoeff_zero : L₀u = u(x₀)`).  The complete
  (interior) expansion is a textbook theorem with uniform constants, so the repo convention
  allows it.  The *incomplete* expansion at the `a = Y` endpoint is not cited; it is
  replaced by Lemmas A + B, which are proved.
* `ThreeTen/RowAssembly.lean`: one row `J = ∫_A^B φ e(F)`: exact split
  `J = ∫_ℝ χφe(F) + ∫_A^p (1−χ)φe(F) + ∫_r^B (1−χ)φe(F)` (`row_split`), and
  `row_assembly`, which bounds the error by the window error plus Lemma A's two remainders,
  with every boundary term explicit.
* `ThreeTen/WindowHormander.lean`: (i, interior) `window_hormander`: the window error
  `εW = ℓ C ω^{-k} U` from `HormanderSP` after `x = x₀ + ℓy`, `F = λf`, `ω = 2πλ`
  (`window_change` is the exact change of variables).
* `ThreeTen/WindowQuadrature.lean`: (i, band) `window_trap`, the window error from
  `trap_composite` for an integrand supported in `[a, a + nη]`.
* Next: (ii) the concrete phase `F = −nN/x − νx`, the box-spline
  amplitude and a flat bump `χ`, with bounds on `L^J g` in powers of `N`.
* `ThreeTen/UniversalPhase.lean`: `F(x₀(1+δz)) = −2λ − λδ² z²/(1+δz)` exactly, so after
  `x = x₀(1+δz)` every row has the same shape `f̂(z) = −z²/(1+δz)`, `ω = 2πλδ²`;
  `|z| ≤ (3/2)|f̂'(z)|` on `|z| ≤ 2`.
* `ThreeTen/FhatDerivs.lean`: every derivative of `f̂` in closed form
  (`f̂^{(j+2)} = (−1)^{j+3}(j+2)! δ^j (1+δz)^{−(j+3)}`), the uniform bound
  `|f̂^{(m)}| ≤ 32 (m+2)! 2^{m+3}` on `(−3, 3)`, and smoothness there.  With these, the
  phase hypotheses of `HormanderSP` hold with one `B` for all rows (`α, β = ∓2`).
  `HormanderSP` now asks for `C^{3k+1}` and the bounds on `X = (α−1, β+1)`, as in Hörmander,
  not on all of `ℝ` (the phase is singular at `z = −1/δ`).
* Next: the amplitude side (`u(z) = χ(z) φ(x₀(1+δz))` with a fixed bump `χ`), then the
  per-row error in powers of `N`.


## 4. Removing the Hörmander input

The phase has an **exact quadratic normal form**, proved in
`ThreeTen/QuadraticNormalForm.lean` (observation via GPT): with `x₀ = √(c/ν)`,
`λ = √(cν)`, `v = (x − x₀)/√(x x₀)`,

  `F(x) − F(x₀) = −ν (x − x₀)²/x = −λ v²`,

and `x = x₀((v + √(v²+4))/2)²` is an explicit smooth bijection `ℝ → (0, ∞)` with
`dx/dv = 2x₀ s³/(s² + 1)`, `s = √(x/x₀)`.  So every `J_ν` equals
`e(−2λ) ∫ G(v) e(−λv²) dv` with `G = (g ∘ x) · x'`, and only the **model** chirp needs an
expansion.  That model case is provable in Lean from Mathlib's complex Gaussian integral
(`integral_gaussian_complex`, `∫ e^{−bx²} = (π/b)^{1/2}` for `Re b > 0`):

* reference function `ψ₀(v) = e^{−πv²}`: `∫ ψ₀ e(−λv²) dv = (1 + 2iλ)^{−1/2}` exactly;
* division step: `G = G(0) ψ₀ + v H` with `H(v) = ∫₀¹ (G − G(0)ψ₀)'(sv) ds` (Hadamard);
* integration by parts: `∫ v H e(−λv²) = (4πiλ)^{−1} ∫ H' e(−λv²)`;
* iterating `K` times gives explicit main terms (computable in closed form) plus a remainder
  `(4πλ)^{−K} ∫ |H_K|`, with `H_K` controlled by derivatives of `G` via the Hadamard form.

This is the elementary proof of the model stationary-phase lemma, with explicit constants
and no Fourier analysis.  When it is in Lean, `HormanderSP` and `WindowHormander.lean` can
be deleted.  (They are not used by the conditional theorem; `row_assembly` only consumes a
window value and error.)  Note that this does not by itself discharge `ThreeTenLedger.hS`:
that still needs the per-row error accounting and the sums over `ν, n`.

**Lean status of §4.**
* `ThreeTen/ChirpModel.lean`: `integral_gauss_chirp` (exact Gaussian reference),
  `chirp_ibp` (one integration by parts on `ℝ`).
* `ThreeTen/ChirpExpansion.lean`: `chirp_peel` (one step `g = g(0)ψ₀ + v q`),
  `chirp_expansion` (the `K`-fold expansion for any peeling chain `g_{k+1} = q_k'`),
  `chirp_expansion_error` (error `≤ (4π|λ|)^{-K} ∫ |g_K|`), `hadamard_sub`
  (`φ(v) − φ(0) = v ∫₀¹ φ'(sv) ds`).
* `ThreeTen/HadamardChain.lean`: weighted Hadamard quotients `hadQ j f v = ∫₀¹ s^j f(sv) ds`
  with `(hadQ j f)' = hadQ (j+1) f'`; derivative towers; the chain `chainT G n` built from a
  smooth amplitude tower `G`; `chain_expansion` (all algebraic hypotheses discharged).
* `ThreeTen/HadamardL1.lean`: `∫_ℝ |hadQ j f| ≤ j⁻¹ ∫ |f|` (`j ≥ 1`, Fubini + `u = sv`);
  `ψ₀^{(k)} = P_k e^{−πv²}` (explicit polynomials) so all Gaussian derivatives are integrable;
  decay `q = φ/v → 0`.  Result: **`chain_expansion_explicit`** — for any amplitude tower `G`
  with integrable derivatives,
  `|∫ G e(−λv²) − (∑_{k<K} (4πiλ)^{-k} g_k(0)) γ(λ)| ≤ (4π|λ|)^{-K} M_K(G)`
  with the explicit majorant `M_0 k = ∫|G^{(k)}|`, `M_{n+1} k = M_n (k+2) + M_n 1 ∫|ψ₀^{(k+2)}|`
  (`chainMaj`), and `|g_k(0)| ≤ M_k 1`.  No hypotheses beyond smoothness and `L¹`.
* Still open for the model lemma: nothing structural; next is applying it — the amplitude
  `G = (χ φ ∘ x(v)) · x'(v)` in the normal-form variable, its tower and `L¹` norms in powers of
  `N`; then (Hadamard quotients are
  smooth, decay, and `∫ |g_K|` is bounded by derivatives of `G`), then evaluate the main
  terms `g_k(0)`.

## 5. Row-level pieces now in Lean (box-spline route)

`SmoothSBox` (S = closed-form Elem + truncated finite Fourier sum + explicit dual tail),
`ColumnPoisson` (Poisson in `a` for each frequency `n`), `RowSplit` (each Poisson row =
½ Re ∫A e(Fphase(nN,k)) + ½ ∫A cos(2π(kt − nN/t))), `NonStationary` / `FmRowBound` /
`AmpBounds` (first-derivative test; every non-stationary half-row is
`≤ 2Y/(2πk) + (Y−m)((1+2r)/k + 2nNY/(m³k²))/(2π)`).

**Caveat for the k-sum.**  The first-derivative bound is `O(Y/k)` per row, which is NOT
summable over `k`: its endpoint part `(|A(m)| + |A(Y)|)/(2πk)` sits on integers `t = m, Y`
where `e(kt) = 1` does not oscillate in `k`.  So the endpoint terms must be kept exactly
(Lemma A of order `J`, `osc_ibp_iter`, gives them in closed form plus an `O(k^{-J})`
remainder that IS summable) and summed over `k` in closed form — they recombine into the
Bernoulli/Euler–Maclaurin boundary terms of the column sum (`poisson_interval`'s
`(f(M) − f(m))/2` is the `J = 1` shadow of this).  `fm_row_ampR` is therefore a per-row
estimate, not the final k-summed bound.

## 6. Organizing the `k`-sum (design note)

Poisson in `a` (`gcol_poisson`) produces rows `R_k = 2∫_m^Y cos(2πkt) g_n(t) dt`, `k ≥ 1`,
whose sum converges only conditionally: integration by parts shows
`R_k = (endpoint terms)/k + O(k^{-2})`, with endpoint terms at integer `t = m, Y` where
`e(±kt) = 1`.  Three ways to organize this, in order of preference:

1. **Pair `±k` and sum the first-order endpoint terms in closed form.**  Writing
   `cos(2πkt) = (e(kt) + e(−kt))/2`, the first-order endpoint term at `t = Y` of the two
   halves is `A(Y) e(f(Y)) / (2πi) · [1/(f'(Y) − k) + 1/(f'(Y) + k)]`, `f'(Y) = nN/Y²`, and
   Mathlib's `Complex.cot_series_rep` sums it:
   `Σ_{k≥1} [1/(x−k) + 1/(x+k)] = π cot(πx) − 1/x`.  The remainders are `O(k^{-2})`,
   absolutely summable.  **Caveat:** `cot(π nN/Y²)` blows up when `nN/Y²` is near an integer —
   exactly the rows whose saddle sits at the boundary `a = Y`.  Those rows need the uniform
   (Fresnel) treatment of `3-10_finite_interval_bprocess.md` §2–3, or Lemma B (certified
   trapezoid) on the boundary band, as in the existing plan.
2. **Euler–Maclaurin of order `J` first** (`EulerMaclaurin.lean`), then Poisson only on the
   remainder `∫ g^{(J)} B̃_J`: endpoint terms become finitely many Bernoulli terms and the
   `k`-sum converges like `k^{-J}`.  But the stationary-phase rows then carry `g^{(J)}`,
   whose size grows like `(nN/t²)^J` near the saddle — this undoes the B-process gain, so it is
   only usable away from saddles.
3. **Smooth the `a`-cutoff at `Y`** (replace the sharp `a ≤ Y` by a smooth taper).  Changes
   the decomposition `R = 2(S − Corr) − Box + Mid` (the lens would need a matching taper), so
   it is a larger redesign.

Recommendation: (1), with the boundary band (rows with `dist(nN/Y², ℤ) ≲ polylog/√κ`) handled
by Lemma B / Fresnel.  Lean pieces needed next: (a) second-order IBP on `[m, Y]` with exact
first-order endpoint terms (`osc_ibp_iter` with `J = 2` for the concrete amplitude `ampR`);
(b) the `±k` pairing and `cot_series_rep`; (c) the band split by `dist(nN/Y², ℤ)`.
