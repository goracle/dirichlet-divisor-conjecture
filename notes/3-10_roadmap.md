# Roadmap: the `N^{3/10}` Hoying-sum theorem in Lean (`DirichletDivisor/ThreeTen/`)

Status as of 2026-12-09.  This file is the map for finishing the formalization.  Each open item
is a **work package (WP)** with a precise target statement, its inputs, and the files it lives in,
so that it can be picked up independently (by Claude, GPT, or by hand).

Convention: "green" = builds; "written" = pushed, not yet built.  Classical, well-established
inputs not in Mathlib may be assumed (repo convention), e.g. Lenstra–Pomerance factoring.

---

## 0. The top-level theorem and how it reduces

`Conditional.lean` (green): `ThreeTenData.correct_and_fast` — for `n + 1 ≥ N0`,
`a(n) = round Â(n)` and the total cost is `≤ C_ε N^{3/10+ε}`.  It is proved **from the fields**
of two structures:

* `ThreeTenLedger` (`Ledger.lean`, green) — correctness.  Exact identity
  `R(N) = 2(S − Corr) − Box + Mid` is proved (`R_exact_decomp`); the fields are the per-source
  errors, each `≤ 1/N`, and the budget `13/N < 1/4` is proved.
* the cost model of `ThreeTenData` — the exponent `3/10` is *derived* (`Exponents.lean`,
  `Costs.lean`), the fields say how work is counted.

So the theorem is finished when every field is discharged.  The fields:

| Field | Meaning | Status |
|---|---|---|
| `hS` | `|cS − S| ≤ eElem + eBproc + eEnd + eTail + eBlock` (B-process) | **open — main work, §2** |
| `hCorr` | `|cCorr − Corr| ≤ eQuad` | reduced to per-value defect accuracy (`CorrQuadrature`, written); WP-C |
| `hMid` | `|cMid − Mid| ≤ eMid` (lens `a, b > Y` via the low forest) | **open — structural, §4** |
| `b*` | each `e* ≤ 1/N` | follow from §2–§4 parameter choices |
| `hhigh, hlow, hend, helem, hcorr` | cost model | modelling fields; WP-K |
| `hfactor` | factoring in `N^{o(1)}` | classical (allowed) |

---

## 1. What is already in place (by layer)

### 1a. Decomposition and ledger (green)
`Hyperbola`, `Ledger`, `CorrWindow`, `SmoothDefect`, `BernoulliReal`, `FourierB2`, `Exponents`,
`Cone`, `Costs`, `LowSide`, `Conditional`, `EulerMaclaurin`.

### 1b. Smoothing measure = box spline (written)
* `BoxSpline`: `CompactMeanZero` closed under convolution; uniform law; box spline of radius
  `r h`; `m₂ = r h²/3`.
* `BoxSplineFourier`: `ψ̂ = sinc^r`, sine moments vanish; `oscS_boxSpline` ((3.2) for the box
  spline, no hypotheses).
* `DualTail`: `|Σ_{n>M} n⁻² cos θ_n sinc(2πnh/a)^r| ≤ (a/(2πhM))^r / M`.
* `SmoothSBox`: `S = elemBox + oscTrunc M + tail`, `elemBox` closed form, tail explicit.

### 1c. Model stationary phase, no Hörmander (green/written)
* `ChirpModel` (green), `ChirpExpansion`, `HadamardChain` (green), `HadamardL1` (written):
  `chain_expansion_explicit` — `|∫G e(−λv²) − (Σ_{k<K} s^k g_k(0))γ(λ)| ≤ (4π|λ|)^{-K} M_K(G)`,
  `M` = `chainMaj` (explicit recursion in `∫|G^{(j)}|` and Gaussian constants).
* `WindowNormalForm` (GPT, written): global substitution `x = X(v)`, exact phase,
  `window_normal_form`.

### 1d. Rows of the B-process (written)
* `ColumnPoisson`: Poisson in `a` for each frequency `n` (column function `g_n`).
* `RowSplit`: row = `½ Re ∫A e(Fphase(nN,k))` + `½ ∫A cos(2π(kt − nN/t))`.
* `NonStationary`, `FmRowBound`, `AmpBounds`: first-derivative test; per-row bound for the
  non-stationary half (`O(Y/k)` — not `k`-summable alone, see §2 WP-B3).
* `LemmaAData`: Lemma A chains defined by `deriv`, all hypotheses from smoothness.
* `RowAssemblyModel`, `RowModel`, `RowBox`: interior-saddle rows (`row_box`).
* `RowNoSaddle`: rows with the saddle outside the range.
* `RowBand`: saddle near `Y` — Lemma A + certified trapezoid.
* `PairedEndpoints`, `EndpointPairing`: paired first-order endpoint terms sum to
  `Φ/(2πi)(π cot πx − 1/x)`, `x = nN/Y²`.

### 1e. Correction (written)
* `CorrQuadrature`: `hCorr` from per-value accuracy `η`, error `≤ Y(2L+1)η`.

**Cleanup once the build is green:** delete `StationaryPhaseInput.lean` and
`WindowHormander.lean` (Hörmander scaffolding, now unused).

---

## 2. `hS` — the B-process (main remaining work)

Pipeline (all identities exact; errors explicit):

```
S  = elemBox + oscTrunc M + tail(M)                         [SmoothSBox, done]
oscTrunc = −(2π²)⁻¹ Σ_{n≤M} n⁻² Σ_{a≤Y} g_n(a)              [regroup, WP-B1]
Σ_{a≤Y} g_n(a) = g_n(1) + ∫_1^Y g_n + boundary/2 + Σ_k R_{n,k}   [ColumnPoisson, done]
R_{n,k} = ½ Re(stationary half) + ½(non-stationary half)    [RowSplit, done]
each half = endpoint terms + window/band + remainder        [RowBox/RowNoSaddle/RowBand, done]
Σ_k endpoint terms (paired)  = closed form (cot)            [EndpointPairing, first order done]
```

Parameters (from `notes/3-10_conditional_case.md`, `3-10_stationary_phase_order.md`):
`L = N^{3/10}` (smoothing radius = `r h`), `Y = N^{11/30}`, `Q = N/Y² = N^{4/15}`,
`M ≈ N/h² · polylog` (frequency cutoff from `sinc^r` decay), `K ≥ 5` stationary-phase orders
(gain per order `≤ N^{-19/60}`, endpoint/dual size `≈ N^{5/12}`).

### WP-B1 — Regroup `oscTrunc` by frequency (easy)
Target: `oscTrunc h r N Y M = −(2π²)⁻¹ Σ_{n ∈ range (M+1)} n⁻² Σ_{a ∈ Ioc 0 Y} gcolR h r N n a`
(swap the finite sums; use `oscInner_eq_gcol`; the `n = 0` term vanishes since `1/0² = 0`).
File: new `OscRegroup.lean` importing `SmoothSBox`, `ColumnPoisson`.

### WP-B2 — Column sum = Poisson with the `a = 1` term split off (easy)
Target: for `n ≥ 1`, `Y ≥ 2`:
`Σ_{a∈Ioc 0 Y} g_n(a) = g_n(1) + Σ_{a∈Ioc 1 Y} g_n(a)` and the latter by `gcol_poisson` with
`m = 1`.  Then `HasSum` over `k` of the rows.  Note `g_n(1)` is super-polynomially small
(`sinc(2πnh)^r`, `h ≥ N^{3/10}/r`): prove `|g_n(1)| ≤ (2πnh)^{-r}`.

Companion audit: `notes/3-10_wp_b1_b2_audit.md` records the exact finite-sum bridge, the `n = 0` edge case, the Poisson endpoint half-weights, and the first-column bound.

### WP-B3 — Lemma A remainders and endpoint corrections (medium–hard)
Target: on a no-saddle piece `[a, b]`, start with `J = 2` from `row_nosaddle_*` to expose
`q₀ = φ/(2πi F')`, `q₁ = −(q₀)'/(2πi F')`, and `h₂ = −q₁'`; for the final absolute budget, extend the non-stationary `F_m` half to `J = 5`.
Needed: `|q₁| ≤ C₁(φ, φ')/F'²` and `∫|h₂| ≤ C₂/k²`-type bounds for `φ = ampR`, `F' = x ∓ k`
(or `c/t² − k`).  These give the `k`-summable remainder.  The first-order endpoint terms are
summed in closed form by `paired_first_endpoint` (done); the second-order ones are `O(k⁻²)`
and summed absolutely for each fixed row.
Inputs: `AmpBounds` (`|A'| ≤ 1+2r`), plus `|A''|` (to prove: `≤ C r² / t`).

Companion audit: `notes/3-10_wp_b3_audit.md` derives the exact `A''` formula, the generic `h₂` bound, and a high-order derivative strategy. Important budget correction: `J = 2` proves summability, but its absolute bound on the `F_m` half is only `N^{-4/15+o(1)}` after summing `k,n`, not `1/N`. A `J = 5` remainder is the natural target: its bound is `N^{-16/15+o(1)}`. The paired endpoint terms `q₀,…,q₄` can be evaluated using derivatives of `π cot(πx) − 1/x`, generalizing `paired_first_endpoint`; the upper endpoint resonance is the existing band, and the lower endpoint resonance is killed by sinc damping. For the stationary `Fphase` half, keep the actual gap `κ_gap = |F'|` rather than replacing it uniformly by `k`.

### WP-B4 — Cutoff-free incomplete chirp and global L¹ symbol bound (hard; the analytic heart)
The compact-window implementation in RowBox.lean is not yet quantitatively usable: the Jacobian gives G the scale x₀², and a cutoff of width Δ=x₀δ costs δ^{-j} in its j-th derivative. At the prescribed Δ ≍ polylog/√κ, λδ² is only polylogarithmic, so the derivatives cancel the polynomial λ^{-K} stationary-phase gain.

Preferred replacement: notes/3-10_incomplete_chirp_expansion.md. For the exact Morse coordinate X=x₀z(v), set
\[
g_{\alpha,r}(v)=z(v)z'(v)\operatorname{sinc}(\alpha/z(v))^r,\qquad
G(v)=x₀^2g_{\alpha,r}(v),\qquad
\alpha=2\pi h\sqrt{nk/N}.
\]
On the finite product cutoff nk ≤ M_prod ≍ N/h², α=O(1). The key target is the global symbol lemma
\[
\int_{\mathbb R}|g_{\alpha,r}^{(m)}(v)|\,dv\le C_{m,C}r^m
\quad(m\ge4,\ r\ge m,\ 0\le\alpha\le C).
\]
The tail calculation is explicit: at +∞, zz'=2v³+4v+O(v^{-1}) and sinc(α/z)^r=1+O(rα²v^{-4}), so derivatives of order ≥4 are integrable; at −∞, zz'=O(|v|^{-5}), and splitting at α/z=1 bounds all fixed derivatives by O(r^m|v|^{-5-m}).

With this lemma, the divided-difference recurrence (2.1) applies to the entire transformed interval [v_1,v_Y], without compact cutoff or artificial split points. Its remainder is O_K(x₀²r^{2K}λ^{-K}); summing n^{-2} over k≥Qn gives O_K(r^{2K}N^{1-19K/30}), so K=4 is below 1/N. The non-stationary F_m half remains under WP-B3 J=5, with error N^{-16/15+o(1)}.

What remains after the symbol lemma is not an error estimate but endpoint accounting: evaluate the genuine q_j corrections at t=1,Y, including the incomplete Fresnel factor, and prove their total evaluation cost fits eBproc/eEnd. The lower endpoint still uses sinc damping; the upper endpoint is represented exactly by the incomplete Fresnel interval. No claim that the whole hS field is proved follows until these endpoint sums are handled.

Formalization order:
1. Prove smoothness of q_f=(f-f(0))/v at zero and the exact one-step / K-fold identities.
2. Prove the global symbol lemma for g_{α,r} (uniform in the full product cutoff), then the T^K L¹ bound by Fubini.
3. Prove the summed whole-interval remainder at K=4.
4. Evaluate and cost the genuine endpoint q_j corrections; combine the lower endpoint with the sinc-damping estimate and the upper one with the finite-interval Fresnel evaluator.

Companions: notes/3-10_wp_b4_audit.md records why the compact cutoff fails; notes/3-10_incomplete_chirp_expansion.md contains the global tail estimate and conditional exponent sum.

### WP-B5 — Endpoint correction evaluation and parameter closure (re-scoped)
The earlier row classifier (row_nosaddle_*, row_box, row_band) is the existing compact-window architecture. If WP-B4's global whole-interval recurrence is proved, no stationary-side saddle-inside/outside/Y-band classifier is needed: the interval Fresnel factor handles all endpoint positions. The stationary contribution then consists of the finite-interval main term plus its q_j endpoint corrections.

WP-B5 is therefore narrowed to:
* prove the product cutoff nk ≤ M_prod ≍ N/h² uniformly gives α=O(1);
* use the exact decomposition in `notes/3-10_chirp_endpoint_accounting.md`: every transformed endpoint coefficient is the ordinary Lemma A coefficient plus an explicit finite central correction built from `G^(2ℓ)(0)` and odd powers of `v_T`;
* prove the combined endpoint weights are smooth through `v_T = 0` and fit the finite high-cone block evaluator (do not estimate the two singular pieces separately);
* prove the t=1 corrections are killed to the required budget by sinc damping;
* include the t=Y incomplete Fresnel and q_j corrections in the finite high-cone evaluator, with total cost charged to eBproc/eEnd.

At T=Y the ordinary Lemma A pieces can be paired by cotangent derivatives; the remaining central corrections are in the same endpoint phase. At T=1 they must be combined with the lower incomplete-Fresnel tail before applying sinc damping.

The RowBand trapezoid cost and the N^{1/15} stationary boundary-band count become unnecessary only after these statements are proved. Until then, keep the existing row files intact; do not delete them.

### WP-B6 — Sum over `k` and `n`, define `cS`, discharge `hS` (medium, bookkeeping)
Target: the ledger field `hS` with
`eElem` = 0 (elemBox is exact), `eTail` = DualTail bound, `eBproc` = Σ window majorants +
Lemma A remainders, `eEnd` = band trapezoid errors, `eBlock` = block-evaluation error (WP-K).
Each `≤ 1/N` by the parameter choices (`K ≥ 5`, `J ≥ 2`, `M`, `η`).

---

## 3. `hCorr` (WP-C, easy–medium)

`CorrQuadrature.hCorr_of_quadrature` reduces it to: an evaluator `Ehat n m` with
`|Ehat − E(N − m)| ≤ η`, `η ≤ 1/(N Y (2L+1))`.  For the box spline, `E` is an explicit
piecewise polynomial (B-spline / Irwin–Hall): `E(u) = ∫(u+t)₊ dψ − u₊`.
Target options:
* (exact) prove the closed form of `E` for `boxSpline h r` by induction on `r`
  (`E_{r+1}(u) = ∫ E_r(u + s) dU_h(s)` + the ramp's convolution), then `η = 0`;
* (numeric) keep `Ehat` abstract — it is an algorithmic output — and only require the accuracy
  hypothesis.  This already discharges `hCorr` structurally.

---

## 4. `hMid` — the lens via the low forest (structural; hardest non-analytic item)

`Mid = rect N Y ⌊N⌋ Y ⌊N⌋` (pairs with `a, b > Y`).  Claim: it equals the low-forest sum of the
weighted Sladkey recursion cut at `m ≤ P`, `P = N^{4/15}`
(`notes/3-10_low_forest_real_recursion.md` — exact partition verified numerically;
`3-10_conditional_case.md` §5.1 — the correction-specific identity is open).
Lean pieces available: the Sladkey development (`DirichletDivisor/Sladkey/*`, survival
assembly), `LowSide.lean` (cost charge).
Target: `hMid` with `cMid` := the forest evaluator's output and `eMid = 0` (exact), via a
prefix-closed partition lemma: every lattice pair in the lens lies in exactly one low leaf.
This is a combinatorics-of-Farey-trees statement; it should be stated and proved in the Sladkey
files' language.  **Needs a precise mathematical statement first** — write
`notes/3-10_lens_partition.md` before Lean.

---

## 5. Cost model (WP-K, modelling)

`hhigh`: block evaluator over dyadic shells (`3-10_conditional_case.md` (4.8)–(4.10));
`hlow`: from `lowSide_charge_at_balance` (proved); `hend`: band rows `N^{1/15}` (WP-B5 count);
`helem`: polylog (elemBox closed form); `hcorr`: `card_window_le` (proved).
These are statements about the algorithm; formalizing an operational cost semantics is out of
scope — keep them as fields, but cross-reference each to the lemma that justifies its shape.

---

## 6. Suggested order

1. **Build** everything written; fix errors; delete Hörmander files.
2. WP-B1, WP-B2 (easy, unblock the summation skeleton).
3. WP-B3 (amplitude second derivative + second-order endpoints).
4. WP-B5 (classifier) with abstract error budgets, then WP-B6 skeleton with the errors as
   hypotheses — this produces `hS` conditional only on WP-B4's numeric bounds.
5. WP-B4 (window majorant sizes) — the analytic heart.
6. WP-C exact closed form (optional), §4 lens statement in notes, then Lean.

## 7. Pitfalls (Lean, collected)

* `∫ x in a..b, body` swallows a following `+`/`−`: parenthesize integrals.
* `rw [foo (by tac)]` runs `tac` on metavariables: use `(show … from …)` / `(show … by …)`.
* Elaborate `HasDerivAt.comp` standalone before ascribing a type.
* Mathlib names: `integral_finsetSum`, `le_or_gt`, `HasDerivAt.fun_pow` / `.fun_inv` for lambda
  forms (plain `.pow`/`.inv` give `f ^ n` / `f⁻¹`).
* `field_simp` may close the goal: use `first | (field_simp; ring) | field_simp`.
* `push Not`, never `push_neg`; never name anything `H`.
* Module headers: Mathlib-importing files use `module` / `public import` / `@[expose] public section`.
* Name clashes: `CompactMeanZero.integrable_sq` exists in `BernoulliReal` (BoxSpline uses
  `integrable_t_sq`); `WindowNormalForm` defines top-level `r`, `X`, `X'`, `vmap` in the
  `ThreeTen` namespace — use other binder names where a global would be confusing.
