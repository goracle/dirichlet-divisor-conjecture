# Roadmap: the `N^{3/10}` Hoying-sum theorem in Lean (`DirichletDivisor/ThreeTen/`)

Status as of 2026-12-14.  This file is the map for finishing the formalization.  Each open item
is a **work package (WP)** with a precise target statement, its inputs, and the files it lives in,
so that it can be picked up independently (by Claude, GPT, or by hand).

**Build (2026-12-14): green, no `sorry`/`admit` anywhere in `ThreeTen/` or the rest of the
tree.** Since the 2026-12-09 pass recorded below, two things happened that this file did not
yet record:

* `ThreeTen/README.md` (2026-12-10) documents a second, evaluator-aware specification,
  `Arch.lean`, meant to **replace** the `Conditional.lean`/`ThreeTenLedger` path described in
  §0–§1 below. It decomposes `cMid` into low-forest + balanced-dual evaluator outputs (so
  `hMid` is no longer a free field on that path) and ties every evaluator's `CostBound` to an
  explicit `Finset` of calls (`CostPlan.lean`'s `CountedPlan`), via `BlockPlan`, `BalancedPlan`,
  `CorrectionPlan`, `LowForestPlan`, `SSidePlan`. §0's table and §1's "already in place" list
  below describe the *older* `Conditional.lean` path only; see `ThreeTen/README.md` for the
  current architecture table and the six numbered obligations under "What is still assumed"
  there (I1–I3, evaluator costs). The §4 counterexample (do not tile the lens by the `m ≤ P`
  forest) still applies on both paths.
* A new `Reciprocal*.lean` line (11 files, added 2026-12-12, all green, imported into the main
  `DirichletDivisor.lean`) is a candidate concrete instance of the open `FastBlocks` primitive
  that `BalancedPlan.lean`/`BlockPlan.lean` currently assume by name. See new §2a.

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
| `hCorr` | `|cCorr − Corr| ≤ eQuad` | reduced to per-value defect accuracy (`CorrQuadrature`, green); WP-C |
| `hMid` | `|cMid − Mid| ≤ eMid` (lens `a, b > Y` via the low forest) | **open — structural, §4** |
| `b*` | each `e* ≤ 1/N` | follow from §2–§4 parameter choices |
| `hhigh, hlow, hend, helem, hcorr` | cost model | modelling fields; WP-K |
| `hfactor` | factoring in `N^{o(1)}` | classical (allowed) |

---

## 1. What is already in place (by layer)

### 1a. Decomposition and ledger (green)
`Hyperbola`, `Ledger`, `CorrWindow`, `SmoothDefect`, `BernoulliReal`, `FourierB2`, `Exponents`,
`Cone`, `Costs`, `LowSide`, `Conditional`, `EulerMaclaurin`.

### 1b. Smoothing measure = box spline (green)
* `BoxSpline`: `CompactMeanZero` closed under convolution; uniform law; box spline of radius
  `r h`; `m₂ = r h²/3`.
* `BoxSplineFourier`: `ψ̂ = sinc^r`, sine moments vanish; `oscS_boxSpline` ((3.2) for the box
  spline, no hypotheses).
* `DualTail`: `|Σ_{n>M} n⁻² cos θ_n sinc(2πnh/a)^r| ≤ (a/(2πhM))^r / M`.
* `SmoothSBox`: `S = elemBox + oscTrunc M + tail`, `elemBox` closed form, tail explicit.

### 1c. Model stationary phase, no Hörmander (green)
* `ChirpModel` (green), `ChirpExpansion`, `HadamardChain` (green), `HadamardL1` (green):
  `chain_expansion_explicit` — `|∫G e(−λv²) − (Σ_{k<K} s^k g_k(0))γ(λ)| ≤ (4π|λ|)^{-K} M_K(G)`,
  `M` = `chainMaj` (explicit recursion in `∫|G^{(j)}|` and Gaussian constants).
* `WindowNormalForm` (GPT, green): global substitution `x = X(v)`, exact phase,
  `window_normal_form`.

### 1d. Rows of the B-process (green)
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

### 1e. Correction (green)
* `CorrQuadrature`: `hCorr` from per-value accuracy `η`, error `≤ Y(2L+1)η`.

**Build status (2026-12-09 late):** every file in §1 is **green**.  The Hörmander scaffolding
(`StationaryPhaseInput.lean`, `WindowHormander.lean`) has been deleted; the interior window
goes through the model chirp only.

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

**Lean progress (2026-12-14, written, not yet built):** formalization steps 1–2 and the composition half of 3 are in `ThreeTen/FiniteChirp.lean` (`finite_chirp_peel`, `finite_chirp_expansion` = (2.1), `norm_finite_remainder_le_L1`), `FiniteChirpL1.lean` (`integral_norm_chainF_le` = (4.9), `finite_chirp_remainder_G_le`: whole-interval remainder `≤ (4π|λ|)^{-K} · hadNorm K 0 · ∫‖G^{(2K)}‖` from integrability of all `G^{(k)}` alone) and `FiniteChirpCoeff.lean` (`chainF_coeff` = (2.2)). Still open in WP-B4: the global symbol lemma (4.8) that supplies `∫‖G^{(2K)}‖ ≲ x₀² r^{2K}` and the Fubini-free integrability hypotheses, then endpoint accounting (WP-B5).

Companions: notes/3-10_wp_b4_audit.md records why the compact cutoff fails; notes/3-10_incomplete_chirp_expansion.md contains the global tail estimate and conditional exponent sum.

### WP-B5 — Endpoint correction evaluation and parameter closure (re-scoped)
The earlier row classifier (row_nosaddle_*, row_box, row_band) belongs to the compact-window architecture. If WP-B4's global whole-interval recurrence is proved, no stationary-side saddle-inside/outside/Y-band classifier is needed: the incomplete Fresnel factor handles all endpoint positions. The remaining job is the genuine t=1,Y endpoint package.

Use `notes/3-10_chirp_endpoint_accounting.md`:
* The Hadamard quotient API already in HadamardChain/HadamardL1 gives \(q_j=H_0H_2\cdots H_{2j}G^{(2j+1)}\) and \(T^KG=H_1H_3\cdots H_{2K-1}G^{(2K)}\). Thus the derivative recurrence and L1 control need only a finite composition lemma, not new improper-integral machinery.
* For K=4, q_0,q_1,q_2 must be evaluated; q_3 and the global remainder are below \(1/N\). For j≥1, their absolute high-cone totals are bounded by \(r^{2j+1}N^{11/30-19j/30}\): j=1 gives \(N^{-4/15+o(1)}\), j=2 gives \(N^{-9/10+o(1)}\), and j=3 gives \(N^{-23/15+o(1)}\). This bound does not apply to q_0 because G' grows quadratically at +∞.
* The exact q_0,q_1,q_2 central corrections are
  \[
  R_0=sG(0)/v,\quad
  R_1=s^2(G''(0)/(2v)-G(0)/v^3),\quad
  R_2=s^3(G^{(4)}(0)/(8v)-G''(0)/(2v^3)+3G(0)/v^5).
  \]
  Add these to the ordinary Lemma A coefficients before evaluation; the separate pieces have poles at \(v=0\), but their sums are smooth.
* At T=Y, the exact Fresnel coordinate is `u_Y=√(2Y)(√k−√(Qn))`; the band `|u_Y|≤(log N)^A` contains at most one integer k per n, since `√(Qn/Y)≤N^{-1/60}`. Evaluate the combined q_0,q_1,q_2/Fresnel package directly there, total `N^{1/15+o(1)}` work. Off-band, the Fresnel-tail expansion cancels the central corrections `R_0,R_1,R_2` term-by-term, leaving the ordinary Lemma A coefficients `B_0,B_1,B_2` plus the complete-saddle term when `u_Y>0`; the B_j pair with F_m by cotangent derivatives and the complete saddle is the existing interior dual. The remaining proof is the uniform Fresnel-tail remainder bound and certified evaluation cost on the one transition row per n.
* At T=1, the entire lower Fresnel/q_j package is exactly `-∫₀¹ A(t)e^{2πiF₊(t)}dt` plus the already-budgeted K=4 remainder. On the product cutoff, `x₀²=nN/k≥n²h²/C₀`, so `F₊'(t)≥nN/(2t²)` on `0<t≤1`. With `B=2πnh`, `|A^(m)(t)|≪ₘ r^m B^{m-r}t^{r+1-2m}`; five Lemma A steps give `O(r^5(nN)^{-1}(2πnh)^{-r})`, super-polynomially small. This handles the central `G(0)/v₁` correction without estimating it separately.

The high-cone evaluator must include these combined q_0,q_1,q_2 endpoint weights with uniform analytic/bit-complexity bounds and charge them to eBproc/eEnd. This block-evaluation bound, especially uniformity through \(v_Y=0\) and the lower-tail cancellation at T=1, is the main remaining WP-B5 proof obligation. Smoothness alone is not a cost bound.

The RowBand trapezoid cost and the \(N^{1/15}\) stationary boundary-band count become unnecessary only after these statements are proved. Until then, keep the existing row files intact; do not delete them.

### WP-B6 — Sum over `k` and `n`, define `cS`, discharge `hS` (medium, bookkeeping)
Target: the ledger field `hS` with
`eElem` = 0 (elemBox is exact), `eTail` = DualTail bound, `eBproc` = Σ window majorants +
Lemma A remainders, `eEnd` = band trapezoid errors, `eBlock` = block-evaluation error (WP-K).
Each `≤ 1/N` by the parameter choices (`K ≥ 5`, `J ≥ 2`, `M`, `η`).

---

## 2a. `FastBlocks` — the reciprocal quadratic block algorithm (new, 2026-12-12)

`BalancedPlan.lean`/`BlockPlan.lean` prove the *call-count* half of the balanced evaluator's
cost (`≤ 3N^{3/10}(log₂M+1)` at the default degree-6 exponents, general `N^{1/14}M^{4/7}`),
but the *per-call* primitive `FastBlocks` — "one block of degree-`d` moments costs `N^{o(1)}`"
— is still a named hypothesis, not a theorem. The 11 new files
(`ReciprocalMomentTable`, `ReciprocalKeyCount`, `ReciprocalBlockParameters`,
`ReciprocalEnvelopeParameters`, `ReciprocalEnvelopeApproximation`, `ReciprocalShellApproximation`,
`ReciprocalTaylorTail`, `ReciprocalBlockErrorLedger`, `ReciprocalDyadicFamily`,
`ReciprocalDyadicCost`, `ReciprocalFrequencyBands`) are a first concrete attempt to *prove* a
`FastBlocks` instance rather than assume it, for a **degree-2** (reciprocal-quadratic) block
algorithm. `ReciprocalEnvelopeApproximation` and `ReciprocalMomentTable` are also imported by
the (separate, non-`ThreeTen`) `CubicEnvelope.lean`, so this is shared machinery with the
cube-root track, not `ThreeTen`-only.

What the phase is: for a block `a = B + Kt`, `hN/(B+Kt) = hN/B + c₁t + c₂t² + R(t)`; rounding
`c₁, c₂` to integers gives a reusable quadratic-phase table per block, with an explicit
geometric/Taylor remainder.

**Closed by these files, on the balanced shells `H N^{1/4} ≤ X ≤ B` (`H = ⌊N^{1/18}⌋+1`,
`R_N = N^{1/4}`):**
* the per-sample and per-block table/Taylor approximation error, aggregated over harmonics
  `1 ≤ h ≤ H` and an arbitrary admissible family of blocks with distinct columns, down to
  `≤ 1/N` (`ReciprocalBlockErrorLedger`, with the explicit geometric/Taylor orders fixed in
  `ReciprocalTaylorTail`: 8th-order geometric truncation + `O(log N)` Taylor order, each
  contributing `N^{-2}`);
* an explicit admissible dyadic family of blocks covering columns `[X₀, Y]` with `X₀ = ⌈H R_N⌉`
  (`ReciprocalDyadicFamily`), and its block/query count, `≤ 6N^{11/36}(log₂ Y+1)` plus
  `≤ 3N^{11/36}` uncovered columns below `X₀` (`ReciprocalDyadicCost`) — i.e. an **11/36**
  exponent budget for this particular degree-2 scheme, not yet `3/10` or the `1/14, 4/7`
  generic degree-6 numbers in `BalancedExponents`.

**Still open (named explicitly in the files' own doc comments):**
* the cost of *evaluating* the `D+1` moments of each block — `ReciprocalDyadicCost`'s own
  header says this "is not counted here; it remains a separate obligation." Until it is, this
  line does not yet give a `FastBlocks` instance, only its accuracy and query-count halves.
* `ReciprocalFrequencyBands` is bookkeeping only (dyadic splitting of `n ∈ (H, M]`, band-width
  sum `≤ 2Y/H`); "the analytic per-band Poisson/Gevrey identity is *not* proved" there.
* None of the 11 files is wired into `BlockPlan.blockIndex`/`BalancedPlan.planCostReal` yet —
  there is no `Arch.BalancedEvaluator` instance built from this reciprocal scheme. Doing so
  (and reconciling the `11/36` exponent here against the `9/28`/`3/10` targets in
  `BalancedExponents.lean`) is the natural next step before claiming this discharges
  `FastBlocks` for the balanced evaluator.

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

## 4. `hMid` — the lens via weighted Sladkey recursion (structural; cost open)

`Mid = rect N Y ⌊N⌋ Y ⌊N⌋` (pairs with `a,b>Y`). The exact weighted Sladkey recursion on the lens gives the right candidate for `cMid`; with its correctness theorem instantiated on the top regions `x₄>Y`, one can take the **uncut** lens recursion and set `eMid=0`.

The proposed shortcut R1′ is false. `notes/3-10_lens_partition.md` §8 gives an exact counterexample at
\[
N=10^{30},\quad Y=10^{11},\quad P=N^{4/15}=10^8.
\]
A genuine top-level lens root has \(a_1=99\,999\,999\), \(a_2=99\,999\,998\), and \(x_4=100\,000\,000\,500>Y\). Its descendant at depth two has Farey products
\[
p=399\,999\,994,\qquad q=899\,999\,985,\qquad m=\min(p,q)=399\,999\,994>P,
\]
dimensions \(w=13,h=21\), and split data \(u_4=4,v_4=5,v_5=3,u_7=8,v_6=9\). It therefore branches with \(m>P\). The finite tests through \(N=10^{13}\) saw only leaf cut nodes, but that is not a universal property.

**Do not formalize `lens_branch_small`** and do not use the binary-tree leaf count to justify `hlow`. The remaining options are:
1. Prove a direct \(O(N^{3/10+o(1)})\) cost bound for the **full uncut lens recursion**, including these high-product branch nodes and all their descendants.
2. Find a slope-dependent/larger cutoff \(P_{\rm lens}\), prove a corresponding branch theorem, and separately charge every cut subtree.
3. Restructure the \(hS/hMid\) ledger under the dual-accounting reading R2, after proving the required exact overlap identity.

The current `lowSide_charge_at_balance` only charges the forest with \(m\le P\); it does not imply any of these full-lens cost bounds. Thus \(hMid\) can be exact with the uncut recursion, but the cost field `hlow` is open again until one of the three routes is proved.


---

## 5. Cost model (WP-K, modelling)

`hhigh`: block evaluator over dyadic shells (`3-10_conditional_case.md` (4.8)–(4.10));
`hlow`: only the `m≤P` pruned-forest charge is proved; the full lens recursion cost is **open** after the §4 counterexample; `hend`: band rows `N^{1/15}` (WP-B5 count);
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
7. On the `Arch.lean` evaluator path specifically: close the per-block moment-evaluation cost
   in §2a to turn the reciprocal scheme into an actual `FastBlocks` instance, then wire it into
   `BlockPlan.blockIndex`/`BalancedPlan.planCostReal`; separately, work the six numbered
   obligations (I1–I3, evaluator costs) listed under "What is still assumed" in
   `ThreeTen/README.md`.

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


## 8. Status flag (2026-12-09, after lens tests)

The lens (`hMid`) is a research question, not a formalization task: lens branching nodes have
smaller products up to `≈ 0.08 N^{1/3}`, exceeding `P = N^{4/15}` for `N ≳ 10¹⁶·⁵`
(`notes/3-10_lens_partition.md` §8–9).  The `3/10` exponent for the lens requires the dual side
to absorb the lens's high-`m` part (frequency pairs with `k/n ∈ [1, Q]`, `nk > P`), whose
block-evaluation cost has not been derived.  Prioritize settling this mathematically before
further Lean on `hMid`/`hlow`; `hS` (the `S` side) proceeds independently.


### 8.1 Bespoke dual-phase route opened (2026-12-09)

A new exploratory note, notes/3-10_lens_bespoke_phase.md, records exact product regrouping,
the rank-one Hessian of \(2\sqrt{Nnk}\), and a formal one-variable Poisson transform to the
rational phase \(e(Nn/\ell)\). It gives two arithmetic targets: compress the resulting
Farey-fraction sum, or exploit the conormal transform concentrated near \(rs=N\).
This is a research direction only; it does not prove R2 or improve the current conditional
Li-table exponents. Do not start Lean on the lens until the exact cut-cell identity and a
complete cost theorem exist.

**Audit (Claude, 2026-12-09):** `notes/3-10_lens_bespoke_audit.md` — the rational-phase/Farey
transform of the balanced dual is the inverse B-process and returns exactly the primal lens
column sum; no compression.  Recommendation: retarget the proven theorem to `N^{9/28+o(1)}`
(rebalanced architecture, `3-10_lens_partition.md` §10.3); keep `3/10` as a conjecture whose
obstruction is beating Li's table on the balanced region.
