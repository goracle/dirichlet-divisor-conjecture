> **Historical architecture note (2026-12-15):** This README records the earlier column-Poisson / stationary-row and evaluator-aware lens development. It is retained as mathematical infrastructure and historical context, not as the current algorithm roadmap. The active direct frequency-localized method is organized under `../FrequencyLocalized/` and specified in `notes/3-10_roadmap.md`. The lens-transfer and quartic-dual-table route are retired; do not extend them as part of the current (3/10) plan.

# `ThreeTen/` — Lean formalization of the `N^{3/10+o(1)}` route

Target: `A_n = R(n+1)` (Hoying sum / first Riesz mean; `D(N)` follows from it), via the
partial-Riesz + box-spline architecture of `notes/3-10_*.md`.  Repo convention: classical
inputs not in Mathlib (Lenstra–Pomerance factoring, DLMF-type bounds) are hypotheses;
**open research obligations are also hypotheses, and are labelled "Open" in the source.**

## Files (dependency order)

| file | content | status |
|---|---|---|
| `Exponents.lean` | §6 balance: four cost exponents meet at `3/10` at `(λ,y) = (3/10, 11/30)`, uniquely; `max ≥ 3/10` always; `4/15` unreachable by tuning; side margins | proved |
| `BalancedExponents.lean` | fifth exponent: balanced dual region `N^β M^γ`. With Li's `N^{1/22}M^{17/22}` the optimum is `9/28`; `3/10` iff `β + (2/5)γ ≤ 3/10`; needed saving over Li `δ ≥ 3/55`; free degree-`d` blocks force `(d+3)/(4d+6)` (so `d ≥ 6`); full-key tables force `6/19` (cost-model statements, not lower bounds against arbitrary algorithms) | green |
| `BalancedPlan.lean` | the balanced evaluator's cost field **derived**: `planCostReal` (cost of `BlockPlan.blockIndex`), `costBound_planCostReal` proves `CostBound (eBal (1/14) (4/7) λ)` from the proved call count + `FastBlocks` only; `balancedEvaluatorOfPlan` builds an `Arch.BalancedEvaluator` with that cost (only `accuracy` still data); `threeTen_of_plan` | unbuilt |
| `CorrectionPlan.lean` | `CorrPlan`: correction evaluator as a counted call set (one call per window integer). `output` and `cost` are sums over the same `window`; `cost_le : cost N ≤ N^λ(3 fc N)` **proved** from `card_window_le`; `toEvaluator` fills `Arch.CorrectionEvaluator`; `hCorr` discharges the ledger field from per-value accuracy only | unbuilt |
| `CostPlan.lean` | the counted-cost pattern in general: `costBound_mul` (product rule, with `Costs.costBound_of_le`) and `CountedPlan ι a` — an algorithm as an explicit `Finset` of calls whose `output` and `cost` are sums over the same set; `cost_bound : CostBound a cost` is a **theorem** from the call count (`hcount`) and the per-call envelope (`hper`) | unbuilt |
| `SSidePlan.lean` | `SPlan`: the S side as three `CountedPlan`s — bulk `(n,b,j)` at `eHigh`, endpoint `(n,k)` at `eEnd`, elementary `n` at `0`; `toEvaluator` fills `Arch.SEvaluator` with all three cost bounds proved. Open: the concrete cone call sets with their card bounds, and `assembles` (WP-B3…B6) | unbuilt |
| `LowForestPlan.lean` | `Sladkey.runLowNodes` counts the nodes `weightedRunLow` visits (same recursion); `lowNodeCount` over the real root list; `costBound_mul` (product rule); `costBound_lowCostReal`; `lowEvaluatorOfPlan` fills `Arch.LowForestEvaluator` over `R.toSplit`. Open input: `CostBound (eLow λ y)` for the node count (→ `LowSide.lowSide_charge_at_balance`) | unbuilt |
| `Arch.lean` | evaluator-aware lens split: `cMid` is derived from low and balanced evaluator outputs; combined accuracy proves the replacement `hMid`; each evaluator carries its own `CostBound`; parameterized maximum-exponent cost theorem; explicit Li `9/28` and research `3/10` configurations | green |
| `LensRuns.lean` | I1 finite-sum decomposition is now derived from `genHalf_decomp_upTo`, `cumSum_eq_half_add_half_sub_square`, and the exact hyperbola split; `LensRoots` fixes the mirrored top-loop root list and direct root piece. The only open field is the per-root equality `weightedRun = nodeWeightSum`, i.e. the Sladkey survival certificate | green |
| `OscRegroup.lean` | WP-B1 `oscTrunc_regroup` (frequency-first form `−(2π²)⁻¹Σ_n n⁻²Σ_a g_n(a)`); WP-B2 `column_poisson` (full column `(0,Y]`, half weights at `a=1,Y`); `abs_gcolR_one_le` (`|g_n(1)| ≤ (2πnh)^{-r}`) | green |
| `BlockPlan.lean` | concrete degree-6 block plan for the balanced dual region (rows `n ≤ √M`, dyadic bands, block length `2^b(Nn2^b)^{-1/14}`); call count **proved** `≤ 3N^{3/10}(log₂M+1)` for `M ≤ N^{2/5}`; cost `≤ 9C₀N^{3/10}log^{k+1}N` under the named primitive hypothesis `FastBlocks`, quantified universally over the cost function; general `M`: `#calls ≤ 3N^{1/14}M^{4/7}(log₂M+1)` (= `eBal (1/14) (4/7)`) | green (general-M part unbuilt) |
| `Cone.lean` | §4 restricted cone: `a²Q ≤ 2X`, `QX ≤ B²`; cubic key range (4.3); curvature (4.13); `α₃²`, `α₄²`; `N/(XQ⁴) ≤ N^{-1/3}` at `Q = N^{4/15}` | proved |
| `SmoothDefect.lean` | §2 for any compact mean-zero probability `ψ`: defect `E` vanishes off `(-L,L)`, `0 ≤ E ≤ L`; exact correction identity (2.2) (generic and over divisor pairs), sign `smoothed − sharp ≥ 0` | proved |
| `Hyperbola.lean` | **exact decomposition** `R(N) = 2(S − Corr) − Box + Mid`: `R` as a ramp sum over pairs, hyperbola split at column `Y`, closed-form `Box`, bridge to `SmoothDefect` | proved |
| `BernoulliReal.lean` | Bernoulli identity (3.1) for **real** `T`; `S = (N² + m₂)/2·H_Y − NY/2 + Y(Y+1)/24 + Osc` with `Osc = ∫ −½Σ a B₂({(N+t)/a}) dψ` — the exact B-process target | proved |
| `FourierB2.lean` | `B₂({x}) = π⁻² Σ cos(2πnx)/n²` (from Mathlib's `hasSum_one_div_nat_pow_mul_cos`) and **(3.2)**: `Osc = −(2π²)⁻¹ Σ_{a≤Y} a Σ_n n⁻² ∫ cos(2πn(N+t)/a) dψ` | proved |
| `EulerMaclaurin.lean` | first-order Euler–Maclaurin on `(m, M]` with per-unit-interval remainder `∫_k^{k+1}(t−k−½)f'` — the exact truncated-Poisson step of the B-process | proved |
| `Oscillatory.lean` | Lemma A: exact oscillatory IBP to order `J`, with bound | proved |
| `Quadrature.lean` | Lemma B: certified composite trapezoid for `ℂ`-valued `C²` functions | proved |
| `RowAssembly.lean` | one row `J_ν`: window (C or B) + two non-stationary pieces (A), all boundary terms explicit | proved |
| `WindowQuadrature.lean` | band window: trapezoid error `n η³ C/8` for an integrand supported in `[a, a+nη]` | proved |
| `UniversalPhase.lean`, `FhatDerivs.lean` | every row's phase is `f̂(z) = −z²/(1+δz)` after rescaling; all derivatives, uniform bounds, nondegeneracy | proved |
| `PoissonInterval.lean` | **Poisson summation on `(m, M]` with half endpoint weights**: `Σ f(k) = ∫f + (f(M)−f(m))/2 + Σ_{n≥1} 2∫cos(2πnt) f`, via `B₂` Fourier + dominated convergence + two IBPs (no conditionally convergent `B₁`) | proved |
| `ChirpModel.lean`, `ChirpExpansion.lean` | exact Gaussian reference `∫ψ₀ e(−λv²)`; one IBP against the chirp on `ℝ`; `K`-fold expansion for any peeling chain, error `(4π|λ|)^{-K}∫|g_K|` | written (ChirpModel green) |
| `HadamardChain.lean` | Hadamard quotients `hadQ j f = ∫₀¹ s^j f(sv) ds`, `(hadQ j f)' = hadQ (j+1) f'`; derivative towers; the peeling chain from an amplitude | green |
| `HadamardL1.lean` | `∫|hadQ (i+1) f| ≤ (i+1)⁻¹∫|f|`; Gaussian derivatives `P_k e^{−πv²}`; **`chain_expansion_explicit`**: model stationary phase with explicit majorant, no Hörmander | proved |
| `CorrQuadrature.lean` | `d_{Y,X}(m) ≤ Y`; `hCorr` ledger field from per-value defect accuracy `η` (error `≤ Y(2L+1)η`) | proved |
| `BoxSpline.lean` | `CompactMeanZero` closed under convolution; uniform law; box spline of radius `r h`; `m₂ = r h²/3` | proved |
| `BoxSplineFourier.lean` | cosine/sine moments under convolution; uniform law `sin(ch)/(ch)`; box spline `ψ̂ = sinc^r`, sine moments vanish; `oscS_boxSpline` ((3.2) for the box spline, unconditional) | proved |
| `DualTail.lean` | `Σ_{n>M} n⁻² ≤ 1/M`; dual tail `|Σ_{n>M} n⁻² cos θ_n sinc(2πnh/a)^r| ≤ (a/(2πhM))^r/M` | proved |
| `SmoothSBox.lean` | `S = elemBox + Osc` for the box spline (closed-form `m₂`); truncating the inner Fourier sums at `n ≤ M` costs `≤ (2π²)⁻¹ Σ_a a (a/(2πhM))^r/M` | proved |
| `ColumnPoisson.lean` | `poisson_interval` for `C²` functions on `(0,∞)`; column function `g_n(a) = a cos(2πnN/a) sinc(2πnh/a)^r` is `C²`, Poisson in `a` on `(m, Y]`; `a n² oscInner = g_n(a)` | proved |
| `RowSplit.lean` | each Poisson row = `½ Re ∫ A e(Fphase(nN,k))` (saddle at `√(nN/k)`, to `row_assembly`) `+ ½ ∫ A cos(2π(kt − nN/t))` (no saddle, Lemma A) | proved |
| `NonStationary.lean` | first-derivative test with explicit constants: `F' ≥ κ > 0` ⇒ `|∫A e(F)| ≤ (|A(a)|+|A(b)|)/(2πκ) + (2π)⁻¹∫(|A'|/κ + |A||F''|/κ²)` | proved |
| `FmRowBound.lean` | non-stationary half of a row, phase `kt − c/t`: `≤ 2B/(2πk) + (Y−m)(D/k + 2Bc/(m³k²))/(2π)` for `|A| ≤ B`, `|A'| ≤ D` | proved |
| `AmpBounds.lean` | row amplitude `A = t sinc^r`: `|A| ≤ t`, `A' = S^r − rS^{r−1}(cos x − S)`, `|A'| ≤ 1 + 2r`; **`fm_row_ampR`**: every non-stationary half-row `≤ 2Y/(2πk) + (Y−m)((1+2r)/k + 2nNY/(m³k²))/(2π)` | proved |
| `WindowNormalForm.lean` | (GPT) global substitution `x = X(v)`, exact phase `F(X(v)) = −2λ − λv²`, change of variables, `window_normal_form` (model-chirp window value + explicit error) | proved |
| `PairedEndpoints.lean` | `Σ_{k≥1} (1/(x−k) + 1/(x+k)) = π cot(πx) − 1/x` (pairs the first-order endpoint terms of the `±k` Poisson halves) | proved |
| `RowAssemblyModel.lean` | `contDiff_cutoff_mul`; **`row_assembly_model`**: `row_assembly` with the window supplied by `window_normal_form` — Hörmander-free row identity | proved |
| `LemmaAData.lean` | Lemma A chains defined by `deriv` (`lemA`, `qA`); `lemmaA_data`: all of `row_assembly`'s outer-piece hypotheses from smoothness and `F' ≠ 0` on an open `U` | proved |
| `RowModel.lean` | `F' = c/x² − ν`, sign on each side of `x₀ = √(c/ν)`; **`row_model`**: a full stationary row from smoothness of `φ, χ` and `p < x₀ < r` only | proved |
| `RowBox.lean` | `ampR` smooth on `(0,∞)`; **`row_box`**: interior-saddle row of the box-spline B-process (`m < p < √(nN/k) < r < Y`) via `row_model` | proved |
| `RowNoSaddle.lean` | rows with the saddle outside `[a,b]`: exact `J`-fold Lemma A with chains from smoothness | proved |
| `EndpointPairing.lean` | `e(Fphase(Y)) = e(phaseM(Y)) = e(−nN/Y)` at integer `Y`; paired first-order endpoint terms sum to `Φ/(2πi)(π cot πx − 1/x)` | proved |
| `RowBand.lean` | `e(Fphase)` smooth on `(0,∞)`; trapezoid from smoothness; **`row_band`**: saddle near `Y` — Lemma A on `[m,p]` + trapezoid on `[p, p+nη]`, error `∫‖h_J‖ + nη³C/8` | proved |
| `CorrWindow.lean` | `Corr = Σ_{|N−m|<L} d_{Y,X}(m) E(N−m)` and `#window ≤ 2L + 1` | proved |
| `Ledger.lean` | `ThreeTenLedger`: one error field per open analytic source, each `≤ 1/N`; budget `13/N < 1/4` (N ≥ 64) and rounding to `a(n)` | proved from the fields |
| `Costs.lean` | `Polylog`, bridge to `CostBound`; `shellCost_le : ≤ 4 N^{3/10} P`; `low_exponent` | proved |
| `LowSide.lean` | Sladkey spine charge at `t = N^{1/3}`, `P ≤ N^{4/15}` ⇒ `≤ 4 N^{3/10}(1 + log N / 2)` | proved |
| `Conditional.lean` | `ThreeTenData` (ledger + structural cost model) and `correct_and_fast`: rounding gives `a(n)`, total cost `≤ C_ε N^{3/10+ε}`; the exponent is derived, not assumed | proved from the fields |


## Architecture status

The original `Conditional.lean` / `ThreeTenData` remains the earlier conditional
specification. Its `hMid` and `hlow` fields are independent and therefore do not
charge the computation producing `cMid`. The new `Arch.lean` is the evaluator-aware
specification intended to replace that interface. Its Mid-free `ThreeTenBaseLedger`
means an instantiation supplies no dummy `hMid`. The midpoint approximation is
defined from the low-forest and balanced evaluator outputs. The S-side evaluator
is decomposed into bulk, endpoint, and elementary outputs whose sum is `cS`;
the correction evaluator output is tied to `cCorr`. Each corresponding cost is
carried by the evaluator structure that produces that output.

The new architecture does **not** claim the remaining research identities are proved.
`LensSplit.exact_split` (I1) and `BalancedTransfer.accuracy` (I2) are explicit open
inputs. `DualIndexPartition` proves a disjoint weighted index partition (I3) for the
declared finite sets, but identifying its unbalanced set with the concrete frequency
set used by `hS` is still open. Scale bounds and evaluator cost bounds are also
instantiation obligations. All new files are written but unbuilt until checked with
the repository's pinned Lean toolchain.

## What is still assumed

Classical (allowed): factoring in N^{o(1)} expected time.

The older ThreeTenLedger / ThreeTenData path remains available, but is not the
evaluator-aware specification. In particular, its hMid and hlow fields are
independent. Do not discharge the old hMid by claiming that the m ≤ P forest
tiles the entire lens: the exact counterexample in
notes/old_notes/3-10_lens_partition.md §8 disproves that claim.

For the new Arch.lean path, the remaining obligations are:

1. hS — the B-process transformation of Osc, including finite-interval
   stationary and non-stationary remainders, endpoint accounting, dual tail,
   and block evaluation.
2. hCorr — quadrature of the O(L) defect values.
3. I1, LensSplit.exact_split — reduced by LensRuns.lean to LensRoots.decomposition:
   the full weighted recursion over a lens root family (plus a root piece)
   equals midTerm. The low/cut split itself is weightedRunLow_add_cutRun.
   Instantiate ArchData with `split := R.toSplit` so the low evaluator is the
   actual pruned forest, not a free value.
4. I2, BalancedTransfer.accuracy — identify the cut-subtree contribution
   with the balanced dual target, with explicit endpoint and error terms.
5. I3 — instantiate the disjoint dual index partition with the actual S-side
   B-process cone and the balanced region. DualIndexPartition.fullValue_eq
   proves the abstract finite-set partition; the link to the concrete hS
   summation is still open.
6. Evaluator costs — prove the low, balanced, unbalanced, endpoint, and
   elementary CostBound fields for the same outputs used in correctness.
   The uncut-recursion alternative is not assigned a 3/10 cost bound here.

The cost theorem in Arch.lean is conditional on these fields. Its exponent
arithmetic is proved separately.

**Caveat: the cost fields are vacuous unless built as in `BalancedPlan.lean`.** `CostBound a f` only says the
real function `f` is `O(N^a log^k N)`; nothing ties `f` to the work of computing
the evaluator's `output`. Taking `cost := fun _ => 0` satisfies every `CostBound`.
Likewise `output` may be the (noncomputable) target itself with `error := 0`, and
`BalancedTransfer.endpointTerm` is free. So once `hS`, `hCorr` and the I1
certificate are proved, an `ArchData (3/10) (11/30) β γ` is constructible
without any fast balanced algorithm. `correct_and_fast` therefore certifies the
*formula*, not the *speed*. To make the speed half meaningful, each evaluator's
output must be defined as a sum over an explicit finite set of primitive calls,
with `cost` defined as (number of calls) × (assumed per-call cost), the call count
proved from `Finset.card`, and the per-call cost an explicitly named primitive
hypothesis (e.g. degree-6 block evaluation in `N^{o(1)}`).

`BlockPlan.lean` + `BalancedPlan.lean` do exactly this for the **balanced** evaluator:
its `cost` is the plan cost of an explicit `Finset` of calls, its `CostBound` is a
theorem, and the only assumption is the named `FastBlocks` primitive. `CorrectionPlan.lean` does the same for the **correction** evaluator (call set = the
window, per-call envelope = factoring, classical). `LowForestPlan.lean` does the same for the **low forest** (cost = visited nodes of
`weightedRunLow` × per-node cost; the node-count bound is the named open input). `CostPlan.lean` abstracts the pattern (`CountedPlan`) and `SSidePlan.lean` applies it to
the three S-side pieces. So **all four `Arch.lean` evaluators now derive their cost
bounds from call counts**; what an instantiation still owes is, for each piece, a
concrete call set with a proved cardinality bound plus a named per-call primitive:

| evaluator | call set | per-call primitive |
|---|---|---|
| balanced | `BlockPlan.blockIndex` (card proved) | `FastBlocks` — **open research** |
| correction | `window` (card proved) | factoring, `N^{o(1)}` — classical |
| low forest | `weightedRunLow`'s own nodes | polylog per node; count → `LowSide` |
| S side | cone blocks / endpoint rows / elementary | polylog per row; counts open (WP-B3…B6) |


## Next steps

2. Prove LensRoots.decomposition: a lens version of the top-level region decomposition
   (columns a > Y) plus weightedRun_eq_regionSpec_of_certificate at each root.
3. Specify the balanced frequency index set, including boundary conventions,
   and prove I2 and the identification required by I3 before charging it.
4. Attach the hS B-process implementation to the unbalanced frequency set.
5. Discharge the evaluator-specific cost and error budgets. Keep the Li
   configuration (9/28) separate from the research configuration (3/10).
