# Li's 9/28 route: what Lean has, and the gap list

Source: D. Li, arXiv 2609.29949 (Theorem 1: randomized, `D(N)` exactly in `N^{9/28+o(1)}` time and space). Audited 2026-12-28.

## What the Lean actually is
- Target is the Hoying sum / first Riesz mean `R(n+1)` (order-2 Voronoi, `Y₂`,`K₂`), not `D(N)` with order-1 Bessel functions as in the paper. Same machinery; `D(N) = R(N+1) − R(N)` is not wired to the algorithm (`SecondDifference.lean` has only the smoothing second differences).
- Not Li's: `Band*` are re-exports of `FrequencyLocalized/` (the 3/10 route); `ThreeTen/Reciprocal*`, `BlockPlan`, `Cone`, `Hyperbola` etc. are the 3/10 plan. Li's route is: `Cited`, `Smoothing`, `SmoothLink`, `VoronoiSplit`, `HankelSum`, `K2Sum`, `EtaAverage`, `Gevrey`, `Fs*`, `Dual*` (`DualTruncate`, `DualOracle`, `DualQuad`, `DualFinal`), `Tail*`, `Quad*`/`Section4`/`GaussLegendre`/`Bernstein`/`Cheb*`, `Bluestein`, `Schedule`, `ShellCost`, `CostLedger`, `CostModel`, `Instance`, `Program*`, `Block*`, `LocalStage`, `RealOutput`, `ProgramBridge`; plus `ThreeTen/{Exponents,BalancedExponents,Arch}` for the exponent balance (`eArch (9/28) (5/14) (1/22) (17/22) = 9/28`).
- All of the above compile (the "DRAFT (not compiled)" headers were stale and are removed). No `sorry`, no `axiom`; classical inputs are hypotheses.

## Statement match (paper vs Lean)
- Correctness: for `n+1 ≥ 2^65536`, `hoyingSum n = round (output)` (`hoyingSum_eq_round_quad_real`, `program_round_eq_hoyingSum`). Paper: every `N`. The threshold is harmless (finitely many `N` are direct) but there is no Lean statement for all `N`.
- Cost: `∃ C, ticks ≤ C N^{9/28+ε}` (`runAlg_correct_and_fast_concrete_loc`) in abstract ticks, one tick per oracle call times `(log N)^w`. Paper: bit operations and `N^{9/28+o(1)}` space.
- Parameters match the paper (`H = N^{9/28}`, `M ≍ N^{5/14}`, `K_X = N^{-11/112} X^{3/8}`, table size `K^6 min(K^4, 1+A_X)`).

## Undischarged hypotheses / missing steps (highest value first)
1. **Block stage is idealized.** `BlkValSpec` / `hbo` make each block oracle return the EXACT block sum, and `tc` (table build ticks) is only assumed `≤ L^w K^6 min(K^4, 1+A_X)`. Missing: Lemma 7 (Chebyshev polynomial approximation of `W(a(B+Kt))` on a block, `ChebInterp`/`ChebCoeff`/`Bernstein` give pieces), the curvature condition (9) and the Taylor-tail estimate for `V(t)`, the moment-table identity (11) with residues `q̄_j mod K^j`, the table construction cost (Section 5, `Bluestein.lean` has only floating-point error recurrences), and the resulting error term fed into the ledger. This is the real content of 9/28 and is the largest gap.
2. **Fourth-coordinate / shell restriction** (paper Section 6, `A_X` bound) is only arithmetic in `ShellCost`; no Lean statement that the blocks used are admissible.
3. **Oracles are hypotheses.** `FsQuadOracle` (quadrature of `F_{s,δ}` and the phase `e^{iθ_m}`), the main-term integral `Jhat`, the correction sum `Chat` enter as numbers within `EJ, EC, εQ, εφ`. The quadrature theory (`Quad8`, `QuadFull`, `QuadJH`, `QuadVk`, `QuadPerturb`) is proved, but no theorem builds `P.f`, `P.loc` from it, and `hc` (per-call oracle cost `≤ (log N)^w`) is assumed. The phase `e(2√(N m))` needs a certified square root to `O(log N)` bits; not modeled.
4. **Voronoi and Bessel inputs** (`CitedInputs`: `voronoi`, `hankel_Y2`, `bound_K2`) are hypotheses (Mathlib has no `Y₂`, `K₂`). Paper cites the same classical results, so this matches in spirit, but it makes the Lean theorem conditional.
5. **Factoring.** `hfactor : factorCost ≤ C N^ε` and `hfc` are assumed; Lenstra–Pomerance is not formalized and the randomized/expected-time statement is not modeled (the repo depends on a deterministic subexponential factoring package, not used here).
6. **Machine model.** No Turing/RAM model for the 9/28 program; `ticks` are bookkeeping. (Contrast: the 3/10 high band has a TM2 minFac bridge.) Space `N^{9/28}` is not stated.
7. **`D(N)` from `R`**: see above.

## Closed in this pass
- `ProgramBridge.lean`: `program_round_eq_hoyingSum` removes the `LedgerClaims` / `L.Ahat = P.Ahat A` hypothesis: for the program run `P` with `A = 3` and `M = Mn 3 n`, if `P.f` returns the negated computed dual terms and `P.loc` returns `Jhat + Chat`, then `hoyingSum n = round (P.Ahat 3 n)`. The two tracks (cost program vs analytic ledger) were previously linked only by that hypothesis. Needed fix: the analytic chain required `tailM0 ≤ M ≤ tailM0 + 1`, which `M = ⌊Mpar A N⌋` can never meet (A=2 gives `M ≤ tailM0`; A>2 overshoots). The upper bound was only used as `M ≤ 2·tailM0`, so the hypothesis `hM2` was relaxed to `M ≤ 2 * tailM0 N` throughout `TailSpecialize … RealOutput`, and `Mn_three_bounds` shows `⌊Mpar 3 N⌋ ∈ [tailM0, 2 tailM0]`.

- `BlockTable.lean`: paper eq. (11) exact part: `momT_congr` (moment table depends on `q_j` only mod `K^j`) and `block_poly_sum`. The abstract block polynomial lemma already exists as `ChebCoeff.chebyshev_poly_approx`; missing is its application to `W(a(B+Kt))e(V(t))` (holomorphy on the Bernstein ellipse, bound `exp(C(log N)^2)` from (8)).

- `FsEntire.lean`: `FsC` for complex `ξ`: `norm_FsC_le` (`‖F_{s,δ}(ξ)‖ ≤ (3/2)^s e^{2π|Im ξ|}`, the paper's eq. (8) with the sharper constant) and `differentiable_FsC` (entire). These are the two analytic inputs for applying `chebyshev_poly_approx` to the block weight. Remaining for the block lemma: the complex weight `W(z) = c z^{-3/4}F(2L√z)` and the phase `e(V(t))` on the Bernstein ellipse (principal branch of `√` and `z^{-3/4}` on `Re z > 0`, bound `exp(C(log N)^2)`), then output a polynomial with the (10) coefficient-size bound.

- `BlockPoly.lean`: the block polynomial lemma, abstract-to-concrete. `blockF = W(a(B+Kt)) e(V(t))` with the complex weight `Wc = c z^{-3/4} F_{s,δ}(2L√z)`; holomorphic on `{Re(B+Kt)>0}` which contains `E₂` when `8K ≤ B`; `norm_blockF_le` (pointwise sup bound from `‖z‖≥1`, `|Im √z| ≤ Y`, `‖e(V)‖ ≤ E`); `block_poly_approx` (polynomial with error `2M 2^{-D}` on `[0,1]` and coefficient norm `3M(Λ/2)^D`). Still open: discharge the scalar hypotheses on `E₂` from the parameter ranges (`|Im √z|` bound from `a K^2/B` curvature, and `‖e(V)‖ ≤ e^{2π·32}` from the Taylor tail / condition (9)), and the rounding to dyadic coefficients (paper (10)).

## Suggested next (not started)
Gap 1 piece by piece: (a) polynomial-block lemma `|W(a(B+Kt)) − P(t)| ≤ 2^{-p}` from `Bernstein`+`ChebCoeff`; (b) the table identity (11) as a finite-sum identity (purely algebraic); (c) a `BlockOracle` structure with error `ε` replacing exact `hbo`, feeding `Ehank`-style budget.
