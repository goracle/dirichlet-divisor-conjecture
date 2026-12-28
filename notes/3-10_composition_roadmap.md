# 3/10 composition roadmap

Goal: one theorem, an algorithm computing round(R(N)) in N^{3/10+o(1)} bit time, from the regime pieces. Parameters: H=N^{1/15}, R=N^{7/30}, X0=N^{3/10}, Y=N^{11/30}, P=N^{4/15}. Mid and low are in `3-10_middle_modes_roadmap.md` and `3-10_low_modes_roadmap.md`; high is done modulo the external minFac premise. This note covers only what joins them.

## 0. Where it stands (from the dependency graph, name-matched, so verify before relying)

- The regime end-theorems are disjoint sinks. Nothing in the code references any of them, and their dependency cones do not intersect: high certificate, low/mid ledgers (`lowMid_oracle_error_le_two_inv_of_single_paper`, `lowQuadEval_oracle_error_le_inv`), Sladkey forest, `ThreeTen/Arch` and `Conditional`. Only `FrequencyLocalized.lean` (umbrella imports) sees more than one.
- `R_exact_decomp` (`FrequencyLocalized/Hyperbola.lean`: `R = 2(S − Corr) − Box + Mid`, smoothing measure ψ) is consumed only by `ThreeTenLedger.err_le`. `OscRegroup` is consumed only inside `ThreeTen/`. No FL file uses `smoothS`, `corrSum` or `midTerm` as targets.
- The high certificate's target is sharp and unsmoothed: exact `B2({N/a})` for a < A, plus the large-column harmonic sum, using `splineBernS 0 1 N (A−1)`. The low/mid ledgers bound `Σ_h ω_h Σ_s ‖exact − Taylor/oracle‖ ≤ 1/N` for abstract weights ω_h ≤ 1/h². Neither side names the other's object.
- `Final.lean` / `Main.lean` take an arbitrary `Ahat` with `|Ahat − R| < 1/4`. They are the final rounding step, not the 3/10 ledger.

## 1. Decide the final statement (blocks everything)

Two candidate shapes, neither connected to the FL pieces yet:

- (a) `ThreeTenLedger`/`ArchData` (smoothed `S + Corr + Mid`, per-source `≤ 1/N` fields `hS`, `hCorr`, `hMid`). The `hMid` lens route is retired (`lens_branch_small` is false at N=10^30), so this ledger cannot be instantiated as stated.
- (b) A new, FL-native statement: `R(N)` = exact small columns + Fourier columns A ≤ a ≤ Y (low + mid + high weights) + a forest term for a > Y + elementary pieces, each with an explicit error.

Needed first: write (b) as a Lean `structure` of pieces and one identity, stating how the forest column range a > Y and the Fourier range a ≤ Y partition the Hoying sum. No theorem currently says this. Check `old_notes/old_notes/3-10_lens_partition.md` §9 before choosing: it shows the column split at Y does not match the split by smaller product m ≤ P, so the forest/Fourier boundary must be argued, not assumed.

## 2. Work packages

1. **Exact identity.** Start from `Paired.genTop_hdecomp` / `Paired.cumSum_cutoff_split` (generic weight, $W(z)=n-z$, roots stopped at $K=P=\lfloor N/Y^2\rfloor$, so the top loop ends at column $Y$) and `HigherSplineTransition.riesz1Q_cast_eq_R`; keep the cut residual as an explicit piece (`3-10_4-15_reuse_plan.md` §3, §4). Prove the decomposition of `R(N)` into the (b) pieces, reusing `R_exact_decomp`, `OscRegroup`, `CorrWindow` where they apply. Decide whether `Corr` and `Mid` survive in (b) or are replaced by the forest term.
2. **Forest hookup.** Use `Paired.WeightedRunCut` for the exact low/cut split of the executed recursion and connect it to `lowSide_charge_at_balance` (leaf and spine hypotheses, node count vs spine length); `TruncCert` roots from `Paired/TruncatedFromRoot`. The forest total is not claimed until the cut residual is accounted for (`3-10_4-15_reuse_plan.md` §3). Connect the Sladkey top-level theorem to the (b) forest term. `lowSide_charge_at_balance` (`LowSide.lean`) currently has no code referrer; check whether the Conditional/LowForestPlan matches are docstrings only. State the exact column range and what the forest returns (m ≤ P cutoff, exact-once coverage).
3. **Weight partition seam.** High has `highBand_transition_plus_bands_eq_one` (`highThetaCut(t/(2H))` + bands = 1). Mid uses `middleWeight H h = thetaCut(h/H)/h²` with `cubicCutoff N = ⌊N^{1/15}⌋+1`. Low uses ω_h ≤ 1/h² up to L. Prove low-weight + mid-weight + high weights sum to 1/h² for every h, with matching H, or adjust the mid/low cutoffs to the high transition.
4. **Column-range seam.** High certificate takes arbitrary 1 ≤ A ≤ Y with `Y^30 ≤ N^11`; low/mid ledgers take `2^36 ≤ N`, `Y^30 ≤ N^11` and their own admissible-sample/dyadic-block range (`cubicDyadicBlocks N Y`, `cubicDyadicBlockCover N X0 Y`). Prove the same column set A ≤ a ≤ Y is covered once, with A = X0 consistently in all three.
5. **Error budget.** Collect the per-piece bounds (high ≤ 2/N; low/mid ≤ 1/N each; small-column exact; forest exact), multiply by the identity's coefficients (`−2π²`, the factor 2 in `R_exact_decomp`), and show the total is < 1/4 for N ≥ N₀. Choose N₀ as the max of the pieces'.
6. **Runtime budget.** Sum the bit costs: small columns O(X0·polylog), forest N^{3/10+o(1)}, low (WP in low roadmap), mid (Hiary, WP in mid roadmap), high certificate (`O(N^{3/10+η})` with the minFac premise). Prove the sum is N^{3/10+η} for every η > 0. `cubic_balance_exponents` (`CubicBalance.lean`) currently has no referrer; wire it in or drop it.
7. **Assemble and round.** Instantiate the `LowEvaluatorFamily`, `MidEvaluatorFamily`, high certificate and forest in the one final theorem; feed `Ahat` to `Final`/`Main` rounding to get `hoyingSum_eq_round`-style conclusion for the 3/10 path.
8. **Hygiene.** `#print axioms` on the final theorem; list every remaining hypothesis (minFac premise, `PaperCubicAccuracy` until the mid evaluator closes). Port the minFac theorem from the companion repo (Lean 4.35 to 4.37) or keep it as one named hypothesis.

## 3. Order

Final statement (1) → exact identity (WP1) → seams (WP3, WP4) in parallel with forest hookup (WP2) → budgets (WP5, WP6) → assemble (WP7) → hygiene (WP8).
Do WP1–WP4 now with the pieces stated as hypotheses (sorry-free, using the interface structures); this surfaces mismatches before the mid and low evaluators are finished.
