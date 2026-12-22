# High-mode handoff for GPT (written 2026-12-22 by Claude; read this before the roadmap)

Purpose: the roadmap is ~3000 lines of append-only history and repeatedly says "the lens-cap/high-residual
obligation remains open". This note is a short, current statement of what high modes still need. It is
derived from the roadmap, `3-10_lens_cap_attack.md`, `3-10_lens_direct_poisson.md` and recent git history.
Where I could not verify something it says so.

## 1. What is finished (user-build-green per the roadmap) -- do not redo
* High-band Poisson identity, kernel regularity/decay, Fourier bump-mass aliasing, generated trapezoid weights/phases.
* Spatial window and tail: interior window `|N-ab|<aU/T` has `O(YU/H)=N^(3/10+o(1))` integers; omitted tail <= 1/N
  (`highBand_all_columns_arithmetic_tail_abs_le_inv`); pair-sum replacement error O(N^-2).
* Once-per-product arithmetic ledger and repeated-factorization TM2, **conditional on the single external
  `Nat.minFac` premise** (keep it a hypothesis; do not try to prove it).
* Spectral primitive, certified parameter schedule, DFT/Taylor/Machin tables, word/bit-cost ledgers with cache I/O,
  amortized multi-frequency batch cost, materialized-cache evaluator bridge.

## 2. In flight (source in repo, build not yet confirmed)
* `HighBandSplineFourierBridge.lean`: finite Bernoulli Fourier prefix <-> higher-spline evaluator. Its final theorem
  bounds `|-2*pi^2*splineBernS 0 1 N A - lowAt-sum| <= A^2/M + A^2*(45/(8H))`. Claude fixed ~20 build errors in it on
  2026-12-22; the user was rebuilding. Finish/confirm this and stop touching it.

## 3. What is actually still open for high modes (my reading)
1. **Single high-mode certificate theorem.** One statement, with no hypotheses other than the minFac premise, of the form
   "for N >= N0: (high-mode value) = (evaluator output) + error, |error| <= c/N, and evaluator time <= N^(3/10+o(1))",
   assembling: interior window sum + tail (<= 1/N) + trapezoid/pair replacement + cached-table evaluator + factoring TM2.
   I could not find such a combined statement; each piece exists separately. This is the interface the global
   theorem needs. **This is the most valuable next step for GPT.**
2. **Bernoulli/low-plateau block** (the "small-column + Bernoulli main term" part): after item 2 above, state that
   block's value and cost as a clean lemma the global assembly can cite.
3. Global assembly (shared with Claude's low/mid work): error budget <= 1/N across small columns, low, mid, high and the
   Sladkey forest, and total time N^(3/10+o(1)). Not started; needs the interfaces from items 1-2 first.

## 4. The "lens-cap / high-residual omitted-subtree obligation" -- needs a decision from Claire, not more Lean
* `3-10_lens_cap_attack.md` is marked SUPERSEDED: the product cap it tried to prove is **false**.
* `3-10_lens_direct_poisson.md` concludes the lens route is a wall at 9/28 and "3/10 needs a new idea on the dual side".
* Yet the roadmap still ends many entries with "the lens-cap/high-residual obligation remains open", which makes
  GPT think there is a lemma to prove. I could not find a statement of it in the 3/10 frequency-split pipeline
  (low / Hiary-middle / high bands). **Question for Claire:** does the 3/10 pipeline still depend on any lens/Farey-tree
  obligation, or does the frequency-split architecture replace it? Until answered, GPT should NOT try to formalize it.

## 5. Working rules that would have saved a lot of rebuilds
* Stop adding further bit-cost/word-cost refinements; the cost model is already certified. Diminishing returns.
* Do not put heavy numeric-constant arithmetic in one big theorem (`S^7`, `B^2` with schedule constants unfold -> max
  recursion / OOM kill, exit 137). State the combination as a lemma over free variables, then instantiate it.
* `prefix` is a Lean keyword; `not_mem_Ioc` and `Finset.sum_Icc_eq_sum_range` do not exist; `Real.tsum_one_div_pow_le`
  does not exist (use the telescoping proof already in `highBand_reciprocal_fourier_partial_tail_le`).
* Do not state a lemma in a docstring-only way: two consecutive `/-- -/` blocks are a parse error.
* Claude owns the low/mid evaluator files (`Quad*`, `QuadI2*`, `Cubic*`); do not edit them. Claude patches build errors in
  GPT's files when the user pastes them, so pull before editing and expect rebase conflicts in shared files.
