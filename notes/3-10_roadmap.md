# Roadmap: deterministic $N^{3/10+o(1)}$ divisor-sum algorithm

Current-state document, not a log. History lives in git. Lean lives in
`DirichletDivisor/FrequencyLocalized/` (active) and `Sladkey/` (low-side forest).
Retired, do not extend: lens/cap/R2 cut-cell transfer (`3-10_lens_*`, `R2_*`), quartic dual table.
Percentages are the notes' own effort estimates, not recomputed. Verify with a full `lake build`
before trusting any "done" below.

## 1. Algorithm

Parameters: $H=N^{1/15}$, $R=N^{7/30}$, small-column cutoff $X_0=N^{3/10}$, column cutoff $Y=N^{11/30}$.
Smooth Gevrey partition of the harmonic axis $h$ into low, middle and high pieces.

| Piece | Domain | Method | Cost |
|---|---|---|---|
| Small columns | $a<X_0$ | exact $B_2(\{N/a\})$ | $N^{3/10}$ |
| Low-side forest | $a>Y$ | Sladkey/Farey recursion, $m\le N^{4/15}$ | $N^{3/10}$ |
| Low modes | $h\le(\log N)^C$ | Taylor-absorb the cubic, quadratic prefix moments ($q_3=0$) | $N^{7/30}$ |
| Middle modes | $(\log N)^C<h\le 2H$ | cubic split on length-$K_X$ blocks, Hiary cubic evaluator | $N^{3/10}$ |
| High modes | $h>H$ | smooth dyadic Poisson, once-per-product factorization of the window $\|N-m\|\le YU/H$ | $N^{3/10}$ |

## 2. Where we are (overall ~60-65%)

| Piece | State | What is left |
|---|---|---|
| Reduction, partition, small columns, forest | done (~85-90%) | only the seams in section 7 |
| High modes | **standalone certificate complete** (`HighBandBernoulliMachineBridge.highBand_splineBernS_and_spectral_large_column_total_bit_time_certificate`) | port the companion `Nat.minFac` theorem (section 5) |
| Repeated-factorization TM2 | done under the single-call `minFac` premise (~95%) | same port |
| Low modes | analytic and accuracy layers done; bit-cost closure open (~65-70%) | section 3 |
| Middle modes | statements mostly done; evaluator not closed (~55% by effort, ~70% by statement count) | section 4 |
| End-to-end theorem | not started (~10%) | section 7 |

Everything not listed under "left" is finished and omitted on purpose.

## 3. Low modes: executable bit-cost closure

Done: Taylor absorption, coefficient-mass and precision ledgers, quadratic shortening identity,
Mordell remainder/coefficient recursion, fixed-point primitives, unit-phase evaluator, theta
prefactor and boundary factors, and most operand-width envelopes for the E core and the remainder.

Open, in order:
1. **Collapse the width envelopes to one asymptotic bound.** The `Mordell*WorkspaceBitBudget` chain has
   removed most finite maxima one at a time. Stop peeling maxima. Prove a single polynomial-in-$(p+L+\log N)$ bound for the
   complete $E$ core and remainder workspace, and finish whatever leaf widths that needs (rate-input
   numerators and denominators, rounded-division maxima, Machin-$\pi$ and $\sqrt2$ constructors, chain/factorial terms).
2. **Persistent triangular coefficient table** executed at the scheduled precision, matching the existing ledger.
3. **Small-$\tau$ application bound** for the recursive theta evaluator.
4. **Package and discharge `LowEvaluatorFamily`** (accuracy $1/(N\,C_c\,S)$, polylog cost) with the concrete evaluator, replacing the hypothesis `eval`.
Done when: `LowEvaluatorFamily` is instantiated with no hypotheses beyond arithmetic.

## 4. Middle modes: the Hiary cubic evaluator (largest risk)

Consumer side is ready: `midEvaluatorFamily_of_paper` needs one `PaperCubicAccuracy (G N) (midEvalEps N N / 2)`
with polylog cost. Route: `paperCubicSum` → frequency decoupling → Euler–Maclaurin main term, which is the Airy-type
integral (5.27). Lemmas 5.1–5.4, Lemma 5.5 in all discriminant regimes, the $\beta\le L$ side, the $\beta\ge L$ window reductions,
Phase 2's Mordell/Chebyshev oracle chain and Phase 1 (4.5)–(4.9) are done.

Open, in order:
1. **Quadratic-reciprocity iteration (4.13)–(4.16).** Iterate on $F(K;a+\alpha x,b)$ before any $x$-expansion, tracking $D_l,\alpha_{1,l},\alpha_{2,l}$ and the stopping rule C1–C3, plus remainders $R_m$. This produces the Lemma 5.5 integrals with $\beta=\alpha_{2,m_0}$.
   The existing `quadOuterTermLin` and `Lemma55*` files are the target. This is the main missing glue.
2. **$x$-side remainder shapes (4.20)–(4.22)** on the $\le4$ pieces where floor/ceil are constant, with plain $x^r$ weights ($r=O(\log K)$) fed to Lemma 5.5; (4.21) needs the dyadic Taylor (4.23) (`DyadicTaylor`, $1/(A+x)$).
3. **Edge bands $|u|\to1/2$.** No $\sigma$-uniform polynomial bound exists there. Peel the $l=0$ Watson term and its mirror analytically and approximate only the smooth remainder; handle the complex-slope phase. Not started.
   Also the `ThetaNormalize` integer-shift breakpoints for $z=a+\alpha x$.
4. **Phase 1 parameters and cost.** Per-level $\varepsilon,M,\eta,\delta$ with $4M+j\le K/4$; $O(\log K)$ levels × $O(\nu)$ terms. The endpoint tables $T$ must be costed via `QuadraticPrefixMoment` + the quadratic evaluator,
   not `CubicLemma53Cost` (`lemma53_closed` covers only sums with $s\le l$).
5. **$\beta\ge L$ range bookkeeping:** which $(a,d)$ windows tile $[0,K]$ and the gaps between them. Feed `airy_saddle_total` the actual Lemma 5.5 parameters.
6. **Bit-cost model.** Operation counts → certified bit operations (risk R5), including the extra precision $O(n\log K)$ from the size recurrence (benign: polylog bits, not a quasi-polynomial operation count).
7. **Precomputation table (risk R3).** $\sum_X K_X^{4\mu_X}=N^{4/15+o(1)}$ is bookkept in `CubicTableBudget`/`MidHiaryTableBudget`; still unproved: FFT fill, interpolation runtime, certified bits.
8. **Theorem 2.2 end to end:** one evaluator with error $2^{-p}$ → `PaperCubicAccuracy` → `MidEvaluatorFamily`.
Done when: `midEvaluatorFamily_of_paper` is applied to a concrete `G` with its cost proved.

**Insurance, unverified:** an elementary route (finer subblock splitting of the low-band absorption, no Hiary) re-balances to exponent $11/36\approx0.3056$
($H=N^{1/18}$, $X_0=N^{11/36}$, $Y=N^{13/36}$). It misses 3/10, so keep it only if the evaluator stalls.

## 5. High modes: remaining items

1. Port or import the companion `Nat.minFac` subexponential theorem (`IsaacRudich/SubexponentialDeterministicFactoring`, Lean 4.35) into this project's Lean 4.37 / Mathlib build, then remove the explicit machine/time parameter from the high-band API.
2. Confirm a full build of the explicit shared-cache batch (`highBandEtaSpectralCachedPairApproxSum`). Do not add more word/bit-cost refinements to the high band.

## 6. Retired and settled

- Quadratic Hiary is the $q_3=0$ case of the cubic contract (`quadMomentSpec_of_cubicMomentSpec`); no separate quadratic evaluator is planned.
- $|q_3|\le 2K$ is repaired by the ceil/floor half split (`CubicHalfRecombine`); nothing further.
- The $N^{3/10}$ exponent balance is proved (`CubicBalance`, `Exponents`). Do not re-derive it.

## 7. End-to-end assembly (nothing combines the pieces yet)

A grep confirms that `FrequencyLocalized.lean` is the only file importing the high-band certificate and the low/mid ledgers together. No theorem uses both.
`Final.lean` / `Main.lean` currently take an arbitrary $\hat A$ with $|\hat A-R(N)|<1/4$.

1. **Fix one parameter set** ($X_0=A$, $Y$, $H$, $C$) and show each piece's hypotheses hold simultaneously for $N\ge N_0$.
2. **Seams to check** (the column seam at $Y$ is given by `Paired.cumSum_cutoff_split`, see 7b): the small-column / large-column boundary $A$ in the high certificate vs. $X_0$ in the low/mid ledgers; the column range $a\le Y$ on the Fourier side vs. $a>Y$ in the Sladkey forest; the harmonic partition ($\psi_{\rm low}+\psi_{\rm mid}+\sum\phi_j$) vs. the weights each ledger assumes.
3. **Error:** sum the pieces (high $2/N$, low+mid $2/N$, forest, small columns) to $<1/4$ and produce $\hat A$ for `hoyingSum_eq_round`.
4. **Runtime:** sum to $N^{3/10+o(1)}$ including the forest charge (`LowSide`, `LowForestPlan`).
5. **Axiom and hypothesis audit:** `#print axioms` on the final theorem; list every remaining external premise (single-call `minFac`, anything in `Cited.lean`, any unproved evaluator contract).
6. Stale statement hygiene: `ThreeTen/` hypotheses labelled "Open" must not leak into the final theorem's premises.

## 7b. Reuse of the 4/15 material (details: `3-10_4-15_reuse_plan.md`)

4/15 is not proved (its high side is open), so nothing is cited from it. The exact low-side plumbing is reusable because the forest is the 4/15 low side at $P=N^{4/15}$:
- WP1 / seam 2: `Paired.cumSum_cutoff_split` with $W(z)=n-z$, $K=P=\lfloor N/Y^2\rfloor$ gives the column split at $Y=\sqrt{n/(P+1)}$ as a theorem.
- WP2: `Paired.WeightedRunCut` (`weightedRunLow_add_cutRun`, `weightedRegionSpec_eq_runLow_add_cutSpec`) is the exact-once low/cut split for the executed recursion; connect it to `lowSide_charge_at_balance`.
- `HigherSplineRiesz`/`HigherSplineTransition`: small columns $\leftrightarrow$ `weightedS1`, and `hoyingSum` $\leftrightarrow$ the Riesz sum.
- **Open and not reusable:** the cut residual $\sum_{m(M)>P}\mathcal W(M)$ (the 4/15 open problem; near-diagonal cells, `old_notes/3-10_lens_partition.md` §9). "Forest done" in section 2 covers only the $m\le P$ charge until WP1 says who evaluates the cut cells. The 4/15 correction-sum transfer does not substitute for anything here.

## 8. Order of attack

1. Middle-mode items 1–3 (the only real research risk; everything else is engineering).
2. In parallel, low-mode items 1–4 (independent files).
3. Port the `minFac` theorem (section 5).
4. Assembly (section 7), starting items 1–2, which can begin now against the existing interfaces, then 3–6 once the evaluators land.
