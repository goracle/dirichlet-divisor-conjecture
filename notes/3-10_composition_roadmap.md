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

## OPEN-BARRIER (cut cells $m>P$ in the lens): nobody evaluates them

**Verdict.** In the current 3/10 plan no regime evaluates the cut cells with $m>P$ near the diagonal. It is a gap, and it is the 4/15 open problem restated at budget $N^{3/10}$; it is not a bookkeeping seam.

**Where the cells live.** $R=2(S-\mathrm{Corr})-\mathrm{Box}+\mathrm{Mid}$ (`Hyperbola.R_exact_decomp`); $\mathrm{Mid}=\sum_{a,b>Y,\,ab\le N}(N-ab)$ is the lens, the region the table above assigns to the forest ($a>Y$). Fourier pieces (low modes, middle cubic/Hiary, high band) all act on columns $a\le Y$ (the $S$ side) and never see the lens. `lowSide_charge_at_balance` (`FrequencyLocalized/LowSide.lean`) bounds only the $m\le P$ nodes. Its own docstring says that the hypotheses `hLeaves`, `hSpines` (that the traversal *is* this pruned forest) are not proved. The exact split is `Paired.WeightedRunCut.weightedRegionSpec_eq_runLow_add_cutSpec` (low run + cut residual), and the residual $\sum_{m(M)>P}\mathcal W(M)$ stays an unevaluated named term.

**Why a pruned forest does not cover the lens** (all in `old_notes/3-10_lens_partition.md` §6-9, `R2_high_cut_to_dual_audit.md`, `3-10_lens_cap_attack.md`; the `lens_*` and `R2_*` notes are retired as routes, but their findings stand):
- Lens cut nodes are nonzero in total (13, 62, 251, 940 at $N=10^{9..12}$). The tested "all cut nodes are leaves" is false: exact integer counterexample at $N=10^{30}$, $Y=10^{11}$, $P=10^8$: a branching lens node with $m=399\,999\,994>P$ (`lens_branch_small` is false).
- High-$m$ branching nodes sit near the diagonal (Farey $a/b\approx1$, product up to $\approx0.08N^{1/3}$ for branching, $0.37N^{1/3}$ over all charged nodes). Their share relative to $P$ grows like $N^{1/15}$; the column split at $Y$ and the product split at $P$ do not align.
- Measured cut residual: band points in cut cells $=\Theta(N^{2/5}/\mathrm{polylog})$, i.e. $N^{2/15}$ over the $N^{4/15}$ budget (847x at $N=10^{17}$). Cut-node count is only $N^{4/15}\mathrm{polylog}$. Direct enumeration and the thin-slice/mediant evaluator (best compression $\approx5$, still $58$x over at $10^{15}$) are dead.
- Cut-to-dual identity (R2) is false: the predicate $m_{\rm tree}>P$ is not constant on the fibres of $r_{\rm dual}=hm$ (witness $r_{\rm dual}=406$ at $P=100$). The true identity is the Fourier dual of the whole low-column block with $N^{1/3+o(1)}$ modes, a measured regression versus running the untruncated recursion. The lens product cap $M_{\rm lens}\le N^{1/3}$ is false (dual support reaches $hm=N^{5/14}$).
- Dichotomy (commit 98ebccb1): four independent trees give an $N^{4/15}$ low side with a non-band-supported residual; one common tree gives a band-supported residual but an $N^{1/3}$ low side. Per-node Weyl/reciprocity is retired: every node form has discriminant 1, so it is $\sim xy$ and the step is the involution already recorded.
- So the lens as the untruncated recursion costs $N^{1/3}$ (nodes/$N^{1/3}$ $=0.96\to1.83$ over $N=10^9..10^{16}$), the $3/10$ claim for the lens is unproved, and the conditional widened-dual Li-table prices are $N^{9/28}$ (full cutoff, rebalanced) or $N^{29/96}$ (needs the false cap). Both exceed $3/10$ by a fixed exponent.

**Proof obligation (precise).** Evaluate, for the cut family $\mathcal C=\{M: m(M)>P\}$ with $|\mathcal C|=N^{4/15+o(1)}$ (min-frontier) or $N^{1/5+o(1)}$ (D-frontier), the sum $\sum_{M\in\mathcal C}\mathcal W(M)$ with $\mathcal W(M)=\sum_{(x,y)\in\text{cell}}(N-xy)$ exactly, to total cost $N^{3/10+o(1)}$. Equivalent per-cell form: the band sum over a translated parallelogram of an unrefined Farey node with $D>P$ in $N^{1/15+o(1)}$ time per cut node (min-frontier: $N^{2/15}$ compression per cell; D-frontier: $N^{1/5}$ per cell against $N^{1/15}$; the required compression is frontier-invariant, $N^{2/15}$).

**Proposed route (principled, tightest).** Not a global transform and not a form-based Weyl step. Use the varying data of each cell, the offset pair $(c_1,c_2)$ (the form is constant, disc $=1$), so any gain is arithmetic in $(c_1,c_2)$; the target is a per-cell evaluator at the $N^{1/15}$ budget, with the D-frontier (cut nodes $\Theta(P\log P)$, aligned with the dual mode count) as the bookkeeping that makes a term-by-term cell-to-mode identification possible. Needed bound: $N^{1/15+o(1)}$ per cut node, no weaker; accepting $N^{9/28}$ changes the theorem (target $9/28$, not $3/10$) and is the fallback of last resort.

**Consequences for the plan.** (1) "Forest done" means only the $m\le P$ charge. (2) WP1 must state the lens split with the cut residual as an explicit named piece (do not claim exact error 0, cost $N^{3/10}$). (3) The end-to-end theorem is not provable at $3/10$ until this item closes; the unconditional fallback is the known $N^{1/3}$ (Sladkey). (4) Not a Lean task: do not formalize `lens_branch_small` or R2.

### Frequency-localized attack on the cut cells: result (bookkeeping, no proof)

**Reformulation.** Localize the lens weight $(N-ab)_+$ in frequency/position. High modes live on the window $0<N-ab\le W$ (evaluate by factoring the $W$ integers $m\in(N-W,N]$, cost $W$, same mechanism as the high band). The smooth remainder is a 2D Poisson sum over dual pairs $(n,k)$ with $nk\lesssim M=N/W^2$ (dual sector $P<nk\le M$, $1\le b/a\le Q$ in the notes' older language). So "cut cells" $\leftrightarrow$ (window $W$, dual length $M$) trade-off, and every localized evaluator is a price for the balanced dual sum $\sum_{nk\sim X} e(2\sqrt{Nnk})$. This is not a new route; it is the R2/Li route read in position/frequency terms, and the cut-to-dual *identity* is still the missing theorem (R2 as stated is false, see above). Only the cost side is settled below.

**Cost model.** On a block of length $K$ in the dual, with $A_\nu\ll\sqrt N X^{(1-\nu)/2}K^\nu$: a degree-$d$ Li table costs $K^{d(d-1)/2}(1+A_d)$ keys, blocks $X/K$, residual $A_{d+1}\le1$. Optimizing $K$ (script: scratchpad `tab.py`, exponents of $N$, $X=N^x$):

| $x$ | $d=4$ | $d=5$ | $d=6$ |
|---|---|---|---|
| $4/15$ | 0.2600 | 0.2479 | 0.2500 |
| $0.30$ | 0.2800 | 0.2750 | 0.2813 |
| $1/3$ | 0.3030 | 0.3030 | 0.3125 |
| $5/14$ | **0.3214 = 9/28** | 0.3247 | 0.3348 |
| $0.40$ | **0.3545 = 39/110** | 0.3636 | 0.3750 |

Rebalancing $W=N^w$ against $M=N/W^2$ with the $d=4$ price $N^{1/22}M^{17/22}$ gives exactly $w=9/28$. So $9/28$ is the optimum of the whole frequency-localized family, not an artifact of one parameter choice. Shells with $x\le 0.33$ price below $3/10$ ($d=5$: cost $10x/11$); the dual support of the lens reaches $5/14>0.33$, so the shortfall sits in the shells $0.33<x\le5/14$.

**Audit flag.** The $29/96$ in `old_notes/3-10_lens_partition.md` §10.5 does not reproduce: at $X=N^{1/3}$ the $d=5$ table with $A_6\le1$ costs $\max(10k,\,x-k)=10/33$ ($K=N^{1/33}$), since $A_5<1$ there. The conclusion (a fixed loss over $3/10$) is unchanged.

**What would close it.** Position-space windows: around $a_0=\sqrt{N/S}$ (slope band $S$) the phase $hN/(a_0+t)$ has $t^\nu$-coefficient $c_\nu=hN^{(1-\nu)/2}S^{(\nu+1)/2}$. If degree $\nu-1$ polynomial phases could be summed in polylog time per window, band $S$ costs $N^{1/(2\nu)}S^{1/(2\nu)}H^{1+1/\nu}$ with $H(S)=\sqrt{N/S}/W$, worst at $S=1$ (the diagonal), and the rebalanced exponent is
$$w_\nu=\frac{\nu+2}{2(2\nu+1)}:\quad \nu=4:\ \tfrac13,\ \ \nu=5:\ \tfrac7{22},\ \ \nu=6:\ \tfrac4{13}\approx0.3077,\ \ \nu=7:\ \tfrac3{10}\ \text{exactly}.$$
So a polylog evaluator for **degree-6 polynomial exponential sums** (with the usual precomputation budget $\le N^{3/10}$) would reach $3/10$ on the whole lens with the existing window mechanism. Degree 2 (theta/Gauss reciprocity) and degree 3 (Hiary/`Cubic*`, `Lemma55*`) are what the project has; degrees 4-6 are not known in polylog time (Li tables are the $K^{d(d-1)/2}$ substitute, priced above). Near-diagonal wedge $|a-b|\le N^{3/8}h^{-1/4}$ is an incomplete Gauss sum evaluable in polylog, but it contains only $N^{5/24}$ hull vertices, so it removes nothing.

**Remaining exponent.** Rigorous-conditional best: $9/28$ ($3/140$ over $3/10$), conditional on the R2-type identity and the $hS$ remainder estimates. $3/10$ needs either an $N^{1/10}$ compression of the balanced dual sum on shells $x\in(0.33,5/14]$, or polylog evaluators for degree-6 phase sums. No such tool is in the frequency-localization toolbox; no Lean lemma is started because there is nothing sound to state yet (the identity it would rest on is the open item above).

### Intuitive picture of the barrier

Think of the lens as a thin curved sliver along the hyperbola $ab=N$, where the sliver's lattice points carry weight $N-ab$. Two ways to read the same sliver:

- **Position view.** Points within distance $W$ of the curve are few ($\approx W\log$) and are found by factoring the integers $m\in(N-W,N]$. Points deeper inside are far from the curve, so their weight is a smooth function and only low frequencies see them.
- **Frequency view.** A weight that is smooth at scale $W$ has dual frequencies up to $\sqrt N/W$ in each direction, i.e. $M=N/W^2$ dual pairs $(n,k)$. Wider window means fewer dual pairs.

So $W$ is a dial: turn it up and the position side costs more, turn it down and the dual side costs more. Along the **diagonal** $a\approx b\approx\sqrt N$ the curve is flattest (curvature radius $\approx\sqrt N$), so on a dual block of length $K$ the phase $2\sqrt{Nnk}$ bends only slowly and one needs many Taylor terms (degree $\ge 6$ to hit $3/10$) before a block looks polynomial. Away from the diagonal the curve bends faster, blocks are shorter but low-degree. The 3/10 plan sets the dial for the **column end** $a\approx Y$, where the dual is short and cubic tools suffice. Near the diagonal the same dial setting leaves $N^{2/5}$ dual pairs (cut cells), $N^{1/10}$ more than the budget, and the cubic toolbox cannot compress them. The barrier is therefore: **a flat curve needs high-degree phase sums, and the toolbox stops at degree 3.**

### Follow-up: structural routes around degree 6 (both priced, neither closes)

1. **Change of variables $(u,v)=(n+k,n-k)$.** The dual phase is $\tfrac{\sqrt N}2\sqrt{u^2-v^2}$: in $v$ it is quadratic with coefficient $\sqrt N/(4u)$ plus a quartic $\sqrt N v^4/(16u^3)$. At $X=N^{2/5}$ ($u\approx N^{1/5}$) the quartic stays $\le1$ only for $|v|\le N^{1/40}$, so one needs $N^{7/40}$ windows per $u$: total $N^{3/8}$. Worse than the $d=4$ table ($0.3545$).
2. **Single-variable phase.** The dual phase depends only on $m=nk$: $\sum_m D_{\rm bal}(m)\,e(2\sqrt{Nm})$. In $m$-windows of length $J=N^{0.225}$ the phase is cubic, so Hiary's cubic applies, but the weight $D_{\rm bal}$ (balanced divisor count) is arithmetic. Writing $nk=m_0+\rho_n+ni$, each $n$ gives a cubic in $i$ with coefficients keyed by $(n,\rho_n=-m_0\bmod n)$; there are $N^{1/5}$ values of $n$ per window and $N^{0.175}$ windows, again $N^{3/8}$. Aggregating over $n$ needs structure in $(n,\rho_n)$; `old_notes/4-15_q1_q2_phase_aggregation.md` found none (full-occupancy, distinct keys).
3. **Degree-6 evaluator.** Hiary §4.3's table is exactly the degree-$d$ Li table already priced above ($K^{d(d-1)/2}$ keys); it is not polylog without that table, and the table size is what produces $9/28$. A polylog degree-6 evaluator would be new mathematics (no reciprocity iteration is known past degree 2-3).

**Remaining exponent:** $9/28$ (table route), $3/140$ above target. The sharp open question is now: can the table of degree-$d$ keys be shrunk using the one-parameter ($m_0$) / two-parameter ($n,\rho_n$) families that actually occur, instead of the full $K^{d(d-1)/2}$ box?

**Test of the shrinking question (degree-4 keys, $\nu=1..3$, resolution $K^{-\nu}$, balanced blocks, $N=10^{14}$).** Below the box size, distinct keys $\approx$ blocks (419/439, 2685/2769, 300/300). Oversubscribed, occurring keys fill the entire box: 64 of $2^6$ and 729 of $3^6$ with 81k and 54k blocks. So the one- and two-parameter families are equidistributed in the key box; there is no sparse sub-family, and the $K^{d(d-1)/2}$ size is sharp. The table route stays at $9/28$.

**Literature and Euler-Maclaurin check.** Li (arXiv 2609.29949) gives $N^{9/28+o(1)}$, which matches the optimum of the table family above; no published divisor-sum algorithm is below $9/28$. Hiary's best single-point zeta exponent ($4/13$, Annals 2011) stops at cubic sums with small cubic coefficient, consistent with there being no polylog degree $\ge4$ evaluator. Euler-Maclaurin on a cut cell: the dual (stationary) count per frequency $h$ is the derivative range $hSW$ over the cell, so with $H_c$ modes the total is $H_c^2\sqrt{NS}$, and the sawtooth truncation needs $H_c$ far above $N^{1/15}$ for exactness; at the diagonal ($S=1$) this is $\ge N^{1/2}$. It also rederives the smoothing identity (see `old_notes/4-15_euler_maclaurin_actual_weight.md`). EM on the 1D dual variable $m$ would give $N^{3/10}$ blocks at $X=N^{2/5}$ (derivative range $\le1$ on $K=X^{3/2}/\sqrt N$), but only for a smooth weight; $D_{\rm bal}(m)$ is arithmetic, and per-$n$ blocks have derivative range $\gg1$.

### What the old plan was, and the two-curve sandwich

**Old plan** (`ThreeTen/Arch.lean`: `LensSplit` with I1 exact split into low forest + cut subtree, `BalancedTransfer` with I2 sending the high-product lens part to a balanced dual target): evaluate the forest for $m\le P$ and *transfer* the cut part to the dual side, with a lens product cap. I2 is the R2 identity, which is false (see above); the cap is false. So the plan has no live mechanism for the cut part.

**Sandwiching the sliver between two smooth curves.** Take the curves $ab=N$ and $ab=N-W$. (i) The strip between them holds $\approx W\log$ lattice points, found exactly by factoring $m\in(N-W,N]$ at cost $W$. This is the high-band mechanism; it does not care about Farey geometry. (ii) Inside the inner curve the weight is the polynomial $N-ab$, but its lattice sum has a sharp boundary at $ab=N-W$, i.e. the same lens problem at $N-W$; to avoid that the weight must be blended smoothly across the strip, and a transition of width $W$ has $M=N/W^2$ dual frequencies. Bounding by two curves alone only trades the sliver for a strip of the same arithmetic content: dropping the strip is not allowed (it carries $\Theta(W)$ lattice points with signs set by $\psi$), and the strip has to be resolved or dualized. Error $\to0$ needs $M=O(1)$, i.e. $W\approx\sqrt N$; the cost is $W$. The achievable dial is $W=N^{3/10}$ against $M=N^{2/5}$, or balanced $W=M\text{-cost}=N^{9/28}$.

**Geometry of the sliver at the diagonal.** In $(u,v)=(a+b,a-b)$ the hyperbola is $u=2\sqrt N+v^2/(4\sqrt N)-\dots$, a parabola of curvature radius $\sim\sqrt N$. A strip of weight-depth $W$ has $u$-thickness $W/\sqrt N=N^{-0.2}$ for $W=N^{0.3}$: **thinner than one lattice spacing**. Each column $v$ meets it in 0 or 1 points, decided by $\{2\sqrt N+v^2/(4\sqrt N)\}$. The arc looks straight to the lattice over $|v|\lesssim N^{1/4}/\sqrt q$ where $q$ is the denominator of the local lattice direction; cells with large $q$ (the cut cells) are short, so many are needed ($N^{1/3}$ per dyadic slope band, the Balog-Barany count).

## 3. Order

Final statement (1) → exact identity (WP1) → seams (WP3, WP4) in parallel with forest hookup (WP2) → budgets (WP5, WP6) → assemble (WP7) → hygiene (WP8).
Do WP1–WP4 now with the pieces stated as hypotheses (sorry-free, using the interface structures); this surfaces mismatches before the mid and low evaluators are finished.
