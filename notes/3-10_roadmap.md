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
| High modes | **certificate complete, no hypotheses in-repo** (`HighBandUnconditional.highBand_certificate_of_external_factoring`) | cost-formula-vs-execution ties, section 5 |
| Repeated-factorization TM2 | done; premise discharged from the pinned external theorem (~95%) | none |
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

## 5. High modes: status and gap list (audited)

**Proved, standard axioms only** (`#print axioms`: propext, Classical.choice, Quot.sound; no `sorry`):
`HighBandUnconditional.highBand_certificate_of_external_factoring` = the full certificate
`highBand_splineBernS_and_spectral_large_column_total_bit_time_certificate` with `M` and `hTime` produced from the pinned
Lake dependency (`HighBandMinFacFromFactoring`, `Factoring.subexponentialRate`; AI-generated, not human-audited, not copied in).
So **no algorithmic hypothesis remains in this repo** for the high band; the old "port the minFac theorem" item is closed.
What the certificate states, for $N\ge N_0$, $Y^{30}\le N^{11}$, $1\le A\le Y$, $H\ge N^{1/15}$: (i) exact small-column term
$\pi^2\sum_{a<A}aB_2(\{N/a\})$; (ii) large-column harmonic sum = table-backed floor-grid pair sum + error $\le 2/N$;
(iii) a TM2 witness for repeated factorization (decode + product correct, time $\le C m^{\eta/6}$ per integer); (iv) window factorization
work $\le C N^{3/10+\eta/2}$; (v) work + cache bit-cost formula $\le C N^{3/10+\eta}$.

**Gaps for an honest unconditional closure (none is analytic):**
1. **Cost is a formula, not an execution (R5 analogue).** (iii) is a real TM2 statement; (iv)-(v) are ledgers. `highBandEtaSpectralDualCacheMultiQueryBitCost`
   = word-ops $\times$ `Cword (W S)^2` with `Cword` a free parameter; nothing proves a program whose run has that cost and returns the pair sum.
   The value side is fine (tables are fixed-point `GFx` arrays; `FromTables = floorGridValue` is proved).
2. **Per-pair arithmetic is uncharged.** `highBandFactorizationWork` charges $(J+1)\cdot|\text{pairs}|$ as unit operations, and the cache cost charges only the
   table query. Not charged: the floor index of $\xi=(T/a)(N-ab)$ (big-integer division), the factor $a/T$, rounding and accumulation of $Q\approx N^{3/10}$
   terms, and the band-membership test. Each is polylog bits, so it is absorbed by the $\eta$ slack, but it is not in the theorem. Fix: one lemma
   `work + polylog(N)*(J+1)*|pairs| <= C N^{3/10+eta}` plus a stated bit-cost for those operations.
3. **Accumulated rounding.** The pair sum is an exact real sum of table values times $a/T$. A fixed-point accumulation needs per-term error $\le 1/(NQ)$,
   i.e. $O(\log N)$ extra bits; not stated (cost impact is polylog; accuracy statement is missing).
4. **`H` must be an executable value.** The theorem takes real $H\ge N^{1/15}$ and `T=H 2^{j+1}`; the final algorithm must fix a rational/dyadic $H$
   (e.g. $\lceil N^{1/15}\rceil$) and the floor index must be computed on it. The mid-band uses `cubicCutoff N=\lfloor N^{1/15}\rfloor+1`; seam in section 7.
5. **Enumeration glue.** The pair set `highBandBandInteriorPairSet` is a `Finset` defined by predicates; the TM2 factoring output feeds divisor generation
   only through the cost proxy `highBandDivisorGenerationBitCostUpperBound`, not a machine that emits the pairs.
6. **Seams are not here:** $A$ vs $X_0$, $Y$ vs the forest, $H$ vs mid-band cutoff, unit conversion (TM2 steps vs word ops) all live in section 7 / `FinalAssembly`.
Do not add more word/bit-cost refinements; items 2, 3 and 5 are the only worthwhile Lean work and none changes the exponent.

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

**Grouping columns so the fractional part is easy.** Grouping $g$ adjacent columns $v=v_0+j$ turns $\{F(v)\}$ into $\{\alpha+sj+\beta j^2+\dots\}$ with slope $s=F'(v_0)$ and $\beta\approx1/(4\sqrt N)$ at the diagonal. While the quadratic term is negligible this is a linear floor sum (Euclid, polylog), and that grouping *is* a Farey cell; the cut cells are where $\beta j^2$ cannot be dropped. Keeping $\beta$ gives a quadratic floor sum / theta sum: polylog per mode $h$ (Mordell/Gauss reciprocity), $H$ modes per block, blocks of length $T_\nu$ set by the first dropped term. The priced exponents are $w_\nu=\frac{\nu+2}{2(2\nu+1)}$: quadratic blocks ($\nu=3$) $5/14=0.357$, cubic blocks ($\nu=4$) $1/3$, Li tables $9/28$. A direct quadratic floor sum without modes costs hull size $\approx L\,N^{-1/6}$ per window, which reproduces the $N^{1/3}$ per band. Grouping along arithmetic progressions of columns (step $r$) multiplies $\beta$ by $r^2$ and is worse. So grouping columns reaches exactly the known ladder and no better.

**Coefficients of the column phase and non-adjacent grouping.** On a block $a=a_0+t$ the phase is $hN/(a_0+t)=\Lambda\,g(t/a_0)$ with $\Lambda=hN/a_0$, $g(u)=1/(1+u)$, so $c_\nu=\Lambda(-1/a_0)^\nu$: a geometric sequence. In a window of length $T$ the normalized sizes are $\Lambda\rho^\nu$ with $\rho=T/a_0$; the degree needed is $d\approx\log\Lambda/\log(1/\rho)$ and the whole key tuple $(\Lambda\rho^\nu\bmod1)_{\nu\le d}$ is a curve parametrized by just $(\Lambda,\rho)$. The occupancy test shows this curve is equidistributed in the $d$-torus at the table resolution, so no interpolation in $(\Lambda,\rho)$ beats the box (the dependence on $\Lambda$ is through $\Lambda\rho^\nu \bmod 1$, not smooth). Non-adjacent columns $a=a_0+rj$ replace $\rho$ by $r\rho$ (worse: higher degree for the same length). Columns $a=cd$ ($c$ fixed) give $hN/(cd)$, the same problem for $N/c$ with dual length multiplied by $c$ (self-similar, worse). No pattern found that lowers the degree.

### Research plan: polylog degree-$\le6$ block sums (needed for $3/10$)

**Literature (search 2026-12-28).** Hiary (Annals 2011, arXiv 0711.5005) gives cubic sums with small cubic coefficient by van der Corput iteration; the iterated sum "is not necessarily cubic and can be of high degree" and is handled by evaluating to a tolerance, not exactly. No source found extending this to quartic or higher phases (Weyl-sum literature is estimates, not algorithms). So this is open as far as the search shows.

**What we have.** Degree 2: exact reciprocity (Mordell/Gauss, `Mordell*`, `Quad*`). Degree 3 with small cubic term: Taylor-absorb the cubic into quadratic prefix moments (`Cubic*`, low modes $q_3=0$), plus the table for large cubic coefficient.

**Obvious generalization and its price (computed).** Absorb coefficients $\nu=3..d$ by Taylor-expanding $e(\gamma_\nu t^\nu)$ into monomial-weighted quadratic sums (polylog each). Terms needed $\approx\prod_{\nu\ge3}\max(1,A_\nu)$ per window. Optimizing the window length in the dual model ($A_\nu=\sqrt N X^{(1-\nu)/2}T^\nu$) gives cost $\ge N^{1/2}$ at $x\ge1/3$ (and $N^{x}$ at best, no gain over enumeration): the product of absorbed sizes grows faster than the window length saves. So plain absorption works only while $\prod A_\nu=N^{o(1)}$, i.e. it is the degree-3 small-coefficient regime already used, and cannot supply degree 6.

**Concrete sub-questions for a degree-6 route.**
1. Does Hiary's iteration (quadratic reciprocity on the leading part, keep the perturbation) close for $\nu=4,5,6$ when the lower coefficients are the geometric family $\Lambda\rho^\nu$? The tolerance-based argument needs the perturbation to stay of controlled degree after each step; check the degree growth of the iterate against $\rho$.
2. Use the geometric (two-parameter) structure: the phase is $\Lambda g(t/a_0)$ with $g=1/(1+u)$, i.e. *rational*, not a generic polynomial. Caution: a Mobius change of $u=a_0+t$ does **not** preserve the integer lattice, so the usable symmetries of $\sum_u e(\Lambda'/u)$ are only integer translations and the B-process involution $\Lambda'/u\leftrightarrow2\sqrt{\Lambda'\nu}$ (one B-step leaves $\Delta=\Lambda'T/a_0^2>1$ dual terms for every column window with $a_0<\sqrt{\Lambda'}$, so a window never collapses to $O(1)$ dual terms in the lens). The question is whether alternating B-steps and short-window Taylor truncations reaches a regime where degree-3 evaluators apply; a degree-bookkeeping computation (not yet done) decides it.
3. Cost accounting target: per window polylog after a precomputation $\le N^{3/10}$; windows $N^{1/14}h^{1/7}$ at the diagonal for degree 6.

**Degree bookkeeping along B-step / window iteration (result: invariant).** For $\sum_{a\sim A}e(\Lambda'/a)$, $\Lambda'=hN$, the phase magnitude is $\Phi=\Lambda'/A$ and the length is $A$. One B-step gives $\sum_{\nu\sim V}e(2\sqrt{\Lambda'\nu})$ with $V=\Lambda'/A^2$ and the **same** magnitude $\Phi$. In a window of relative size $\rho=T/\text{length}$ the $j$-th normalized coefficient is $\Phi\rho^j$ on *both* sides. Hence the degree needed ($\Phi\rho^{d+1}\le1$), the window count $1/\rho=\Phi^{1/(d+1)}$, and the per-window obstruction are unchanged by any number of B-steps; the only effect of a B-step is on the integrality constraint $\rho\ge1/\text{length}$ (it binds on the dual side when $V$ is small). So alternating B-steps and Taylor truncation cannot lower the degree: the degree is a function of $\Phi=hN/A$ alone, minimal at $A=\sqrt N$ where $\Phi=h\sqrt N$ and $d=6$ gives $N^{1/14}h^{1/7}$ windows. Any degree-6 route must therefore *evaluate* degree-6 windows, not reduce to degree 3 by iteration; Hiary's 4/13 for zeta comes from cheaper-than-polylog-per-window bookkeeping inside the iteration (shrinking lengths with tolerance), which is the structure to imitate, not the window count.

**Precise target lemma ($T_6$).** For real $\gamma_1,\dots,\gamma_6$ with $|\gamma_\nu T^\nu|\le\Phi\rho^\nu$ (geometric family, $\Phi\rho^7\le1$) evaluate $\sum_{t<T}e(\sum_{\nu\le6}\gamma_\nu t^\nu)$ to accuracy $2^{-p}$ in $\mathrm{polylog}$ time after an $N^{3/10}$ precomputation. Remaining exponent without $T_6$: $9/28$.

## 8. Order of attack

1. Middle-mode items 1–3 (the only real research risk; everything else is engineering).
2. In parallel, low-mode items 1–4 (independent files).
3. High-band gaps 2, 3, 5 (section 5), low priority.
4. Assembly (section 7), starting items 1–2, which can begin now against the existing interfaces, then 3–6 once the evaluators land.

Li 9/28 route audit and gap list (what is formalized, undischarged hypotheses): `notes/9-28_li_audit.md`.
