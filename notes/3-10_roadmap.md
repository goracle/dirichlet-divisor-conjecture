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

### Degree-6 research thread: Hiary mechanism dissected, and why it stalls on the lens (2026-12-28)

Sources read in full text: Hiary arXiv 0711.5005 (§2 Tables 1-2, §3-4 outline) and Lewis-Brereton arXiv 2607.15310 (MGS algorithm, §3.1-3.4.2, conclusions). Scripts: scratchpad `model.py`, `m2.py` (cost models below; heuristic, not theorems).

**1. What Hiary's mechanism is.** For a window of length $L$ with phase $x t^2/2+\sum_{\nu\ge3}\gamma_\nu t^\nu$ ($x=\phi''$ reduced mod 1), one B-step (approximate Gauss reciprocity) gives a dual sum of length $xL$ with the same quadratic structure, $\gamma_\nu\to\gamma_\nu x^{-\nu}$ at first order. Normalized sizes $A_\nu=\gamma_\nu L^\nu$ are invariant (this is the degree invariance already in the notes). What is *not* invariant is the perturbation parameter $\varepsilon_\nu=A_\nu/(L^2x)$ (relative variation of $\phi''$ across the window): $\varepsilon\to\varepsilon/(x\,x')$ per step, so the cubic term eventually stops being perturbative. Reciprocity (with the tolerance/order-increase of Lewis-Brereton: keep Taylor remainders $E_q$ of rising order while $|24\Phi_3 y/x^2|<1$) is usable exactly while $\varepsilon_3\lesssim1$. The kernel sum where it stops has length $L_f=\sqrt{A_3}$ ($\varepsilon_3=1$), not polylog.
 * Hiary stops earlier, at kernel length $A_3$ (his $c\le K^{\mu-3}$, $A_3=K^\mu$), and tabulates $(a,b,c)$ on that kernel: $L^3\cdot A_3=A_3^4=K^{4\mu}$ cells. Check: zeta, $A_3=t^{-1/2}K^3$, blocks $t^{1/2}/K=A_3^4$ gives $K=t^{5/26}$, exponent $4/13$ (his Table 1, $\beta=5/26$). So the $4$ in $K^{4\mu}$ is $3+1$: kernel $L^3$ for $(a,b)$ at resolution $L^{-1},L^{-2}$ times $A_3$ cells for $c$.
 * Degree-3 specific: only that the table has a single extra parameter $c$ (cells $A_3$) and that the quartic term is Taylor-absorbed ($A_4\le1$). For degree $D$ the same bookkeeping gives table $=L^3\prod_{\nu=3}^{D}A_\nu$ (cells per coefficient = its normalized range $A_\nu$).
 * Lewis-Brereton push to $\varepsilon_3=1$ and sum the kernel directly: per block cost $\sqrt{A_3}$; zeta total $t^{1/4}K^{1/2}$, best $K=t^{1/6}$, exponent $1/3$. Their $t^{[0.25,0.3]}$ is a finite-$t$ range ($10^{23}$-$10^{35}$), and they themselves state the quartic "reductive bound" (their eq. 119: $\Phi_3L\sim x$ blocks further truncation) and keep $t^{1/4}$ as open.
 * Observation (heuristic, not in the literature as far as read): Hiary's table at kernel $\sqrt{A_3}$ instead of $A_3$ costs $A_3^{5/2}$ and gives zeta exponent $5/17\approx0.294<4/13$ ($K=t^{7/34}$).
 * Ideal ladder for zeta (Hiary Table 1, polylog degree-$d$ evaluators, no table): $1/4,1/5,1/6$ for $d=3,4,5$. The lens needs $\nu=7$ (degree 6) for $3/10$ because its phase is $\Lambda=h\sqrt N\ll a_0^2$ (zeta has $\Lambda=a_0^2$) and $H=N^{1/2-w}$ modes must be summed.

**2. Why the mechanism does not iterate on the lens (new, decisive).** Window at the diagonal $a_0=\sqrt N$, $h\sim N^{1/2-w}$, $T=N^{1/2-\sigma}$: $x_0=2\phi''=2hN^{-1/2}=N^{-w}$ is *tiny*, not $O(1)$ as in zeta. First B-step shrinks to length $N^{\tau-w}$ ($\tau=1/2-\sigma$); $\varepsilon_0=T/a_0=N^{-\sigma}$, but $\varepsilon_1=\varepsilon_0/(x_0x_1)=N^{w-\sigma}/x_1$. A second perturbative step needs $\sigma>w$ ($T<N^{1/2-w}$), while a nontrivial dual needs $T>N^{w}$ (EM-trivial below, derivative range $<1$). Both hold only if $w<1/4$. At $w=0.3$ the Hiary/MGS iteration performs **one** step and stalls; the remaining dual sum has length $N^{\tau-w}$ and keeps all $A_\nu=N^{1-w-\nu\sigma}$ ($A_3,\dots,A_6=N^{0.4,0.3,0.2,0.1}$ at the $\nu=7$ operating point $\sigma=0.1$). So there is no cascade of shrinking lengths to exploit, and degree $\ge4$ cannot be reduced away.

**3. Priced intermediate degrees (cost model: windows $N^{1/2-w+\sigma}$ vs table, one B-step, box $=(N^{\tau-w})^3\prod_{3}^{D}A_\nu$, Taylor-absorb $A_{D+1}\le1$).** Best lens exponent: $D=2$: $0.357$ ($5/14$), $D=3$: $0.3335$, $D=4$: $0.327$, $D\ge5$: $0.327$ (saturates; real Li tables reach $9/28=0.3214$ at $d=4,5$). Without the B-step the box $L\,A_2\prod A_\nu$ gives $0.375$ for every $D$. Saturation reason: the table is a product $\prod A_\nu$, and at the $3/10$ point it is $N^{1.0}$ against a budget of $N^{0.3}$. **Target lemma $T_6$ therefore asks for a compression of the key box by $N^{0.7}$**, and the occupancy test (above) shows the keys fill the box. A polylog $T_6$ with only $N^{3/10}$ precomputation cannot come from tabulation of generic keys; it would need an exact reciprocity-type identity for degree $\ge4$ phases, which none of Hiary, Kuznetsov-type theta methods or Lewis-Brereton provides (their iterates are approximate, perturbative in $\varepsilon$, and fail exactly when $\varepsilon\ge1$).

**4. Hybrids.** Table for top coefficients plus Taylor absorption for the tail is exactly the $D$-ladder in item 3; the best hybrid is $D=4$ at $\approx0.32$ (Li $9/28$). Using the two-parameter family ($\Lambda,\rho$) does not shrink the box (occupancy). Summing over $h$ first gives geometric series, i.e. back to the sawtooth lattice count.

**Verdict.** No route to polylog degree-6 evaluation found; the Hiary mechanism is approximate reciprocity valid only while $\varepsilon_3\lesssim1$, and on the lens it survives one step. Remaining exponent unchanged: $9/28$. Cheapest remaining open directions: (a) a genuinely non-perturbative treatment of the dual after the first step (dual quadratic coefficient $\approx N^{w}$ with relative variation $N^{w-\sigma}$: a sum with large smoothly varying $\phi''$, i.e. a second Poisson step on a non-quadratic phase, the $A^2B$-type exponent pair) priced as an exponent-pair computation; (b) the $5/17$-type improvement (stop at $\varepsilon=1$) only helps zeta, not the lens.

**Outside-the-box probes (2026-12-28, analytic, no new numerics; all negative or circular).**
1. *Phase depends only on the ratio.* $e(Nh/a)$ is constant on rays of the $(h,a)$ lattice, so the whole 2D sum is $\sum_{p/q\ \text{reduced}}e(Np/q)\,m(p,q)$ with multiplicity $m$. In a Farey cell $(u,v)$ (det 1) the phase is $e(Nh_1/a_1)\cdot e(\pm Nt/(a_1(sa_1+ta_2)))$: arithmetic constant times a smooth Möbius phase of size $N/(a_1 a)$. Cells with $a_1\approx\sqrt N$ have $O(1)$ smooth phase, but then each cell holds $O(1)$ points: this is the cut-cell count again ($N^{1/3}$ per e-fold). The incomplete Ramanujan sum $\sum_{p\le P}e(Np/q)$ ($P\approx N^{1/5}\ll q$) has no closed form.
2. *Integer shifts act unipotently.* Shifting the window by integer $s$ maps the key $\gamma\mapsto P_s\gamma$ with $P_s$ an integer binomial matrix, so keys of different windows are related exactly, but the relation is just "prefix sums over shifted windows", which does not shrink the table.
3. *Squares trick* $\nu=\mu^2+r$ turns the dual phase into $2\sqrt\Lambda(\mu+r/2\mu-r^2/8\mu^3+\dots)$ on rows of length $2\mu$; Poisson in $r$ over a full row returns exactly the stationary frequencies $k\approx\sqrt\Lambda/\mu$ with phase $e(\Lambda/k)$, i.e. the original B-step (involution). No new structure.
4. *Sum over $h$ first* gives the Dirichlet kernel at $g(t)=\delta t+c_2t^2+c_3t^3+\dots \bmod 1$ (integer part of the slope removed); the sum is dominated by $t$ with $\|g(t)\|\lesssim1/H$, i.e. lattice points within $1/H$ of the curve (the high-band regime). Window count there is $T/H$ plus near-solutions, again enumeration.
5. *B-step is an involution* ($\Lambda/a\leftrightarrow2\sqrt{\Lambda\nu}$), so an AB-type recursion can only gain through the window-splitting (A) steps, which are exactly the lossy part; any algorithm of this shape is priced by the exponent-pair optimum for the same sum, and beating $9/28$ by it would be a new exponent-pair-level result for the divisor problem (Huxley's $131/416\approx0.3149$ is the analytic record).

**Numerical tests (2026-12-28, scratchpad `ab.py`, `vor.py`).**
* *Pure AB-process optimum (exponent model).* State (window length $l$, phase size $\Phi$, relative size $\rho$), moves A (split: $l\to l'$, $\Phi\to\Phi(l'/l)^2$, cost $l-l'$) and B ($l\to\Phi/l$, $\Phi,\rho$ unchanged), terminal when derivative range $\Phi/l\le1$ (EM, polylog). Dijkstra over a $1/600$ grid, diagonal $a_0=\sqrt N$, $h=N^{1/2-w}$: windows exponent $=1/2-w$ exactly, **B is never used**, total $=1-2w$, break-even $w=1/3$ (0.3334 on the grid). So an exact-reciprocity AB recursion with polylog terminal is the Sladkey/Voronoi barrier. With terminal evaluators of degree $D$ (terminal when $\Phi\rho^{D+1}\le1$, B still never helps) the model reproduces the ladder $5/14,1/3,7/22,\dots,3/10$ for $D=2,3,4,\dots,6$. A second Poisson step is therefore provably useless in this idealization: it cannot change $\rho$, and $\rho$ is the only quantity that sets the terminal degree.
* *Voronoi resonance identity (verified).* For smooth $w(n/X)$: $\sum_n d(n)w(n/X)e(2\sqrt{Nn})=$ main $+\sum_k d(k)\int w(x/X)e(2\sqrt{Nx})[4K_0-2\pi Y_0](4\pi\sqrt{kx})dx$, resonant at $k=N$ with width $|k-N|\lesssim\sqrt{N/X}$ (here $N=10^6$, $X=400$: window half-width 50 predicted; truncation error $175,\,26,\,14,\,3.9,\,0.14,\,1.4\cdot10^{-3}$ at half-widths $50,\dots,1600$, i.e. $\approx16\times$ the nominal width for $10^{-3}$ accuracy with this bump). So each dual dyadic shell $X=N^x$ is *exactly* a short-interval divisor sum $\sum_{|\kappa|\lesssim N^{1/2-x/2}}d(N+\kappa)K(\kappa)$ with $K$ a smooth, nearly linear-phase kernel (phase slope $4\sqrt{X/N}<1$). Price per shell: $\min(N^x,\,N^{1/2-x/2})$ (enumerate the dual, or factor the window), peaking at $1/3$ at $x=1/3$; below $3/10$ only for $x\le0.30$ or $x\ge0.40$. The unresolved shells $x\in(0.30,0.40)$ are exactly the gap in the notes. This is the dial $W\cdot H=\sqrt N$ again, now as an exact identity.
* *What closing the gap would mean, as one sharp statement.* Evaluate the moments $\sum_{k\in(N,N+W]}d(k)(k-N)^j$, $j\le J=O(\log)$, for $W$ up to $N^{1/3}$ in time $N^{3/10}\approx W^{0.9}$ (sublinear in the number of integers in the window), i.e. count lattice points in a thin hyperbolic strip faster than listing them. Columns $a\le W$ are trivial; for $a>W$ each column holds $\le1$ point and the count is $\#\{a: N\bmod a>a-W\}$ with polynomial weights, a Beatty-type problem with modes $h\lesssim a/W\le N^{1/6}$ and amplitude $W/a$: the same structure at smaller size, no gain found. This is the cleanest formulation of the barrier: *sublinear short-interval divisor sums*.

**Reconciliation with Hiary §4.4 (ordinary table, degree up to 12), 2026-12-28.** §4.4 tabulates sums of length $M$ and degree $S=3+\lfloor\log N/\log M\rfloor\le12$ (for $M\ge N^{1/9}$) with $|\beta_s|\le N/(4M^{2s-3})$, i.e. normalized sizes $A_s\le NM^{3-s}$ (decay ratio $1/M$ per degree), by dyadic chopping (4.48) plus FFT tables of the sums (4.54). Its grid size is $\Lambda M^3\prod_{s\ge3}\min(M^s,\,NM^{3-s})\le N^{4}$ (4.57-4.59), independent of $S$: so degree 6 is covered by the ordinary table with polylog queries, and no infinite-series compression is needed below degree 12. The earlier pricing agrees once the cap $\min(M^s,A_s)$ is included (previous model used $A_s$ alone, giving $0.327$; with the cap the one-B-step model gives $0.3215\approx9/28$ for every $D\ge4$ up to 12, matching Li, scratchpad `m3.py`). The difference from the $3/10$ premise is the size of $N_{\rm H}\approx A_3$: the table costs $\approx A_3^{4}$ (bound) or $3m+\sum_s\min(sm,\alpha_s)$ (exact box). At the $\nu=7$ point ($\sigma=0.1$, kernel $m=0.1$, $A_3=N^{0.4}$, $A_s=N^{0.4},N^{0.3},N^{0.2},N^{0.1}$ for $s=3..6$) the exact box is $N^{1.2}$ (bound $N^{1.6}$), not $N^{0.3}$. Note this point sits exactly on §4.4's decay condition ($\rho=N^{-\sigma}=1/L$ with $L=N^{1/2-\sigma-w}$, equality iff $\sigma=(1/2-w)/2=0.1$), so the *query* side is fine; the *precomputation* is what fails. A table $\le N^{0.3}$ needs $A_3\lesssim N^{0.075}$, which forces $\sigma\ge0.164$ and then windows cost $N^{0.364}$. Caveats: the one-B-step reduction ($m=\tau-w$) is assumed valid; §4.4's own Phase-2 reduction needs $\varepsilon\lesssim1$ which on the lens stalls after one step (above), so even the $9/28$-type value is the table family's optimum rather than something Hiary's iteration delivers.

## 8. Order of attack

1. Middle-mode items 1–3 (the only real research risk; everything else is engineering).
2. In parallel, low-mode items 1–4 (independent files).
3. High-band gaps 2, 3, 5 (section 5), low priority.
4. Assembly (section 7), starting items 1–2, which can begin now against the existing interfaces, then 3–6 once the evaluators land.

Li 9/28 route audit and gap list (what is formalized, undischarged hypotheses): `notes/9-28_li_audit.md`.

### Binomial-family batch over harmonics j (probe, 2026-12-28)

Setting: N=M^10, n=M^2+s, a_j=M^4(M+j), h_j=ceil(n a_j^2/N), q_j=sqrt(N h_j/n). Write q_j = M^4(M+j) + c_j.

- Integer part: e(M^4(M+j)G(k)) = e(M^5 G(k)) e(j theta_k), theta_k = M^4 G(k) mod 1: a 1D nonuniform-to-uniform transform, but only for the lattice part. The full phase is q_j G(k) with q_j = a_j + c_j, and the weight e(c_j G(k)) depends on j, so the batch does NOT reduce to one NUFFT; the residual kernel below is what remains and it is full rank.
- Residual: with m_j = ceil(s(M+j)^2/M^2) (at most 3s+1 pieces), c_j = -M^4 s(M+j)/(2n) + M^6 m_j/(2n(M+j)) + small. The first term is linear in j and folds into theta_k. The second gives kernel e(kappa_m G(k)/(M+j)), kappa_m ~ M^4 m/2.
- Numerical test (SVD, tol 1e-3, M=40..120, s=0..3): the residual kernel is full rank on every constant-m piece and on the whole batch (e.g. M=120: 108/120, 115/120, 117/120 for s=1,2,3). No low-rank compression. This does not exclude a structured non-low-rank transform.
- Not a quadratic chirp: G(k)=k-k^2/(4n)+k^3/(8n^2)-..., and the cubic phase kappa u k^3/(8n^2) is ~M^2 m, not negligible.
- Open: a fast structured transform for e(kappa u_j G(k)), u_j=1/(M+j).

### Pricing the two structured routes for the residual kernel (2026-12-28)

Residual kernel: e(kappa_m u_j G(k)), u_j = 1/(M+j), kappa_m ~ M^4 m/2, M=40..240, s=1..3 (piece m=2s).

- **Bluestein/chirp-z (bilinear removal per block).** After removing the best-fit separable + bilinear phase on a B x B block, the leftover phase swing is 370, 1.2e3, 5.7e3, 2.8e4 for B=2,4,8,16 (M=60, s=1) and grows like M^2 at fixed B (M=60,120,240: 370, 1451, 5747 at B=2). Already at B=2 the non-bilinear remainder is >>1, because u_j is nonlinear in j, so kappa*u_j*k is not bilinear. Blocks collapse to single points: cost M^2 per (n), i.e. M per query, no gain over direct summation. Failure mode: the 1/(M+j) node, not G's cubic term, is what breaks the chirp.
- **Farey/lattice-line mixing.** Partition the (h,a) box H x T into lattice lines of direction (dh,da), length L points, h-extent s=dh*L. Along a line the phase is N dh/da - N D/(da a), D = cross product ~ dh*a0. Taylor sizes A_nu = s*a0*rho_line^(nu-1) with rho_line = da*L/a0, against the fixed-h window sums A_nu = h*a0*rho^nu. So lines lose a factor a0/T in A_nu unless s <~ H*T/a0, and the number of evaluator calls HT/L is >= the H calls of the fixed-h windows (L<=T). Dominated: no exponent gain. (Mediant chains (p+kp')/(q+kq') reproduce exactly the 1/a node.)
- Net: both routes reduce to the same full-rank rational-node kernel; 9/28 unchanged.

### Poisson in j on a constant-m_j piece (2026-12-28)

Per piece, the DFT over j of w_j e(kappa m G(k)/(M+j)) (Hann window, k = M/4, M/2, M-1; M=60,120,240; s=1,3) has 99-100% of bins above 1e-3 of the peak: no sparse dual. Total phase swing over a piece is 2e6, 3e7, 5e8 at M=60,120,240 (~M^4.1), vs piece length <= M/s. Phase derivative per unit j >> 1, so the dual is fully aliased. Negative: Poisson in j does not smooth the wrap, it returns the same full-rank kernel.

### Butterfly factorization test of the residual kernel (2026-12-28)

Complementary-block ranks (rows R = piece length ~M/2 for s=1,m=2; cols M; row block R/2^a x col block M/2^(L-a); tol 1e-3 and 1e-6, identical): every block has rank = min(block dims), e.g. M=480: (198x3)->3, (99x7)->7, (49x15)->15, (24x30)->24, (12x60)->12. Balanced blocks: rank 6,12,15,24 at M=60,120,240,480 (grows ~M^0.8-1), never below min(dim). A butterfly (O(1) rank on complementary blocks) does not exist in the natural ordering; the tested blocks are rank-saturated so they carry no compressibility at all. Quotient-remainder structure (lambda = K_m/d with K_m = (m/2)(M^4 - sM^2 + s^2) minus a small term) is not exploited by any ordering tested here.

### Butterfly block ranks under arithmetic orderings (2026-12-28)

Same complementary-block test (M=120,240,480; s=1,m=2; tol 1e-3) with rows ordered naturally, by frac(lambda_d), by quotient floor(lambda_d), and columns naturally / by frac(G) / by frac(M^4 G): every block of every ordering is rank-saturated (rank = min dim), including a random-permutation control, with identical balanced-block ranks 12, 15, 24. No ordering drops any block below its smaller dimension. Caveat: the complementary blocks have area ~M, so a generic matrix is already full rank there; the test can only detect compressibility at larger block sizes, which this piece (M<=480, ~M/2 rows) cannot supply. Needs M>=~2000 with a larger-piece family (small s) to say more.

### Exact integral + adapted dual correction: stationary-term count (2026-12-28)

With u = sqrt(1+x/n) the sum of w(k) e(lam G(k)) equals the integral plus a Poisson series whose l-th term has phase 2 n lam (u-1) - l n (u^2-1): quadratic in u, so every term is a closed-form Fresnel/erf integral. Terms with a stationary point need l in [lam/sqrt(1+M/n), lam]. Count over pieces (s=1,3; lam = kappa_m/(M+j)): mean 1.7e3, 6.7e3, 2.7e4, 1.1e5, 4.3e5 for M=60..960 at s=1 (ratio to M: 28, 56, 112, 225, 450; ~M^2), s=3 about 2.6x larger. Subtracting an integer frequency l0*k from the phase shifts the interval and leaves the count unchanged (length lam M/(2n) ~ M^2 m /4), so the integer-part removal does not shrink the correction. The correction series needs ~M^2 m terms vs M for direct summation, and summing it is again a chirp sum of the original type (the involution). Negative. (A first version of the test, subtracting floor(lam) from lam, was wrong: G(k) is not integer valued.)

### Exact discrete (Newton/binomial-basis) phase expansion of the residual kernel (2026-12-28)

Write e(lam G(k)) = e(sum_i C(k,i) Delta^i phi(0)), phi(k)=lam G(k); only Delta^i phi(0) mod 1 matters (C(k,i) integer). Exact discrete increment: Delta phi = 2 lam/(u_k+u_{k+1}) with u_k^2 = 1+k/n, i.e. the discrete stationary condition is the continuous one shifted by half a step: no new resonances. Window sizes C(M,i)|Delta^i phi(0)| (mpmath, 60 digits; s=1, m=2, j=M/2):
- M=60/120/240: i=3: 285 / 1170 / 4740 (~M^2); i=4: 2.8 / 5.9 / 12.2 (~M); i=5: 0.031 / 0.033 / 0.035 (O(1), small); i=6: 3.5e-4 / 2.0e-4 / 1.1e-4 (~1/M).
So in the exact binomial basis the piece phase is a degree-4 polynomial with a small degree-5 perturbation (A_5 ~ 0.03) and negligible degree >=6; the "degree 6" count in monomial coordinates overstates it by the 1/i! and Newton-basis factors. This does not make the sum polylog-evaluable (A_3 ~ M^2, A_4 ~ M are not small), but it fixes the relevant terminal degree of the batch at 4 + epsilon.

### Table-model re-optimization over the operating point E, with the full phase (2026-12-28)

Correction first. The batch phase is the full q_j G(k), q_j = a_j + c_j, not the residual c_j G(k) alone. The split a_j = M^(E/2-1)(M+j) (j-linear, exact integer part of the linear term) is a type-1 NUFFT in j only when the remaining weight e(c_j G(k)) does not depend on j; it does. So the "integer part is cheap" statement in the binomial-family section above holds only for the lattice part, and the table must be priced on the full phase. The residual-only sizes in the Newton-basis section (A_i = M^(5-i), "degree 4 + eps") are the sizes of c_j G, not of the phase a table indexes; a table priced on them (that analysis gave N^{23/70} at E=10, then w=5/16 after re-optimizing E) was wrong and is withdrawn.

Full-phase Newton-basis sizes (mpmath, 80 digits, E=10, s=1, j=M/2, M=30,60,120): |Delta^2 phi| ~ M^3 (>>1), |Delta^3 phi| = 33.5, 67.4, 134.9 (~1.1 M), |Delta^4 phi| = 0.0927, 0.0467, 0.0234 (~2.8/M), |Delta^5 phi| ~ M^-3, |Delta^6 phi| ~ M^-5, |Delta^7 phi| ~ M^-7 (C(M,7)|Delta^7| ~ 0.02-0.04). So the phase is degree 6 in the binomial basis (matches T6) with Delta^3 on the full torus. General E: |Delta^i phi| ~ M^(E/2+2-2i).
Model: N=M^E, a_j=M^(E/2-1)(M+j), n~M^2, k<M (window T=a0/M forces n~H=M^2, so w_E = 1/2-2/E; E>=10 required for M^3 queries <= N^{w_E}). Block length L: cells_i = L^i min(1, M^(E/2+2-2i)), Delta^1 by FFT (factor L); Box(L) = L prod_{i>=2} max(1,cells_i); distinct blocks at level L: M^4/L; dense level where they cross; precompute exponent P(E) in M; feasible iff P(E) <= E/2-2.
- E=10: P=3.546 (N^0.3546, worse than 1/3), infeasible. E=11: N^0.3265, infeasible. E=12: N^0.3031 (feasible but w_E=1/3).
- Break-even E* = 56/5 (numerically 11.2020), w = 1/2-2/E* = 9/28 = Li's exponent, exactly (to the model's resolution). Independent confirmation that the model is the right accounting.
- Idealized savings (a dimension removed entirely): dropping Delta^3: E*=10.91, w=0.3167; dropping Delta^2: w=0.3182; dropping Delta^3 and Delta^4: E*=10.50, w=0.3095. None reaches 0.3.
Caveats: analytic bookkeeping (box occupancy not simulated); each cell assumed polylog via dyadic recursion; this prices only the table component. No arithmetic mechanism removing a table dimension is known.

### Hyperbola split of the dual (Voronoi) shell: same ladder, weights absorbed (2026-12-28)

For a dual shell sum_{n~X} d(n) K(n), X=N^x, write n=rs, r<=sqrt(X): d(n)=2*#{(r,s)} so the weights are exactly 1 once r is fixed; the inner sum is the pure smooth sum over s~S=X/r of e(2 sqrt(N r s)) (no divisor coefficient left). On an s-block of length B the Taylor sizes are A_nu = sqrt(NX)(B/S)^nu. With a polylog degree-d evaluator needing A_{d+1}<=1, B/S=(NX)^{-1/(2(d+1))}, cost per r is (NX)^{1/(2(d+1))}, shell cost sqrt(X)(NX)^{1/(2(d+1))} = N^{x/2+(1+x)/(2(d+1))}. Combined with the other shell regimes min(N^x, N^{1/2-x/2}): worst shell exponent d=2: 5/14 (x=2/7), d=3: 1/3 (x=1/3), d=4: 7/22, d=5: 4/13, d=6: 3/10 (x=2/5). This is the same ladder as the lens analysis (w_nu with nu=d+1): the dual hyperbola box (r,s) is the lens (h=r, a=dual index), so nothing new beyond T6. Without a degree-d evaluator the direct B-process dual gives Sum_r min(X/r, r sqrt(N/X)) ~ X per shell.

### Slicing the lens along a+b = const (the diagonal Farey direction) (2026-12-28)

u=(a+b)/2, v=(a-b)/2, hyperbola u^2-v^2=N. A slice u=const is the line a+b=2u, which is the tangent direction (1,-1) of the hyperbola at the diagonal, not transverse to it. Summing the quadratic summand N-ab=N-u^2+v^2 along the slice is exact (three power sums), leaving the single boundary term psi(sqrt(u^2-N)). Cost to cover the arc |a-sqrt N|<=T is the number of slices, T^2/(2 sqrt N) (u-extent), so N^{0.3} reaches T=N^{0.4}, versus T horizontally: a real gain near the diagonal, but it is exactly the slope-1 node of the Sladkey/Farey tree: slicing direction (q,-p) at tangent slope p/q covers an arc l at cost ~ kappa l^2 q, and the total over all directions is the Balog-Barany count N^{1/3} per e-fold (lens barrier picture, section 1). Far from the diagonal (u >> sqrt N) sqrt(u^2-N) = u - N/(2u) - ..., the boundary phase is h N/(2u): the ordinary Dirichlet/lens reciprocal sum again (a=2u). So the rotated slicing reproduces the known N^{1/3} per-e-fold cost; the diagonal vertex is the cheap node, not a new regime.

### Where the Sladkey tree's nodes sit relative to the diagonal (measured, 2026-12-28)

`cuberoot/plain_sladkey.py` trace, t = sqrt(N) - (x_lo+x_hi)/2 per node. N=1e12 (17847 nodes), N=1e14 (96600 nodes): node fraction with t <= N^0.4: 1.4% and 0.7%; t <= N^0.45: 6.2% and 4.1%; work fractions the same to within 10%; essentially nothing within N^0.3. Deep nodes concentrate somewhat toward the diagonal (N=1e14: of nodes with depth >= 17, the top 5% by depth, 12% have t <= N^0.4 and 22% have t <= N^0.45) but remain a minority. A diagonal strip absorbed at cost N^{3/10} (tangent slicing, half-width N^0.4) therefore removes ~1% of the forest and the fraction falls with N; it does not by itself shrink the lens.

### Position-space matching |q n^2 - 4Np| <= C sqrt N is the dual gap shell (2026-12-29)

Hits (n, p/q), q <= Q = N^{1/6}, n ~ sqrt N, p/q in [1/4,1]. Multiply by q: with m = nq and r = pq, m^2 - 4N r = q(q n^2 - 4Np), so a hit is exactly a near-square resonance |m^2 - 4Nr| <= q C sqrt N, i.e. ||2 sqrt(N r)|| small, for r = pq <= Q^2 = N^{1/3}: the Voronoi dual gap shell n' = r ~ N^{1/3} (notes above), with multiplicity #{(p,q): pq = r, q <= Q} = the lens divisor weight. Counts: ~N^{1/3} candidate fractions (equivalently r <= N^{1/3}), expected hits ~ N^{1/6} (measured at N=1e12, q<=400, n<=4 sqrt N: ~4 per q, Poisson-like for squarefree q, ~2x for non-squarefree q from the m=sn alias). Locating hits = finding m <= N^{2/3} with m^2 mod 4N <= q C sqrt N (lattice points near the parabola r = m^2/(4N)). Blocks of fractions cannot be certified empty: f(r) = 2 sqrt(N r) varies by sqrt(N) w over an r-window w, the fractions are spaced N^{-1/3} >> N^{-1/2}. Determinant/hull arcs for this parabola: L = kappa^{-1/3} = N^{1/3}, arcs = N^{2/3}/N^{1/3} = N^{1/3}. No method below N^{1/3} known for locating the hits; Coppersmith-type lattice search needs x <= N^{2/3} > sqrt N, outside the proven range. Unverified: that every m(M)>P cut cell corresponds to exactly one such hit with that weight.

### Quadratic floor sum by residue classes (parabola-cell probe)

Goal: exact F = Σ_{x<X} ⌊(a x²+b x+c)/m⌋ in cost far below X (needed: ≲N^0.05 per parabola cell of length N^{1/4}).
- Euclid swap fails: the inverse of a parabola contains a square root, so the swapped sum is not a floor of a polynomial.
- Harmonic expansion fails: sawtooth error needs ~X^0.6 harmonics (X=2000, m≈10^6: error 15, 2.2, 0.94, 0.2 at H=1,10,100,300).
- Residue classes x=x0+qk: quadratic coefficient a q²/m ≡ α mod 1. Over random a, m=10^9+7, min_{q≤Q}‖a q²/m‖ ≈ 0.4/Q (not the Heilbronn worst case Q^-1/2). Each child is ⌊(s k²+B'k+C')/m⌋ with s/m=α, plus an explicit integer-polynomial part.
- Child = linear floor sum (Euclid, polylog) + "ghost" corrections where the α k² term pushes a point across an integer. Measured ghost fraction ≈ |α|K²/3 per class term (matches within 15%), so ghosts per cell ≈ 0.13K³ for L=QK.
- Cost per cell with one ghost enumerated at unit cost: L/K + 0.13K³, optimum K~L^{1/4}, cost ~L^{3/4}. An earlier claim of L^{2/3} ignored the ghost count and is withdrawn.
- Recursion on children does not exist in this form: a child has α≈1/Q and length K≈√Q, and ‖α q'²‖ only wraps for q'≳1/√α≈K, i.e. classes of length ≤1.
- Open: the ghosts of all q children satisfy frac(θ_j k+φ_j) ∈ [1−αk²,1) with θ_j in arithmetic progression in x0. That is the original 2D lattice problem again. Batching them below unit cost each is the only remaining route.

### Collective ghost count is the original problem again (residue-class architecture closed)

- Exact (checked, 4437 = 4437 over K=40 blocks, q=883): for block k the ghosts are the j<q with (P(j+qk) mod m) < |s|k² (s>0; top window if s<0). With x=j+qk the collective count is #{x<L : r_x < w(⌊x/q⌋)}, w(k)=|s|k²: residues of the *same* quadratic r_x=P(x) mod m below a threshold growing quadratically in the block index.
- Fixed k, in j: a j² + (2aqk+b) j + const mod m. The leading coefficient a/m is the full-size original one (not small), so the j-direction has no small curvature to exploit; only the linear coefficient is an AP in k, and that AP is exactly the shift x→x+q, i.e. the original structure.
- Each fixed-k window count is a length-q quadratic floor-sum difference. Cost recurrence T(L)=Q+2K·T(Q), L=QK, K~√Q: T=n^e requires 1.5e ≥ 0.5+e, so e≥1. The recursion has no nontrivial exponent below 1; it only trades cost between levels.
- Conclusion: no collective count below the one-level L^{3/4} was found; the AP of linear coefficients cannot offset the full-size quadratic dependence in j.

### Dual-parabola and hyperbolic coordinates on the actual lens

- The hyperbola ab=N is its own dual (x=N/y), so "invert the local parabola" returns the hyperbola method; the square-root dual only appears after approximating by a parabola. No new representation.
- Hyperbolic coordinates u=a+b, v=a−b: ab≤N ⇔ u²−v²≤4N, so one slice u=const costs one isqrt (exact). Verified at N=10^12: columns |a−√N|≤T (T=300,1000,3000) match brute force exactly, with rectangle part a+b≤2⌊√N⌋ in closed form and one isqrt slice per u>2⌊√N⌋. Slice count ≈ T²/(2√N)+O(1).
- General direction (p,q): slices px+qy=c; each is an arithmetic progression with an isqrt endpoint; cost per cell qκℓ²/2 slices + polylog for the rectangle floor sum; no sag constraint, but slope drift δℓ adds q·δℓ slices. Same optimization as the Farey tree: total ≍N^{1/3}.
- Diagonal (q=1): cost T²/(2√N) means T≤N^{0.275} within an N^{0.05} budget, T≤N^{0.4} within N^{0.3}. Beyond the diagonal the slope drift 2t/√N needs rational slopes with larger q.
- Adaptive curvature: κ=2N/x³ varies; the optimum is the ∫κ^{1/3} hull count already in the Sladkey section.

### h-side structure of the lens: frequency orientation is the Farey slope

- Term (h,ℓ) of Σ_h Σ_a e(hN/a) after Poisson in a has stationary point a=√(hN/ℓ), where the hyperbola tangent slope is −ℓ/h. So the preferred cell direction for frequency (h,ℓ) is exactly slope ℓ/h = p/q (reduced). Frequency-dependent orientation = Farey node; no extra freedom.
- All harmonics of one node: (h,ℓ)=g(q,p). Phase at the stationary point = 2√(hℓN) = 2g√(pqN), linear in g. Summing over g at fixed node gives the Voronoi term e(2√(Nr)), r=pq, with multiplicity #{(p,q):pq=r}. This is the position-space "hit" / dual gap-shell identity already recorded; aggregation over h at fixed slope adds nothing new.
- Slope-resonance count (coprime p/q, q≤N^{1/6}, |p/q−1|≤2T/√N): matches (6/π²)Q²·2T/√N within 1% (N=10^12,10^15,10^18). Exponent log_N(nodes)≈0.24 at T=N^{0.4}, 0.29 at N^{0.45}, 0.33 at N^{0.5}, i.e. N^{1/3+τ−1/2}.
- Obstruction: the node count is a lower bound on cells (each resonance needs an e(2√(Nr)) evaluation), but the arc between resonances also needs cells of width (κq)^{-1/2}; the h-side gives no cheaper partition than the ∫κ^{1/3} hull count. Aggregation over neighbouring h is a geometric/finite-difference sum in g that returns the same Voronoi terms.

### Weights of Farey resonances and what the §4.4 table indexes

- Weight of node p/q, harmonic g (stationary phase of Σ_a e(hN/a+ℓa)): |amplitude| = (2hN/a³)^{-1/2} at a=√(hN/ℓ), times the smooth h-cutoff. This is smooth and nonvanishing in (h,ℓ); no node vanishes, no congruence restriction, no cancellation between neighbours beyond the generic phase e(2g√(pqN)). CORRECTION (audit): the bare stationary-phase amplitude is (hN)^{1/4}ℓ^{-3/4}=N^{1/4}g^{-1/2}q^{1/4}p^{-3/4}; with the sawtooth weight 1/(πh) of the original sum the coefficient is N^{1/4}g^{-3/2}(pq)^{-3/4}, and the phase is 2√(N g²pq), i.e. dual index n=g²pq, not n=r (g=1 is the coprime node). The r^{-3/4} weight holds only with the 1/h factor. Weighted counting identity = unweighted count times r^{-3/4}; the tail r>R contributes ≍ Σ d r^{-3/4}, which is why truncation at r≍N^{1/3} is forced.
- The §4.4 table is indexed by coefficient tuples (β_3..β_S) on a grid (size ≤N^4 in Hiary's bound, box N^{1.2} at the ν=7 point), not by position-space points or Farey nodes. "Nodes required by the table" is therefore not a defined subset of the Farey nodes. The table-plus-batching combination is the full-phase model already priced: E*=56/5, w=9/28.

### Coefficient-grid occupancy of the actual lens (single window a0=√N, T=N^0.4, H=N^0.2, blocks of length M=N^0.1)

- Exact coefficient map: block j (a=a0+jM+t), harmonic h: c_s=(-1)^s hN/a^{s+1} for the t^s term. All of (c_3..c_6) are functions of the two parameters (h,j): log c_s=log(hN)-(s+1)log a, so the image is a 2-parameter family inside the 4-dim grid, not a filled box.
- Measured (N=1e10..1e16): pairs (h,j)=N^{0.500}; box exponent (prod_s min(M^s,A_s)) 0.90 in this simplified count (the roadmap's N^{1.2} also includes the Λ·M^3 prefactor). Occupancy ≈ N^{-0.4} to N^{-0.7} of the box.
- Asymptotics: restricted table = N^{0.5} entries, each a length-M degree-6 sum. Queries alone (N^{0.5}) already exceed N^{0.3}; building entries directly costs N^{0.5}·M=N^{0.6}. A sparse image does not give a cheaper FFT: tabulating along a curve/surface is the original problem. Fewer blocks (larger M) lowers the pair count but raises the needed degree and table box (the E-optimization already priced, 9/28).

### Batching the h-ray through the §4.4 operator

- Operator: table value F(β)=Σ_{n<M} e(β_3n³+…+β_S n^S) = (S−2)-dim DFT of the M-point set {φ(n)=(n³..n^S)}, tabulated on a grid of ∏min(M^s,A_s) cells (FFT cost ≈ box). A query is a local Taylor/interpolation at a grid point: polylog, independent of M.
- Fixed block j: β=h·v_j, so F(h v_j)=Σ_n z_n^h with z_n=e(ψ_j(n)), ψ_j=Σ v_s n^s: the h-ray values are the first H power sums of M unit numbers.
- Exact batching without any table: type-1 NUFFT, nodes ψ_j(n) mod 1, frequencies h≤H: Õ(M+H) per block. Over all B=T/M blocks: B(M+H)=T+HT/M. The union of block node sets is the lens point set {N/a mod 1}, so the all-block h-batched sum costs Õ(T+H)=N^{0.4} = direct lens cost.
- Table route per block: H polylog queries, total HT/M (=N^{0.5} only for M=N^{0.1}, general N^{0.6−μ}, M=N^μ). The table never provides all H ray values faster than H lookups; the useful quantity Σ_h w_h F(h v_j) = Σ_n Ψ(ψ_j(n)) (Ψ=Σ_h w_h e(h·)) does not factor through block power sums, so the sawtooth weights cannot be summed before the block sums.
- Reuse across neighbouring j: v_j changes smoothly, but the 4-dim ray directions are distinct points of a 1-parameter curve; no shared projected transform found, only the union-of-nodes identity above (cost N^{0.4}).
- So the cost is min(T, HT/M) with M limited by the table box: that is the E-optimization (E*=56/5, 9/28), not N^{0.5}; the N^{0.5} figure is the M=N^{0.1} special case.

Conditions on the batching conclusion (from review): (1) table and global NUFFT are different algorithms: table HT/M plus box construction; global NUFFT ≈ T+H, crossover M≈H, but M is capped by the table box. (2) The global identity needs block-independent harmonic weights w_h; block-dependent cutoffs/coefficients must be included before claiming one NUFFT. (3) The NUFFT is approximate; its accuracy requirement must stay below the evaluator's error budget summed over all lens points. (4) The 9/28 conclusion is a statement inside the reconstructed §4.4 operator model, not an independent verification of Hiary's table construction and bounds.

### Audit of the E-optimization (E*=56/5, scratchpad aud.py)

Model: cost exponent (in M, N=M^E) = max(box, queries); box = L + Σ_{i≥2} max(0, iL+min(0,E/2+2−2i)); queries = 4−L (the M^4 triples (n~M², j<M, k-block)); feasible iff ≤E/2−2.
- Insensitive to the size assumptions: shifting every |Δ^i φ| exponent by c∈[−1,1] moves w only within 0.318–0.3235 (E*=11.0–11.33). Max degree 5, 7 or 13 gives identical E*.
- Binding term is the query count M^{4−L}: query exponent 3.5 → E*=10.20, w=0.3040; 4.5 → w=0.336. Each −0.5 in the query exponent ≈ −0.017 in w; w=0.3 needs about M^{3.4} queries instead of M^4.
- Unmodelled/untested: single block length L for the whole table (a multi-level or per-degree choice could lower the box); sizes measured at one (s,j) point; interpolation order/log factors; M^4 triple count assumes no sharing between (n,j,k). So 9/28 is forced by this model, and by the M^4 query count, not by the cap estimates; the query count is the lever.

### Sharing across j,k: the query phase is the dual product phase; 2D (h,m) blocking priced

- Exact form of the binomial-family query: phase q_j G_n(k) = 2√(N h_j)(√(n+k)−√n) with m=n+k, i.e. e(2√(N h m))·e(−2√(N h n)): a function of the product h·m (dual hyperbola box), times a prefactor depending on (h,n). The M^4 queries are the (h, m-block) pairs with h,m~M², i.e. the distinct values of r=hm~M^4 (the dual shell x=4/E). Hence the query count M^4 is the dual shell size and the model reproduces the hyperbola-split ladder.
- (n,j) pairs (M^3) map to only ≲3M² distinct integers h_j≈n(1+j/M)²; sharing in j is therefore sharing in h of an integer-indexed family, nothing algebraic beyond that.
- Within fixed h, windows [n,n+M) are differences of the cumulative sum G(h;m): the number of distinct breakpoints is the same M²/L per h.
- Joint blocking of h and m (2D block L1×L2): Newton coefficients Δ_x^pΔ_y^qφ have size M^{E/2+2−2(p+q)} (same as 1D with i=p+q), cells_{pq}=L1^pL2^q·min(1,size), queries M^{4−ℓ1−ℓ2}. Box adds all mixed monomials. Optimizing (ℓ1,ℓ2) (scratchpad b2.py): the optimum sits at ℓ1=0, ℓ2≈0.4, i.e. the existing 1D blocking; 2D E*=11.25 (grid resolution) vs 1D 11.205; w=0.3222 vs 0.3215. No gain: the extra mixed-monomial box costs as much as the saved queries.
- Level sets of h·m are exact phase-constant (first-order term vanishes along u=−v), but summing along them gives the divisor-restricted weight d_R(r), which is not smooth, so no table applies.
- Not checked: whether the prefactor e(−2√(N h n)) allows h-blocking (it can only add cost); per-degree block lengths remain open.

### Per-degree block lengths: not an independent freedom (baseline common-L result kept)

- Band-limit argument. F(β)=Σ_{n<L} e(Σ_i β_i C(n,i)) is a trigonometric polynomial in β_i with frequencies C(n,i)≤L^i/i!. Its Nyquist grid in coordinate i has L^i/i!·range_i cells, range_i=min(1,|Δ^iφ|). That is exactly the model's box factor (the 1/i! is a constant, not an exponent). So the grid resolution per degree is forced by the one block length L; a coarser grid needs interpolation order growing without bound (function oscillates on scale L^{-i}), and a finer one is wasted. There is no admissible independent L_i for the stored table.
- The one real per-degree freedom is dropping a coordinate whose phase contribution L^i|Δ^iφ|<1 (handled perturbatively); this is already inside max(1,·) in the box formula. Dropping a coordinate that is not negligible is the "idealized dimension removal" priced earlier (w=0.3167 best single drop), not available.
- Multilevel (sub-blocks of length L' inside parent L): a parent entry is a sum of L/L' child lookups along the orbit of the unipotent shift on the coefficient tuple, so each query costs L/L' lookups instead of polylog; query count in terms of lookups is M^{4−ℓ'}, i.e. the same as using the child level alone. The parent box is still the Nyquist box at length L. Multilevel therefore does not reduce either term; evaluating Σ_s T(A^s β) over the polynomial orbit is again an exponential sum.
- Why the box is the volume: F's Fourier support is only the L points φ(n) on a curve in d dims, but tabulating/evaluating at arbitrary query points is a d-dimensional NUFFT whose cost scales with the oversampled grid (the box). No near-linear algorithm for sparse (curve-supported) d-dim type-2 evaluation at arbitrary points is known to us.
- Optimum: collapses to a common L (ℓ*≈0.4 at E*≈11.2 in the 1D optimization); binding degree is the lowest one with size>1/L^i (Δ^3 on the full torus at E=10..11) plus the query count M^{4−L}.
- Prefactor: e(−2√(Nhn))·e(2√(Nh m)) with m=n+k combines to e(2√(Nh)(√(n+k)−√n)) = e(q G_n(k)), the small phase; there is no additional cancellation across (h,n) beyond that. For fixed k the (h,n) sum has phase derivative ≈ k√(Nh)/(2n^{3/2}) ≈ M^{E/2−2} k ≫ 1 (E/2−2=3.6): oscillatory, so a Poisson step in n returns the reciprocity involution already recorded.

### Type-3 NUFFT view of the table: no compression on the actual lens targets

- Problem: sources x_n=(C(n,3),…,C(n,S)), n<L (unit weights), spread X_i≈L^i/i!; targets β_q = the actual lens tuples (Newton coefficients mod 1, spread T_i=min(1,|Δ^iφ|)); output F(β_q)=Σ_n e(β_q·x_n). Contraction needed: Σ_q v_q F(β_q).
- Cost model (type-3, no assumptions on points): oversampled grid ∏_i X_i T_i per cluster plus (L+Q_cl)·w^d spreading/interpolation. Clustering the targets into boxes of grid size G: cost ≈ (#clusters)(G+L). With targets equidistributed on the torus (which the data indicate, below) #clusters≈min(Q, box/G), so cost = min(box+Q+L, Q·L) over the choice of G: exactly table-or-direct. Q·L = M^{4−ℓ}·M^{ℓ} = M^4 = the dual shell size, so direct weighted contraction is the plain dual sum.
- Measured kernel (actual lens targets, rows=(n,j) pairs, columns=k<L, entries e(2√(Nh)(√(n+k)−√n)), N=M^11, M=30,60, L=16..64, Q=3L): singular values are flat, σ_min/σ_max=0.28–0.33, full numerical rank at both 1e-3 and 1e-1. The kernel behaves like a random-phase matrix: no low-rank or butterfly compression for this source-target geometry (consistent with earlier residual-kernel results).
- Applying the target weights first (adjoint, type-1 from Q weighted targets to L outputs, then sum) uses the same grid, so it neither reduces outputs nor the box; only one scalar is needed but the transform still touches the box.
- Status: this is evidence of an obstruction (flat spectrum + equidistributed targets), not a proof of a lower bound. Remaining possibilities are arithmetic structure of the targets beyond equidistribution (they are values of one explicit function of (h,j)), which would have to be exploited by a different mechanism than clustering or low rank.

### Structured-transform audit of K_{q,k}=e(2√(N h_q)(√(n_q+k)−√n_q))

- Expansion in k around the block start: phase = Σ_i c_i k^i, c_i = 2√(N h)·C(1/2,i)·n^{1/2−i}·(−1)^{i+1}-type; sizes c_i ~ M^{E/2+2−2i} for h,n~M². Remainder after degree d is ~L^{d+1}c_{d+1}; need iℓ+E/2+2−2i<0 for the first dropped i, i.e. d+1 > (E/2+2)/(2−ℓ) with L=M^ℓ. At ℓ=0.4: E=10 → degree 5 (4.4), E=11.2 → 5 (4.75), E=12 → 5–6 (5.0). So the per-row kernel is a degree-5 polynomial-phase sum; chirp-z/Bluestein/reciprocity handle degree ≤2 only, and for degree ≥3 the only sublinear method is the §4.4 table itself.
- Local frequency c_1 mod 1 and curvature c_2 mod 1, etc.: block-centre frequency varies across rows by M^{E/2+ℓ−1}≫1 per unit h; with h_q=⌈n(M+j)²/M²⌉ the ceiling remainder δ_q=r_j/M², r_j≡−s(M+j)² mod M² (quadratic-residue sequence in j, recorded in the binomial-family section), moves c_1 by √N δ/(2n(1+j/M)) ~ M^{E/2−2}δ ≫ 1. Rows therefore fall in distinct frequency/curvature classes: classes needed to reuse a transform across rows = ∏_i L^i min(1,size_i) = the table box. Rows per class = Q/box, which equals ≈1 at the optimum of the model (box≈queries by construction). No reuse beyond what the table already exploits.
- Arithmetic parameterization (item 4) is the quadratic-residue structure already tested (full-rank residual kernel, butterfly blocks, Bluestein, Poisson in j: all negative, sections above).
- Costs: direct Q·L = M^4; table max(box,Q)≈M^{3.6}; a structured transform would need classes ≪ rows, which requires an arithmetic coincidence among the (δ_q, n_q) not found. Final status: no fast structured evaluation found; stop accelerating this table representation.

### Arithmetic dual sum: restricted divisor weight and residual sequence

Caveat: A_N(r) below is derived from the node/phase map (frequency (h,ℓ)=g(q,p), phase 2√(N g²pq)) and the table family (phase 2√(Nh m), (h,m) in a dyadic box), not extracted from the Lean evaluator's definitions; pinning its exact cutoffs to the evaluator is still to do.
- Weight: S=Σ_r A(r) e(2√(Nr)), A(r)=#{(h,m) in box: hm=r} (with gcd/g^{-3/2} refinements for harmonics). For the table family the box is h∈[M²,4M²], m≈n∈[M²,2M²], i.e. ratio O(1): A is the divisors-in-a-dyadic-window function of r (mean O(1), Hooley-type), r~M^4=N^{4/E}. Nothing smaller than the dual shell size.
- Thin diagonal band (|p/q−1|≤δ, the T-limited lens): A∈{0,1,2} (max 2 = (p,q),(q,p)), support ≈ δ·R sparse (measured R=1e6,δ=0.05: 26119 of 1e6; δ=0.01: 5530; R=1e7,δ=0.002: 10522), mean on support 1.7–1.9. So divisor concentration beyond "r has a divisor within δ√r of √r" is absent; there is no heavy-tailed multiplicity to exploit.
- Near-square structure: r=pq, u=p+q, v=q−p: phase √N u√(1−v²/u²)=√N u Σ_i C(1/2,i)(−v²/u²)^i, an even polynomial in v. With u=N^{1/6}, |v|≤N^{0.067}: term sizes N^{0.467,0.268,0.069} then <1, i.e. a per-slice even sextic sum (cubic in v²) over N^{0.067} terms; N^{1/6} slices; direct N^{0.233}. With |v|≤N^{0.1}: sizes N^{0.533,0.4,0.267,0.133}, degree 8. This is the diagonal-strip dual: the same T6/T8 ladder with the extra symmetry of only even powers; no polylog evaluator is known for e(P(v²)) beyond what Hiary's table gives.
- Phase interplay: f(r)=2√(Nr), f'(r)=√(N/r)=N^{1/2−x/2}: van der Corput/B-process on the r-sum is blocked because A(r) is not smooth; applying it in h (or m) at fixed other variable is the reciprocity involution (stationary h=Nm/ℓ²) already recorded.
- Residual sequence: r_j≡−s(M+j)²≡−s·j(j+2M) mod M², i.e. a quadratic polynomial in j mod M² (second difference −2s). Phases e(κ r_j/M²) are quadratic Gauss sums, exactly summable; but the kernel carries e(κ_m G(k)/(M+j)) whose dependence on j is rational, not polynomial, which is what the Bluestein/butterfly/Poisson-in-j tests found to be full rank. h=⌈n(M+j)²/M²⌉ hits ~3M² distinct integers about M/3 times each; r_j is the rounding error of that sampling, independent of A's divisor structure beyond that.
- Verdict: arithmetic cancellation in A: none found (O(1) mean, no concentration); structure in r_j: real (quadratic in j) but blocked by the 1/(M+j) kernel. Neither source gives a saving below N^{4/E}.

### Exact evaluator sum (from the Lean spec) and the diagonal-band even sextic

- Source: DirichletDivisor/AlgorithmSpec.lean, VoronoiSplit.lean (9/28 version; H=N^{9/28} there, H=N^{3/10} for the target). Exact dual sum: S = Σ_{m≤M} d(m)·mainTerm(x,m), mainTerm = d(m)(x/m)·hankelMain(4π√(mx))/(2π), M=((A+6)ln N)^4·N/(4H²) (≍N^{10/28} there, N^{0.4} at H=N^{0.3}); dyadic shells [X,2X) over (N^{9/28}, M]; hyperbola factorization Σ_{m≤M} d(m)f(m)=2Σ_{a≤b,ab≤M}f(ab)−Σ_{a²≤M}f(a²) (divisor_factorization, proved). Cost ledger fields: blockCost ΣX/K_X, tableCost K^6·min(K^4,1+A_X), rowCost K_X√X, diagCost √M, smallCost direct shells ≤N^{9/28}, localCost H integers.
- So the evaluator's weight is the unrestricted d(m) on the hyperbola region ab∈shell (a≤b); the "dyadic box (h,m) with O(1) ratio" restricted divisor model above applies to the binomial table family, not to the evaluator's global sum. The thin near-diagonal band (|a−b|≤δb) is only the sub-region around a≈b; the diagonal a²≤M is billed separately (diagCost).
- Coefficient family of a block in the hyperbola variables: phase 2√(N a(b0+t)) = Λ(√(1+t/b0)−1)+linear, Λ=2√(N a b0): two parameters (Λ,b0), universal series √(1+z)−1. Rescaling Λ'=Λ√(1+z0), b'=b0(1+z0) shows a length-L block sum depends only on (Λ',b'), but without integer-polynomial periodicity: a non-periodic 2-parameter table needs cells ≈ (Λ'-range·L/b')(b'-range·Λ'L/b'²) ~ N L² ≫ the Newton-box M^{3.6}; the periodic Newton representation is much smaller.
- Duality: Poisson in the b-block sends e(c√x) to e(c²/(4ℓ)) = e(Na/ℓ) (c²=4Na): the sqrt-phase family and the reciprocal lens phase are exchanged, so degree-6 blocks on one side are lens windows on the other; no evaluator-specific shortcut found.
- Diagonal band at the 3/10 point (T=N^{0.4}, H=N^{0.2}, δ=2T/√N=N^{-0.1}): dual pairs per window δH²/2=N^{0.3}; slices u=p+q≤2H=N^{0.2}, ≤N^{0.1} points each, phase sizes N^{0.5,0.3,0.1,-0.1}: even sextic. Direct N^{0.3} per window; a polylog even-sextic slice evaluator would give N^{0.2} per window (=H·polylog, the T6 count). The substitution w=v² gives nothing since the sum is over v, not over w.

### Occupied-cell audit of the (Λ,b0) coefficient surface (scratchpad surf.py)

Setup: N=M^{11.2}, a∈[M²,4M²) all integers, b0 in [M²,2M²) block starts spaced L, phase 2√(N a(b0+t)); Newton coefficients Δ^iφ(0), i=1..6, from 70-digit mpmath; cells_i=ceil(min(1,max|Δ^i|)·L^i/i!); unique cell tuples counted. Exact relations β4/β3=−(5/2)z, β5/β4=−(7/5)z, β6/β5=−(3/2)z hold over the reals (z=L/b0); mod 1 they are lost.
- Small L (L=M^0.4=4; M=12,16,20): Q=15552–120000 queries, box 3872: occupied fraction of the box 0.88, 0.98, 0.998 — saturated; surface fills the box.
- Box ≫ Q (L=M^0.9; M=16,20,24, Q=16896, 32400, 58752): occupied/Q = 1.000 for (Δ1..Δ4), (Δ1..Δ5), (Δ1..Δ6); 1.000 for (Δ2..Δ4); and 0.947, 0.976, 0.980 for the 2-coordinate projection (Δ3,Δ4) (box 2.5e5–2.9e6). So queries land in essentially distinct cells; Δ5,Δ6 add no occupancy information (they are functions of the same two parameters but never collide the 4D images), and even the (Δ3,Δ4) projection collides only 2–5%.
- Reading: the surface behaves like Q generic points; the algebraic relations produce no folding collisions at these sizes. This does not refute a compression via the unwrapped surface, but it rejects "fewer occupied cells than a generic table needs"; occupied cells ≈ min(Q, box). The earlier N·L² count was for a non-periodic 2-parameter tabulation (a different, worse representation), not an occupied-cell count; the periodic Newton box remains the relevant size.
- Caveat: M=12–24 is far from asymptotic; the quantization of small-range coordinates is crude; a cell-count is not an evaluator cost. Interpolation tolerance and Taylor remainder were not modelled.

### Verdict update on the coefficient surface; unwrapped transform reuse (scratchpad reuse.py)

- Updated verdict: modulo-one occupied-cell compression has been tested at finite scale (M=12–24) and shows no savings; this does not rule out direct evaluation/interpolation along the unwrapped two-parameter surface. Interpolation tolerance and Taylor remainder were not modelled, so this is a strong finite-scale audit, not an asymptotic injectivity result.
- Unwrapped structure: β_i(Λ,z)=C(1/2,i)Λz^i; fixed z is a ray in β, fixed Λ a curve; F(Λ,z)=Σ_{n<L} e(Λ P_z(n)), P_z(n)=G(zn) with G=√(1+x)−1 (monomial form), so nodes for z' are G sampled at spacing z' instead of z; they are shared only when z'/z=p/q (fraction 1/q of nodes).
- Reuse requires the node displacement across neighbouring queries to be ≪1 in phase. At E=11.2, L=M^{0.4}, Λ~M^{7.6}: (b0→b0+L) changes z by ≈L²/b0²=M^{-3.2}, phase displacement ≈ΛLδz/2 ≈ M^{4.8}; (a→a+1) changes Λ by Λ/(2a)~M^{5.6}, phase change over the block ≈ δΛ·G(zL) ≈ M^{4.4}. Both ≫1: neighbouring queries decorrelate completely.
- Measured: normalized overlap |⟨e(φ_q),e(φ_q')⟩|/L between neighbouring queries (M=16,24,32, L=12,17,23, N=M^{11.2}) is 0.03–0.39, the same as the random value 1/√L (0.29, 0.24, 0.21), even for the smallest steps a→a+1, b0→b0+1. No transform can be reused across adjacent queries without a fresh nonuniform transform.
- Closed: table-side transform reuse and cell-collision compression on the (Λ,z) surface. What remains is the global sum with unrestricted d(m) and the unwrapped-surface evaluator itself (a direct polylog method for Σ e(Λ G(zn)), which is T6).

### Global Voronoi sum: ledger break-even and what a new route must change

Exact (Lean, ShellCost.lean/AlgorithmSpec.lean): blocks per shell X/K_X, K_X=N^{-11/112}X^{3/8}; table keys K^6·min(K^4,1+A_X), A_X=√N K^4 X^{-3/2}; terminal rows K√X; M≍N/H²=N^{1−2w} (H=N^w).
- Write X=N^x, K=N^k, top shell x=1−2w. Blocks: x−k≤w, so k=x−w. Rows: k+x/2≤w. Keys (x>1/3, A<K^4): c·k+1/2−3x/2≤w with c=10 (6 from K^6 plus 4 from K^4). Substituting x=1−2w, k=1−3w: c(1−3w)≤1−2w, i.e. c≤(1−2w)/(1−3w). For c=10 this is w≥9/28 exactly (equality at 9/28, x=5/14, k=1/28; rows are also tight there? rows=k+x/2=1/28+5/28=6/28<9/28). So Li's 9/28 is the break-even of the single inequality "10k+1/2−3x/2≤w". At w=3/10 (x=0.4, k=0.1) blocks=0.3, rows=0.3, keys exponent=0.9: only the table fails, and the multiplier on k would have to drop from 10 to ≤4.
- Aliasing argument (exact): for a≤√X, b~X/a, the bilinear kernel e(2√(N ab)) has phase gradient ≈√(N b/a) per unit step in a and √(N a/b) in b, both ≥√(N/X)>1 for X<N, so any Fourier/type-3 method on a box of αβ pairs needs oversampling αβ√(N/X)/2 > αβ: the pairwise sum is aliased and only block-Taylor tables (T6-type) beat direct X; direct row cost is min(X/a, a√(N/X)) per row, Σ_a ~ X per shell (hyperbola-split ladder).
- Multiplicativity/divisor switching: Σ_{m} d(m)f(m) with d_2 is already fully used by the hyperbola identity (proved); coprime splitting by gcd reproduces the identity circularly (Σ_{δ|k}μ(δ)=[k=1]). Hankel: the amplitude is smooth (≍m^{-3/4}x^{1/4}) and the remainder is bounded, not evaluated (hankel_remainder_sum_N), so the kernel gives no separation of variables beyond the two exponentials e(±2√(mx)).
- Strongest bound obtained: the 9/28 ledger break-even derived exactly; any saving must reduce the key-count exponent c from 10 to ≤4 at the top shell (x=0.4), or change the blocks/rows relations.

### The key exponent c=10: what the ten powers are, and what could lower it (scratchpad shift.py)

- Table definition (TableBuild.lean, BlockTable.lean): T_r(K;q)=Σ_{k<K}(k/K)^r e(Σ_{j=1}^4 q_j (k/K)^j), real q_j split into an integer residue q_j mod K^j (table index) and a fractional part |f_j|≤1/2 absorbed into the polynomial amplitude (moments r≤d, polylog). Keys (q2,q3,q4,r) with q2∈[0,K²), q3∈[0,K³), q4∈Q, |Q|=min(K^4,1+A_X); the DFT over k outputs all q1∈[0,K). Entries K^{1+2+3}|Q|(d+1)=K^6·min(K^4,1+A_X).
- So c=10 = (1+2+3) from the three fully wrapped coordinates q1,q2,q3 plus 4 from q4; the "K^4" is the q4 residue range, not a query multiplicity (queries are the X/K blocks). Coefficient sizes at the diagonal row of the top shell: q_j≈N^{(1+x)/2+j(k−x/2)}; a coordinate is wrapped (full K^j) iff j<(1+x)/x; at x=0.4, k=0.1: q1..q4≈N^{0.6,0.5,0.4,0.3} vs K^j=N^{0.1,0.2,0.3,0.4}: q1..q3 wrap, q4 does not (A_X=N^{0.3}<K^4).
- Closed form of the ledger break-even: w=(c−1)/(3c−2): c=10→9/28, 9→8/25, 8→7/22, 7→6/19, 6→5/16, 5→4/13, 4→3/10. Removing the q3 coordinate gives c=7 (0.3158), removing q2 gives c=8 (0.3182); c=4 would need all three wrapped coordinates gone.
- Free block geometry (choose start shift s and length K'∈[K,2K) per block so that q3 mod K'^3 and q2 mod K'^2 land in windows C·K'^2 and C·K'): existence is easy numerically (M=30,K=17: 289 (s,K') trials per block; fraction of blocks with a good pair 0.07, 0.47, 0.88, 1.00, 1.00 for C=1,2,4,8,16). Accounting kills it: K' is the table modulus, so K distinct tables multiply the key count by K and cancel the factor K saved; fixed K with fixed tiling leaves only one global offset per row (cannot steer every block); allowing gaps of size K^γ filled directly gives w≥9/(28−γ), worse. Any free integer parameter of range P costs a factor P in tables or direct work, so choosing among options is neutral unless the choice costs nothing.
- Anisotropic/2D blocks: mixed monomials add coordinates (earlier 2D pricing: no gain). Analytic treatment of q1: it is the DFT output and costs K per key (K^5 DFTs of length K); evaluating only needed keys costs (X/K)·K=X, the direct sum.
- Obstruction type: architecture-specific (the table indexes full residues of the wrapped coefficients); not a lower bound for the problem.

### Change-of-representation candidates for the wrapped coordinates (analysis, no new experiment)

- Binomial/Newton basis: exact identity e(Σ C(k,i)Δ^iφ), Δ^i integer-periodic; box = Π L^i/i!·range_i, the same K^{1+2+3}|Q| up to constants (this is the earlier E-model). No change in c.
- Selective differencing: Weyl differencing gives |S|² (loses the phase needed for the exact sum); differencing that removes q1 is just translation, i.e. the DFT output already absorbed in the table. No gain.
- Poisson in k on a block: CORRECTED. The N^{0.4} figure used the unreduced q2 (≍N^{0.5}); on integer k the integer part of q2/K² contributes nothing mod 1, so the relevant derivative range uses the reduced residue: 2|q2|/K ≤ K. The full reduced phase has range W≈|2q2+3q3+4q4|/K with |q3|≤K³/2 and q4≈K³ (=N^{0.3}, not wrapped): W≈4K² (numerically median W/K=4K for K=50..400 with random residues; fraction with W<K is 0), i.e. the dual sum is longer than the primal by a factor ≈4K, dominated by the unwrapped quartic term; the quadratic term alone gives W/K=0.5. Gauss-sum structure: e(u k²/K²) with integer u is an incomplete quadratic Gauss sum of length K < modulus K², which FJK/Hiary renormalization shortens via the continued fraction of u/K², but the cubic and quartic terms are not rational-simple and the one-step reciprocity stall recorded earlier applies.
- Conclusion: the only live change of representation is a reciprocity-type step that leaves the higher coefficients controlled, which is exactly the Hiary stall.

### Reciprocity on the reduced quadratic core: go/no-go (no-go)

- Reconciliation: the reduced quadratic residue gives derivative variation ≤K (median 0.5K); the N^{0.4} estimate was for the unreduced coefficient and is withdrawn.
- Exact Legendre/Poisson dual of the full reduced phase P(k)=Σ q_j(k/K)^j: stationary map P'(k*)=ℓ, dual phase P(k*)−ℓk*, dual interval length W=|P'(K)−P'(0)|. At the top shell q4≈K³ is not wrapped (A_X=N^{0.3}<K^4) and q3 up to K³/2 is wrapped, so 4q4/K≈4K² and 3|q3|/K up to 1.5K²: W≈4K²≫K. The quadratic reciprocity cannot be applied to the quadratic core alone because the cubic/quartic terms dominate the derivative; their transformed coefficients cannot be controlled when W>K.
- For generic u=q2: Dirichlet approximations u/K²≈p/q with q≤K^θ leave a residual quadratic variation δK²≈K^{2−2θ}=K'^2 on blocks of length K'=K^{1−θ}: the quadratic coordinate is not reduced (this is the residue-class architecture, L^{3/4}).
- Go/no-go criterion (new coordinates strictly smaller than the old without lengthening) fails at the first condition: dual length W≈4K² > K. Closed as a concrete transformed-length obstruction, within this block shape; a block shape where q4 is wrapped/small would change this.

### Can a different block length make the quartic wrap? (no: wrapping is independent of K)

- Exact: for a block of K terms in b at row a, q_j = C(1/2,j)·2√(N a b)·(K/b)^j = K^j·f_j with f_j=C(1/2,j)·2√(N a b)·b^{-j} independent of K. So the ratio q_j/K^j, and hence whether coordinate j wraps (f_j>1), does not depend on k. On the diagonal row a≈b≈√X: f_j≈N^{(1+x)/2−jx/2}; wrapped iff j<(1+x)/x. At x=0.4: f_1..f_3>1, f_4=N^{-0.1}<1 for every k. "q4/K^4 becomes 1 at k=0.075" is not the case: q4=N^{4k−0.1}=K^4·N^{-0.1}. The quartic wraps only for x<1/3 (f_4>1), i.e. on lower shells; the quartic coordinate range A_X=K^4 f_4 is exactly what the ledger uses.
- Dual length of the reduced phase: W≈(2|q2|+3|q3|+4q4)/K with reduced |q2|≲K²/2, |q3|≲K³/2 (equidistributed, measured) and q4=K^4 f_4: W ≈ (K/2)·u2+1.5K²u3+4K³f_4 (u_i∈[0,1]). The quartic piece 4K³f_4≤K needs K≤N^{0.05/ }(k≤0.05 at x=0.4), but the wrapped cubic piece 1.5K²u3 is ≫K for typical residues at every K>1: W≤O(K) holds only for the fraction ≈1/K of blocks with |q3|≲K², and sup−inf of P' (non-monotone P') can only be larger. Freedom in the representative (adding integer-valued polynomials n_jk^j) shifts q_j by n_jK^j, hence c3=3q3/K² by multiples of 3K: it does not reduce |c3|≈K below K.
- Consequence: the reciprocal-length condition W≤O(K) conflicts with the table budget for every k: it requires q3 to be unwrapped (|q3|≲K²) which holds for ≈1/K of the blocks (measured fraction with W<K is 0 at K=50..400), independent of block length. The ledger need not be re-optimized for this route because no k satisfies the condition for generic blocks; architecture-specific, not a lower bound.
