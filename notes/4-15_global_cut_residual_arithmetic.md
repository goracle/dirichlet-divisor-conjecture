# Evaluating the global cut residual as one arithmetic object

> **Superseded in part.** §2's criterion is correct in substance but misstated in two ways,
> both corrected in [the criterion note](4-15_cf_cut_criterion_and_global_evaluator.md):
> the side test (2.2) is **false** (the exact test is \(a_1x+b_1y\le U_F\), not
> \(a_3x\le b_3y\)), and the \(T_F+\delta_F\) threshold with its \(O(P\log P)\) boundary
> layer is replaced by **exact** intrinsic thresholds \(\theta_F^L,\theta_F^R\) computable in
> \(O(1)\), so there is no \(\delta\) and no layer. The complement identity (3.1), its
> Corollary 3.1, Prop. 3.2, and §1 are unaffected.

**Verdict: no-go for "global arithmetic evaluation" as a strategy distinct from the one we
already have — but for a sharp reason that retires a whole family of attempts at once.**

Two results, one positive and one negative.

**Positive (§2).** The cut predicate is an *exact continued-fraction condition*. A band point
\((x,y)\) is a cut point iff, along the Stern–Brocot path of the rational \(y/x\), every mediant
\((a_3,b_3)\) with \(a_3b_3\le P\) fails to approximate \(y/x\) well enough to absorb it; the
threshold is the tangent intercept \(\mathrm{isqrt}(4a_3b_3n_1)+\delta_F\) with
\(\delta_F\in\{0,1\}\). Validated against the recursion at four scales: **0 mismatches at
\(N=10^{11}\), and 21 / 53 / 35 at \(10^{9},10^{10},10^{12}\) out of 11 978 / 35 367 / 290 052
points — every one of them fixed by \(\delta_F=1\)**. No tree traversal, no cell offsets, no
rectangle data: just the Euclidean algorithm on \((x,y)\) and one integer square root per step.

**Negative (§3).** With that characterization in hand, the exact complement identity is
\[
S_{\rm cut}
=\underbrace{\sum_{n_0<m\le n_1}c_{s,L}(m)\,d_{\rm forest}(m)}_{\text{the whole difficulty}}
\;-\;\underbrace{\sum_{F\ \rm retained}\mathcal B_F}_{O(P\log P),\ \text{closed form}} ,
\]
and the branch term is exactly what the existing weighted algebra evaluates in \(O(1)\) per
node. So **the cut residual is not a stubborn leftover: up to a term we can already compute, it
*is* the weighted short-interval divisor sum over the forest region.** Any \(\Delta^{2/3}\)
evaluator for it is, by this identity, a sub-\(N^{1/3}\) short-interval divisor-sum algorithm.
That is why none of the reorganisations has produced an exponent: they were all attempts to
compute a short-interval divisor sum by rearranging its lattice points.

Three concrete global routes were tried and each has an exact reason for failing, not a vague
one (§3). The sharpest is the hyperbola method: in a band of length \(\Delta=N^{2/5}\ll\sqrt n\)
each \(x\) carries **1.07 band points on average, at most 2 or 3** (measured), so quotient
blocks are singletons and there is nothing to group.

Commands run, files changed, and the exact numbers are in §§1–4. No Lean. Scripts:
[`correction_region_scripts/gc1.c`](correction_region_scripts/gc1.c),
[`correction_region_scripts/gc2.c`](correction_region_scripts/gc2.c).

---

## 1. Correction: the \(K\)-free support condition

§3.3 of [the root-batch note](4-15_fixed_p_root_batch_geometry.md) claimed that the union of
the root conditions \(z\equiv Kt\ (\mathrm{mod}\ 2p)\), \(K^2\equiv1\ (\mathrm{mod}\ 4p)\) is
exactly \(4p\mid t^2-z^2\). **The forward implication holds; the converse fails when \(t\) is
not coprime to \(2p\).** Worse, the claim contradicted §1C of the same note, which already had
the correct multiplicity identity — an internal inconsistency that should have been caught
there.

**Counterexample**, verified directly: \(p=9\), \(A=B=3\), so \(t=6\), \(z=0\) and
\(t^2-z^2=36=4p\). The root classes are \(K\equiv1,17\ (\mathrm{mod}\ 18)\), giving
\(Kt\equiv6,12\ (\mathrm{mod}\ 18)\); neither is \(z=0\). And
\(\mathrm{lcm}(\gcd(3,9),\gcd(3,9))=3\ne9\).

**Why.** With \(A=\frac{t+z}2\), \(B=\frac{t-z}2\) and \(K=2r+1\), the root conditions are
\(p\mid r(r+1)\) and \(p\mid rA+(r+1)B\). For each \(\ell^e\parallel p\) exactly one of
\(r,r+1\) is divisible by \(\ell^e\); if \(\ell^e\mid r\) then
\(rA+(r+1)B\equiv B\ (\mathrm{mod}\ \ell^e)\), and if \(\ell^e\mid r+1\) then
\(rA+(r+1)B\equiv-A\). So the **entire** prime power must divide \(A\) or \(B\). The condition
\(p\mid AB\) (equivalently \(4p\mid t^2-z^2\)) permits \(\ell^e\) to be *split* between \(A\)
and \(B\), which is insufficient.

> **Proposition 1.1 (support).** A root \(K\) exists for \((t,z)\) iff
> \[
> \operatorname{lcm}\big(\gcd(A,p),\ \gcd(B,p)\big)=p .
> \]
> **(multiplicity)** The number of admissible root assignments is
> \[
> M_p(A,B)=\prod_{\ell^e\parallel p}\big(\mathbf1_{\ell^e\mid A}+\mathbf1_{\ell^e\mid B}\big),
> \]
> the factor \(2\) occurring exactly when \(\ell^e\) divides both \(A\) and \(B\).

Support and multiplicity are kept distinct: \(M_p\ge1\) is support, and \(M_p\) itself counts
assignments. §1C of the root-batch note had \(M_p\) right; only the support claim was wrong.

**Validation** (`gc1.c`, scanning every \(p\le P+1\) over a 200-column slab per \(p\) and every
\(z\) in the band interval; ground truth = brute-force existence of \(r\) mod \(p\) with
\(p\mid r(r+1)\) and \(z\equiv(2r+1)t\)):

| \(N\) | \(z\) scanned | pass \(4p\mid t^2-z^2\) | pass \(\mathrm{lcm}\) | have a root | AB false positives | **lcm vs root** |
|---|---|---|---|---|---|---|
| \(10^{10}\) | 6 259 280  | 218 300   | 192 190 | 192 190 | 26 110 (12.0 %) | **0** |
| \(10^{11}\) | 19 660 900 | 475 158   | 416 726 | 416 726 | 58 432 (12.3 %) | **0** |
| \(10^{12}\) | 62 034 374 | 1 028 504 | 894 846 | 894 846 | 133 658 (13.0 %) | **0** |

**Audit of `kb.c`.** Candidate *generation* used `num % (4*p) == 0`, i.e. the too-weak
condition. But *membership* was then decided by the exact per-root congruence
`(z - K*t) % (2*p) == 0` against the recursion's own root list. So:

- the batch output was **unaffected** — that is why it cross-checked at zero mismatches;
- the scan/output ratios (138 / 207 / 300) count every \(z\) in the band interval and are
  **unaffected**;
- had the AB filter been used as the membership test, it would have **overcounted by 12–13 %**.

The no-go conclusion of that note therefore stands, but its §3.3 statement must be replaced:
the \(K\)-free support set is \(\{\mathrm{lcm}(\gcd(A,p),\gcd(B,p))=p\}\), not
\(\{4p\mid t^2-z^2\}\). This *strengthens* the obstruction recorded there — the \(K\)-free
description needs the prime-power divisibility structure of \(A\) and \(B\) against \(p\),
which is strictly more arithmetic information than a single divisibility.

## 2. An exact continued-fraction characterisation of \(\mathbf1_{\rm cut}\)

### 2.1 The descent rule, in closed form

Work in the node \(F=((a_1,b_1),(a_2,b_2))\) with chart \(t=a_1x+b_1y\), \(s=a_2x+b_2y\),
mediant \((a_3,b_3)=(a_1+a_2,b_1+b_2)\), \(D=a_3b_3\), and mediant functional
\(r=t+s=a_3x+b_3y\). Reading the children's own charts (the left child's second coordinate is
\(r\); the right child's first coordinate is \(r\)) turns `stepCore`'s rectangle conditions into

\[
\begin{aligned}
\text{left}&\iff u\le u_4\ \wedge\ A<r\le c_1+c_2+h, &A&=c_1+c_2+u_4+v_4,\\
\text{right}&\iff v\le v_5\ \wedge\ B<r\le c_1+c_2+w, &B&=c_1+c_2+u_4+1+v_5,\\
\text{branch (absorbed)}&\iff\text{neither.}
\end{aligned}
\tag{2.1}
\]

Both the side test and the survival test now have closed forms.

**Side.** \(t=a_1x+b_1n/x\) is minimised at \(y/x=a_1/b_1\), an endpoint of the node's Farey
interval, so \(t\) is monotone along the hyperbola within the node, and \(u\le u_4\) is the
condition that the point lies between that endpoint and the mediant tangency. An earlier
version of this note turned that into
\[
\text{left}\iff a_3x\le b_3y,\qquad \text{right}\iff a_3x>b_3y .
\tag{2.2, WITHDRAWN}
\]

> **WITHDRAWN.** (2.2) is **false**. \(t\le U_F\) and \(a_3x\le b_3y\) are half-planes with
> different normals, \((a_1,b_1)\) against \((a_3,-b_3)\), and they disagree on a lens at the
> mediant tangency: **150 / 227 / 365 / 613** band points at
> \(N=10^{9},\dots,10^{12}\). The monotonicity argument above is valid for a *fixed* \(m\),
> but the band contains many \(m\), and the two half-planes cannot coincide. The exact side
> test is the linear form \(t\le U_F\) in the **original** Farey vectors, with \(U_F\)
> intrinsic — see [the criterion note](4-15_cf_cut_criterion_and_global_evaluator.md)
> Prop. 1.1 and §1.3. Consequently the descent is a path in the Stern–Brocot tree but its
> branching rule is **not** the slope comparison for \(y/x\), and the \((a_3,b_3)\) along the
> path are not selected as semiconvergents of \(y/x\). Wherever this note calls the criterion
> "the continued fraction of \(y/x\)", read "a path test in the Stern–Brocot tree".

**Survival.** \(A\) and \(B\) are the two tangent intercepts, and

> **Proposition 2.1 (measured, exact).** \(A=\mathrm{isqrt}(4Dn_1)+\delta_F^A\) and
> \(B=\mathrm{isqrt}(4Dn_1)+\delta_F^B\) with \(\delta_F^A,\delta_F^B\in\{0,1\}\).

Over 19 122 / 65 696 / 223 206 / 730 765 node visits at \(N=10^{9},\dots,10^{12}\), both
differences lay in \(\{0,1\}\), and were identically \(0\) at \(10^{11}\). (This is the sharp
form of the bound \(\max(A,B)\le\mathrm{isqrt}(4Dn_1)+1\) proved in
[the spine-drift note](4-15_paired_rectangle_spine_drift.md) (2.3).)

So, writing \(T_F=\mathrm{isqrt}(4Dn_1)\):

> **Theorem 2.2 (characterisation).** Let \(xy=m\in(n_0,n_1]\) lie in the forest region. Then
> \((x,y)\) is a **cut** point iff, along the Stern–Brocot path of \(y/x\), every mediant
> \((a_3,b_3)\) with \(a_3b_3\le P\) satisfies
> \[
> a_3x+b_3y\ >\ T_F+\delta_F ,
> \]
> and the first mediant with \(a_3b_3>P\) identifies its cut cell. Otherwise the first mediant
> violating the inequality absorbs \((x,y)\) into that node's branch region.

Equivalently, using \((a_3x+b_3y)^2=4Dm+(a_3x-b_3y)^2\), survival at a mediant reads
\[
(a_3x-b_3y)^2\ >\ (T_F+\delta_F)^2-4Dm ,
\tag{2.3}
\]
a Diophantine-approximation condition on how well the semiconvergent \(a_3/b_3\) approximates
\(y/x\). Note the right side is **not** well approximated by \(4D(n_1-m)\): with \(D\le P\) and
\(n_1-m\le\Delta\), both \(4D(n_1-m)\) and the \(\mathrm{isqrt}\) truncation error are
\(O(N^{3/5})\), the same order. (2.3) is exact and \(O(1)\)-computable, but it is not a clean
inequality with a small error term, and should not be quoted as one.

### 2.2 Validation against the actual recursion

`gc2.c` enumerates **every** band point in the forest region by looping \(x\) over
\([\sqrt{n_1/(P+2)},\sqrt{n_1/2}]\) and \(y\) over the band, locates its root rectangle, then
classifies it twice: (i) by the exact recursion, traversing with `stepCore` and `poststrip` and
the strict/weak conventions of (2.1); (ii) by the closed-form descent using **only** (2.2) and
\(r>T_F+\delta\).

| \(N\) | \(P\) | forest band pts | branch-absorbed | cut-cell | retained leaf | stripped | \(\delta=0\) mismatches | fixed by \(\delta=1\) | \(\delta\equiv1\) mismatches |
|---|---|---|---|---|---|---|---|---|---|
| \(10^{9}\)  | 64  | 11 978  | 2 253  | 9 705   | **0** | 20 | 21 | 21 | 991 |
| \(10^{10}\) | 100 | 35 367  | 5 103  | 30 251  | **0** | 13 | 53 | 53 | 2 322 |
| \(10^{11}\) | 159 | 102 137 | 11 639 | 90 498  | **0** | 0  | **0** | — | 5 367 |
| \(10^{12}\) | 252 | 290 052 | 24 407 | 265 623 | **0** | 22 | 35 | 35 | 12 394 |

Three things to read off.

1. **The characterisation is exact.** With \(\delta=0\) the closed-form descent reproduces the
   recursion's verdict on 99.82 %, 99.85 %, 100 %, 99.988 % of points, and **every** exception
   is repaired by \(\delta_F=1\). \(\delta\equiv1\) is much worse, so \(\delta_F=0\) is the
   generic value and the ambiguity is a genuine \(O(1)\) boundary layer, not a fitted constant.
2. **The boundary-layer claim made here was false — WITHDRAWN.** An earlier version argued
   that at most one point per node per side can sit at \(r=T_F+1\), hence an
   \(O(P\log P)\) layer. Both halves are wrong. The line \(r=T_F+1\) carries
   \(\Theta(1+\sqrt{\Delta/D})\) band points, not \(O(1)\): at \(N=10^{6}\),
   \(F=((3,1),(2,1))\), the line \(5x+2y=6326\) carries **8**. Aggregated over the retained
   family the layer is \(N^{3/10+o(1)}\), which would exceed the \(N^{4/15}\) budget by
   \(N^{1/30}\). The premise is wrong too: there is **no ambiguity to resolve**, because
   \(\theta_F^L\) and \(\theta_F^R\) are exact integers computable in \(O(1)\) from the
   Farey pair and \(n_1\) (Prop. 1.1 of
   [the criterion note](4-15_cf_cut_criterion_and_global_evaluator.md)). The \(\delta_F\)
   formulation of this section is superseded by that note's Theorem 1.2, which has no
   \(\delta\) and no layer. The \(\{0,1\}\) range measured above came from recording at
   top-level roots whose own mediant product already exceeds \(P\); on the retained family the
   offset is identically \(0\).
3. **The partition is exact and the leaves are empty.** branch + cut + leaf + stripped equals
   the total at every scale (\(2253+9705+0+20=11978\), etc.), and retained leaves are **0**
   throughout, reconfirming the earlier zero terminal/fallback result on the \(D\)-frontier.

Also worth recording: the cut share of the forest region is **81 %, 86 %, 89 %, 92 %** and
rising. The branch-absorbed part — the only part the truncated recursion evaluates in closed
form — is a shrinking minority.

## 3. Global rearrangements, each with an exact identity first

### 3.A Divisor-sum rearrangement: the complement identity

For \(m\) in the band, the divisor pairs of \(m\) in the forest region partition into those
absorbed by a retained node's branch region, those landing in a cut cell, those in a retained
leaf (empty, measured), and those removed by `poststrip`. Hence, exactly,
\[
R(m)=d_{\rm forest}(m)-\sum_{F\ \rm retained}b_F(m)-\sigma(m),
\qquad b_F(m)=\#\{(x,y):xy=m,\ (x,y)\in\mathrm{branch}(F)\},
\]
with \(\sigma\) the strip count, and therefore
\[
\boxed{\;
S_{\rm cut}=\sum_{n_0<m\le n_1}c_{s,L}(m)\,d_{\rm forest}(m)
\;-\;\sum_{F\ \rm retained}\mathcal B_F
\;-\;\Sigma_{\rm strip},
\qquad \mathcal B_F=\sum_m c_{s,L}(m)\,b_F(m).\;}
\tag{3.1}
\]

\(\mathcal B_F\) is **exactly** the object `Paired/GeneralWeightPartition.lean`'s
`nodeWeightSum_branch` and the `Moment6` algebra evaluate in closed form, \(O(1)\) per node, so
the middle term costs \(O(P\log P)=N^{1/5+o(1)}\). \(\Sigma_{\rm strip}\) touches at most two
points per node, likewise \(O(P\log P)\).

> **Corollary 3.1.** \(S_{\rm cut}\) is computable in \(T\) time iff
> \(\sum_{n_0<m\le n_1}c_{s,L}(m)d_{\rm forest}(m)\) is, up to \(N^{1/5+o(1)}\).

This is the central finding of this note. The cut residual is not a leftover with its own
structure to exploit; it is the weighted short-interval divisor sum over the forest region minus
a term we can already compute. In particular **any \(\Delta^{2/3}=N^{4/15}\) evaluator for the
cut residual is a sub-\(N^{1/3}\) short-interval divisor-sum algorithm**, which is exactly the
barrier the architecture note pins at \(1/3\) (grid minimum \(0.33347\) in
[`3-10_conditional_case.md`](3-10_conditional_case.md) §6.1). Every reorganisation we have
tried — three-direction slicing, CRT aggregation, fixed-\(p\) batching, and the \(K\)-free scan
— was an attempt to compute that sum by rearranging its lattice points, and (3.1) says why none
of them could have worked: the rearrangement never touches the term that carries the cost.

Möbius/unitary-divisor inversion does not help the first term either: by Theorem 2.2 the
indicator is a condition on the *continued fraction* of \(y/x\), not a divisor-closed or
congruence condition on \(x\), so there is no convolution identity to invert. The corrected
\(M_p\) of §1 is multiplicative in \(p\) and does aggregate — but \(p\) indexes cells, not the
band, and summing \(M_p\) over \(p\) reproduces the cell-count statistic already recorded in
[the parent-vector note](4-15_parent_vector_scaled_geometry.md) §2.6, not the weighted sum.

### 3.B Continued-fraction batching across divisors of a fixed \(m\)

For fixed \(m\) the divisors \(x\) give slopes \(y/x=m/x^2\). Theorem 2.2 makes the question
precise: do the CF paths of \(m/x^2\), as \(x\) ranges over divisors of \(m\) in
\([\sqrt{m/P},\sqrt{m/2}]\), share Euclidean quotient data or a common Farey ancestor?

They do not, and the measurement kills the idea from the other side as well: **the band carries
1.07 points per \(x\) on average, with a maximum of 2 or 3** (table in §3.C). So "the divisors
of a fixed \(m\)" is not a batch of any size — the typical \(x\) in range contributes one point,
and grouping a single point with itself saves nothing. Batching would have to be *across*
\(m\), and consecutive \(m\) in the band have arithmetically unrelated divisor sets.

### 3.C Global hyperbola method: why quotient blocks are empty

The Dirichlet hyperbola method is fast because many \(y\) share a common quotient
\(\lfloor n/x\rfloor\), so the inner sum over \(y\) collapses to \(O(1)\) work per block. In a
**band**, that mechanism is absent:

| \(N\) | distinct \(x\) in forest range | band pts | pts per \(x\) | max pts for one \(x\) |
|---|---|---|---|---|
| \(10^{9}\)  | 11 037  | 11 978  | 1.085 | 3 |
| \(10^{10}\) | 32 724  | 35 367  | 1.081 | 2 |
| \(10^{11}\) | 94 991  | 102 137 | 1.075 | 2 |
| \(10^{12}\) | 270 569 | 290 052 | 1.072 | 2 |

> **Proposition 3.2.** For \(x\) in the forest range the band contains
> \(\Delta/x+O(1)=O(1)\) multiples of \(x\), since \(x\asymp\sqrt N\gg\Delta=N^{2/5}\). Hence
> every quotient block is a singleton and quotient-block reorganisation cannot reduce the
> \(\Theta(\Delta\log N)\) point count.

This is decisive and it is the honest reason the hyperbola method does not transfer: it needs
\(\Delta\gtrsim\sqrt n\), and we have \(\Delta=N^{2/5}\ll N^{1/2}\). The \(N^{1/3}\) Farey
recursion is the *correct* analogue of the hyperbola method for this regime, and it already
costs \(N^{1/3}\) — which is the number to beat, not \(\Delta\).

**Revised cost ledger.** Direct band enumeration of the cut points costs
\(\Theta(\Delta\log N)=N^{2/5+o(1)}\) (measured: 9 705 → 265 623). The *untruncated* recursion
computes the same object in \(N^{1/3+o(1)}\) and is the best known evaluator. The budget is
\(N^{4/15}\). So the live gap is
\[
N^{1/3}\ \longrightarrow\ N^{4/15},\qquad\text{a factor }N^{1/15},
\]
and the \(\Delta^{1/3}=N^{2/15}\) deficit recorded in
[the offset note](4-15_Dfront_offset_aggregation.md) was measured against band enumeration, not
against the best known method. Both numbers are correct; \(N^{1/15}\) is the one that matters.

### 3.D Weight separation and the kink

Reducing to finitely many moments \(\sum_m m^jR(m)\) requires \(c_{s,L}\) to be well
approximated by a polynomial of bounded degree on the band. It is not: \(c_{s,L}\) carries the
algebraic kink, whose exact Fourier decomposition is (8.9)–(8.14) of
[the polynomial-weight note](4-15_polynomial_weight_extension.md). A degree-\(J\) truncation
reproduces \(J+1\) moments and leaves a tail that is not negligible at the required precision;
and §§8.3–8.5 of that note already showed that substituting the root-half hyperbola trick to
absorb the tail **cancels both Riesz means**, returning the partial Riesz mean and closing the
loop. Nothing in Theorem 2.2 changes this: the characterisation is a statement about \(R(m)\),
and the kink lives in \(c_{s,L}\). Replacing the kink by a Gaussian is not available — it
changes the object.

So the weight does not separate, and this remains the reason the \(4/15\) reach target cannot
simply inherit the \(3/10\) machinery.

## 4. The cut-to-dual identity: still not derived

Asked whether summing over the entire cut family first yields a dual expression with a
manageable aggregate amplitude. **Not established, and this note does not claim it.** What
stands:

- The index sets agree under \((j,k)=(b_3,a_3)\), \(D=jk\), and the Farey node \(\leftrightarrow\)
  coprime mediant map is a bijection (28 512 nodes \(\to\) 28 512 distinct mediants at
  \(N=10^{14}\), 0 duplicates).
- The **cutoffs still differ, and by a lot**:
  [the correspondence note](4-15_cut_to_dual_index_correspondence.md) §3 measures the Farey
  frontier retaining about **23×** as many nodes as the dual cutoff, with **97 %** of retained
  nodes carrying a mediant beyond the dual cutoff at \(N=10^{14}\). Matching cardinalities is
  not a termwise identity, and no summand has been derived.
- Theorem 2.2 does not supply the missing transform. It expresses the indicator through the CF
  of \(y/x\), which is position-space data; converting it to a frequency-indexed sum is exactly
  the step the correspondence note cannot yet take.

A repair would need an explicit boundary layer accounting for the 97 % mismatch, and the
circularity check of §1 of that note (the hyperbola trick at the root-half cutoff reproducing
`R(x̄) = S_smooth + 𝒞`) applies to any such attempt: if the dual expression reproduces the
partial Riesz mean, it is circular. I did not derive a summand, so I make no claim.

## 5. Verdict

**No-go**, with the reason being a reduction rather than an obstruction.

"Evaluate the cut residual globally without enumerating cut cells" is not a strategy distinct
from the one we have: by (3.1) it is the weighted short-interval divisor sum over the forest
region, minus a closed form we can already compute in \(N^{1/5+o(1)}\). The three global routes
fail for exact and different reasons — no convolution structure to invert (3.A), no batch to
form (3.B), singleton quotient blocks (3.C) — and the weight does not separate (3.D).

What has genuinely changed is the quality of the question. We now have an exact,
traversal-free, \(O(\log)\)-per-point arithmetic characterisation of the cut set (Theorem 2.2),
validated against the recursion on every band point at four scales. That is the first
description of the cut set that is not a restatement of its lattice geometry, and it is the
right object to hand to a frequency-side method.

**Honest ledger, unchanged where it was already honest:**

- the \(N^{4/15+o(1)}\) low-side traversal remains **conditional**;
- the initial strip (\(x\le\sqrt{n/P}\asymp N^{2/5}\)) remains **unresolved**: the B-process
  mode count of [that note](4-15_initial_strip_reciprocal_weyl.md) §3 is explicitly *not* a
  total-cost bound;
- the complete high-side evaluation remains **unresolved**;
- the full \(N^{4/15}\) algorithm is **not established**;
- the \(3/10\) result stands on \(\mathrm{Corr}=S-R_Y\) and is unaffected by anything here.

## 6. The lemma that would unlock \(N^{4/15}\)

> **Target Lemma.** Let \(\Delta=N^{2/5}\), \(n_0=N-H\), \(n_1=N+H+1\) with \(H=\lfloor
> N^{2/5}\rfloor\), and let \(c_{s,L}\) be the compact smoothing correction weight with its
> algebraic kink intact. Evaluate
> \[
> \sum_{n_0<m\le n_1}c_{s,L}(m)\,d_{\rm forest}(m)
> \]
> to the precision the correction requires, in \(O(\Delta^{2/3+o(1)})=O(N^{4/15+o(1)})\)
> arithmetic operations.

By Corollary 3.1 this is equivalent to a budget-conforming cut-residual evaluator, and by §3.C
it requires beating \(N^{1/3}\) by \(N^{1/15}\) on a short-interval divisor sum. Theorem 2.2
says what the summand's indicator really is, which is the one new piece of leverage: the
condition is "the rational \(y/x\) has no good semiconvergent of height \(\le P\)". The natural
next move is therefore **not** another position-space rearrangement but a frequency-side
treatment of that Diophantine condition — which is the direction §4 shows is still open, and
where the kink of §3.D must survive the transform rather than be smoothed away.

## 7. Status of claims

- **Proved:** Prop. 1.1 (support and multiplicity); (2.1) and (2.2); the exact complement
  identity (3.1) and Corollary 3.1; Prop. 3.2.
- **Measured exactly, zero violations:** the corrected support condition against brute-force
  root existence (0 disagreements over 6.3M / 19.7M / 62M scans); the four-way partition of the
  forest band points at four scales; retained leaves \(=0\) at four scales.
- **Measured, exact at the scales run but not proved:** Prop. 2.1 (\(\delta_F\in\{0,1\}\), over
  \(1.04\times10^{6}\) node visits) and hence Theorem 2.2's \(\delta\)-form; the 1.07 points
  per \(x\).
- **Empirical scaling, not proved:** the cut share rising 81 %→92 %; the \(N^{2/5+o(1)}\) growth
  of the band point count.
- **Not claimed:** any dual identity (§4); any lower bound against all algorithms; the
  reverse direction of Corollary 3.1 past the forest restriction, since the initial strip is a
  separate unresolved piece.
- **Withdrawn and kept withdrawn:** the positivity/no-cancellation argument of
  [`4-15_Dfront_offset_aggregation.md`](4-15_Dfront_offset_aggregation.md) §5.1; and now the
  \(4p\mid t^2-z^2\) sufficiency claim of
  [`4-15_fixed_p_root_batch_geometry.md`](4-15_fixed_p_root_batch_geometry.md) §3.3.
