# `hMid`: what exactly has to be proved about the lens (statement note)

**Status: updated with an exact counterexample, 2026-12-09.** The first test (§4) disproved the naive pruned-forest reading (R1). Later finite tests suggested R1′ (all cut nodes are leaves), but §8 gives an exact integer counterexample to R1′ at N = 10^30. The note records the remaining correctness/cost distinction and the revised open cost problem.

## 1. The objects

Exact decomposition (`Hyperbola.lean`, `R_exact_decomp`, proved):

  `R(N) = 2(S − Corr) − Box + Mid`,  `Mid = midTerm N Y = rect N Y ⌊N⌋ Y ⌊N⌋`,

i.e. `Mid = Σ_{a, b > Y, ab ≤ N} (N − ab)` (first-Riesz weight).  The pairs lie in the **lens**
`Λ = {(a, b) : Y < a, Y < b, ab ≤ N}`, whose upper boundary is the hyperbola arc from
`(Y, N/Y)` to `(N/Y, Y)`, slopes `|db/da| = N/a²` running from `Q = N/Y² = N^{4/15}` down to
`1/Q`.

Ledger field (`Ledger.lean`):

  `hMid : |cMid n − midTerm (n+1) (Y n)| ≤ eMid n`,   `eMid ≤ 1/N`.

Cost field (`Conditional.lean`): `hlow : lowCost N ≤ Pf N · 4 N^{3/10}(1 + log N / 2)` — the
**pruned** forest (smaller products `m ≤ P = N^{4/15}`), from `lowSide_charge_at_balance`.

## 2. The ambiguity

The weighted Sladkey recursion (`cuberoot/weighted_sladkey.py`, Lean in `Sladkey/`) computes
lattice sums under the hyperbola by a Farey/convex-hull tree.  `transfer_check.py` shows, on the
**full** `A_n` recursion, that cutting at `m > P` gives an exact partition
`low total + cut total = full total`, where the cut nodes are evaluated **by the uncut
recursion** (cost not counted in the `N^{3/10}` budget).

So there are two readings of "the low forest computes `Mid`":

**(R1) The lens is computed entirely by the pruned forest.**  Then one needs a lemma: *the
Sladkey recursion restricted to `Λ`, pruned at `m ≤ P`, has no cut nodes* (every node of the
lens tree has smaller product `≤ P`), so `cMid = Mid` exactly with `eMid = 0` and cost within
`hlow`.  Heuristic check: a Farey node with slope `k/n` (denominators of the convex-hull
edge) touches the hyperbola where `N/a² ≈ k/n`; its product `m ≈ nk`-type quantity grows as the
slope's denominators grow.  Whether *all* lens nodes satisfy `m ≤ N^{4/15}` is a concrete
claim about the slope range `[1/Q, Q]` — it is **not** obviously true (large-denominator slopes
inside `[1/Q, Q]` exist), so (R1) needs either a proof or a counterexample.

**(R2) The lens's cut nodes are accounted for by the dual sum.**  This is the reading of
`3-10_conditional_case.md` §5 ("every high child cut at `m > P` is represented exactly once in
(3.7)").  But in the exact decomposition, the dual sum (3.7) arises from the B-process on `S`
(columns `a ≤ Y`), which is a *different* region from `Λ`.  For (R2) to be consistent with
`R = 2(S − Corr) − Box + Mid`, one needs an identity of the shape

  `Σ_{cut nodes of the lens tree} (node value) = (some explicit part of the B-process dual sum)
   + (terms already in the ledger)`,

and then the ledger must be restructured: `hS` and `hMid` would share that part (it cannot be
counted in both).  Under (R2) the current field `hMid`, with `cMid` the pruned-forest output
alone, is **false as stated** unless the cut part is added to `cMid` from the dual side.

## 3. Why this matters for the exponent

* Under (R1) the decomposition is already right: `S` (B-process, cubic blocks on the cone
  `k ≥ Qn`) and `Mid` (pruned forest) are disjoint and both `N^{3/10+o(1)}`.
* Under (R2) the cubic-block dual must be extended to cover the lens's high nodes, or the
  lens's high part must be shown to vanish / be small.  The cost accounting of `hhigh` would
  then include it.

The slope ranges suggest (R1) is at least plausible: the dual cone `k ≥ Qn` corresponds to
hyperbola slopes `≥ Q`, i.e. to the columns `a ≤ Y` that `S` already covers, while the lens has
slopes in `[1/Q, Q]`.  The Farey nodes whose *smaller product* exceeds `P` are those whose
edge vectors `(a₁, b₁), (a₂, b₂)` both have `a_i b_i > P`; the question is whether such edges
occur on the lens boundary.

## 4. The decisive numerical test (cheap)

Run the weighted Sladkey recursion on the lens only (top regions with slopes in `[1/Q, Q]`,
i.e. restrict the top-level loop of `weighted_half_region` to `x` with `Y < x` and the
symmetric half) with the `m > P` cutoff of `transfer_check.py`, `P = ⌊N^{4/15}⌋`,
`Y = ⌊N^{11/30}⌋`, and record:

1. `cut_nodes` and `cut_total` restricted to the lens;
2. `low_total` vs the exact `Mid` (brute force for small `N`, or `hoying`-based identities).

Outcomes:
* `cut_nodes = 0` for all tested `N` (10⁹ … 10¹⁴): evidence for (R1); then state and prove the
  lemma "lens nodes have `m ≤ P`" in the Sladkey files' language.
* `cut_nodes > 0` with `cut_total ≠ 0`: (R1) is false; the ledger needs the (R2)
  restructuring, and the identity in §2 must be found and tested numerically before Lean.

## 5. Lean statement to aim for under (R1)

In the `Sladkey/` vocabulary (to be matched to the actual definitions there):

  `lens_nodes_small : ∀ node ∈ lensTree N Y, min (a₁ b₁) (a₂ b₂) ≤ P`,
  `lens_forest_exact : lensForest N Y P = midTerm N Y`,

with `lensForest` the pruned evaluator and `P = ⌊N^{4/15}⌋`, `Y = ⌊N^{11/30}⌋`.  Then
`hMid` holds with `cMid := lensForest`, `eMid := 0`, and `hlow` is the existing spine charge.

## 6. Test result (run 2026-12-09): the lens tree has cut nodes

Script: `notes/old_notes/q1_q2_scripts/lens_cut_test.py` (drives the real recursion via
`transfer_check.cutoff_region`; top regions with `x₄ > Y` are the lens half `x ∈ (Y, √N]`,
i.e. integer slope steps `a₁ ≲ Q`).  `P = round(N^{4/15})`, `Y = round(N^{11/30})`:

| `N` | `P` | `Y` | lens regions | lens cut nodes | lens cut total | non-lens regions | non-lens cut nodes |
|---|---|---|---|---|---|---|---|
| 1e9  | 251  | 1995  | 250  | 13  | 441       | 377  | 376  |
| 1e10 | 464  | 4641  | 462  | 62  | 6003      | 892  | 890  |
| 1e11 | 858  | 10799 | 856  | 251 | 153736    | 2065 | 2063 |
| 1e12 | 1585 | 25119 | 1583 | 940 | 2059688   | 4713 | 4711 |

* Non-lens regions (slopes `≥ Q`, the part `S` covers) are cut at the root, as expected — the
  whole non-lens part is the B-process side.
* **Lens regions do contain cut nodes (`m > P`) with nonzero total**, and their number grows
  (×4.8, ×4.0, ×3.7 per decade).  So "the pruned forest computes `Mid` exactly" (R1) is false
  with this cutoff, and `hMid` with `cMid :=` pruned forest, `eMid = 0` cannot hold.

Consequences / next questions:
1. The lens cut nodes are deep Farey nodes (large-denominator slopes inside `[1, Q]`).  Their
   total must come from somewhere: either the cubic-block dual (R2 — then the dual cone must be
   enlarged beyond `k ≥ Qn`, and `hS`/`hhigh` restructured), or a cheaper direct evaluation.
2. Measure the cost of evaluating the lens cut nodes by the uncut recursion (count of nodes in
   their subtrees) to see whether it already fits `N^{3/10+o(1)}`; if yes, (R1′): "pruned
   forest + uncut evaluation of lens cut nodes" with a separate cost bound — then `hMid` holds
   exactly and only the cost model changes.
3. Check whether a different lens cutoff (e.g. `P_lens` depending on the slope, or the
   survival-certificate pruning of `4-15_spine_length_charge.md`) removes the cut nodes.

## 7. Follow-up (same day): finite tests found only leaf cut nodes

Scripts: `lens_cut_cost.py` (subtree size of each lens cut node under the uncut recursion),
`lens_work.py` (stats of the full, uncut lens recursion).

| `N` | `N^{0.3}` | lens low nodes | lens cut nodes | nodes in cut subtrees | full lens nodes |
|---|---|---|---|---|---|
| 1e9  | 501  | 951   | 13  | 13  | 964   |
| 1e10 | 1000 | 2262  | 62  | 62  | 2324  |
| 1e11 | 1995 | 5307  | 251 | 251 | 5558  |
| 1e12 | 3981 | 12193 | 940 | 940 | 13133 |

**In the tested range only, every lens cut node was a leaf** (its uncut subtree had exactly one node).  This was evidence for, not a proof of, the global statement that every branching node has `m ≤ P`.  A counterexample at N=10^30 is given in §8.  Full (uncut) lens recursion work:

| `N` | sr nodes | fallbacks | fallback axis work | max fallback axis | terminals (≤ C₂ = 10 each) |
|---|---|---|---|---|---|
| 1e9  | 964   | 9   | 122  | 20  | 604   |
| 1e10 | 2324  | 20  | 339  | 38  | 1388  |
| 1e11 | 5558  | 62  | 1086 | 62  | 3188  |
| 1e12 | 13133 | 171 | 2982 | 83  | 7319  |
| 1e13 | 31119 | 417 | 7479 | 113 | 16922 |

Growth ×2.37–2.41 per decade (pure-power exponent ≈ 0.38, the same polylog-inflated
`N^{3/10}` pattern as `3-10_low_forest_real_recursion.md` §3, where the two-parameter fit gives
`α ≈ 0.295`, `β ≈ 2.6`).

**Historical interpretation (withdrawn).** At the tested values, the uncut lens recursion equalled the pruned low forest plus cut leaves, and the cut leaves did not add recursive work. This suggested R1′, but §8 gives a branching cut node at \(N=10^{30}\). The leaf-count identity still holds abstractly for a finite binary forest, but it cannot be applied with the claim that all nodes above \(P\) are leaves. The full lens recursion may still have the desired cost; that now requires a separate global work bound.


## 8. Exact counterexample: `lens_branch_small` fails at N = 10^30

The proposed universal lemma is false for the current cutoff \(P=\lfloor N^{4/15}\rfloor\) and terminal parameter \(C_2=10\). The first counterexample found by exact integer simulation is:

\[
N=10^{30},\qquad Y=10^{11},\qquad P=10^8.
\]
Choose the top-level lens root
\[
a_1=\left\lfloor\frac{N}{(Y+1)^2}\right\rfloor=99\,999\,999,
\qquad a_2=a_1-1=99\,999\,998.
\]
Then
\[
x_4=\left\lfloor\sqrt{N/a_1}\right\rfloor=100\,000\,000\,500>Y,
\]
and \(x_{\min}=\lceil(2N)^{1/3}\rceil=12\,599\,210\,498<x_4<\lfloor\sqrt N\rfloor\), so this root really is one of the top regions included in `lens_cut_test.py`.

The initial node (fields ordered as \(w,h,a_1,b_1,c_1,a_2,b_2,c_2\)) is
\[
\begin{aligned}
(&249,250,\ 99\,999\,999,1,\ 19\,999\,999\,899\,999\,999\,750,\\
 &99\,999\,998,1,\ 19\,999\,999\,799\,999\,998\,999).
\end{aligned}
\]
Its first row strip fires, giving \(h=249\) and \(c_2=19\,999\,999\,799\,999\,999\,000\); its column strip does not. The split is
\[
u_4=62,\quad v_4=63,\quad v_5=62,\quad
u_7=125,\quad v_6=125,
\]
so it branches. Follow its right child. That node has dimensions \(124\times62\), Farey pair \((199\,999\,997,2),(99\,999\,998,1)\), and no strips fire. It also branches, with
\[
u_4=13,\quad v_4=28,\quad v_5=27,\quad
u_7=41,\quad v_6=41.
\]
Now follow the left child of that branch. The resulting lens node is
\[
\begin{aligned}
(&13,21,\ 199\,999\,997,2,\ 39\,999\,999\,699\,999\,998\,875,\\
 &299\,999\,995,3,\ 59\,999\,999\,499\,999\,997\,916).
\end{aligned}
\]
Its smaller Farey product is
\[
m=\min(199\,999\,997\cdot2,\ 299\,999\,995\cdot3)
 =399\,999\,994>P=100\,000\,000.
\]
Neither strip fires at this node. Also \(w=13>C_2\) and \(h=21>C_2\). Its exact local split is
\[
u_4=4,\quad v_4=5,\quad v_5=3,\quad
u_7=8,\quad v_6=9.
\]
All branch conditions hold:
\[
0<u_4<w,\quad 0<v_4,\quad0<v_5,\quad
u_7<w,\quad v_6<h.
\]
Thus this node with \(m>P\) is itself a branching node. In particular, its uncut subtree has more than one node, contradicting the “all cut nodes are leaves” claim.

This is an exact integer counterexample to `lens_branch_small`, not a numerical floating-point failure. It explains why the tests up to \(10^{13}\) did not expose the issue: the relevant descendant first grows past the fixed terminal threshold at a much larger scale. The R1′ leaf-count argument cannot be used to justify `hMid` or the current `hlow`.

**Revised next target.** Do not formalize `lens_branch_small`. Instead, either (i) prove a direct cost bound for the *full* lens recursion, including branching nodes with \(m>P\), or (ii) find a larger/sloped cutoff \(P_{\rm lens}\) and prove a branch theorem for that cutoff together with a separate bound for all cut subtrees. The present `lowSide_charge_at_balance` only charges the \(m\le P\) forest and does not discharge either alternative.

## 9. Claude's follow-up to §8: counterexample confirmed; the lens is asymptotically a high-`m` object

**§8 reproduced independently** (`lens_counterexample_check.py`, using `_sr_local` directly):
at `N = 10³⁰`, `Y = 10¹¹`, `P = 10⁸`, root `a₁ = ⌊N/(Y+1)²⌋` gives root `249×250`
(`m = 99 999 998`, branches) → right child `124×62` (branches) → its left child `13×21`,
products `399 999 994, 899 999 985`, `m > P`, **branches**.  So `lens_branch_small` is false and
§7's reading (R1′) is withdrawn.  The §7 tables were an artifact of `N ≤ 10¹³`.

**Why it fails, and the asymptotic picture** (`lens_mmax.py`, `lens_dist.py`):

| `N` | `P = N^{4/15}` | max `m` over lens *branching* nodes | ratio to `P` | lens nodes | nodes/`N^{1/3}` |
|---|---|---|---|---|---|
| 1e9  | 251   | 78    | 0.31 | 964    | 0.96 |
| 1e11 | 858   | 369   | 0.43 | 5570   | 1.20 |
| 1e13 | 2929  | 1721  | 0.59 | 31087  | 1.44 |
| 1e14 | 5412  | 3712  | 0.69 | 72772  | 1.57 |
| 1e15 | 10000 | 8004  | 0.80 | 170174 | 1.70 |
| 1e16 | 18478 | 17269 | 0.93 | 394931 | 1.83 |

* `max m(branch) ≈ 0.08 N^{1/3}` (×2.16 per decade, exponent 0.334).  Since `P = N^{4/15}`,
  the ratio grows like `N^{1/15}`, crosses 1 near `N ≈ 10¹⁶·⁵`, and is ≈ 4 at `10³⁰` — exactly
  §8's counterexample.
* The high-`m` branching nodes are **deep nodes near the diagonal** (root slope `a₁ ≪ Q`:
  at `N = 10¹⁴`, 28 659 of 33 681 branching nodes have `a₁ < Q/8`), i.e. Farey fractions
  `a/b ≈ 1` with large denominators, product `≈ b²` up to `N^{1/3}`.  Not the `a ≈ Y` end.
* This matches the convex-hull heuristic: on a dyadic slope band `s ∈ [S, 2S] ⊂ [1, Q]`, the arc
  has length `ℓ ≍ √(NS)` and curvature radius `R ≍ √N S^{3/2}`, so the lattice hull has
  `≍ ℓ R^{-1/3} = N^{1/3}` vertices **per band** (Balog–Bárány scaling), independent of `S`.
  The lens is a Sladkey-type region whose natural complexity is `N^{1/3}`, not `N^{3/10}`.
* Node counts alone cannot separate `N^{1/3}(log N)^{1.1}` from `N^{3/10}(log N)^{2.0}` on
  `10⁹ … 10¹⁶` (both fit).  The `m`-distribution can: the peak of the branching-node
  distribution moves up relative to `P` with `N`, so asymptotically most lens branching nodes
  have `m > P`, and no `m ≤ P` charge can bound them.

**Consequence for the 3/10 design (research-level, not a Lean issue).**  The exact
decomposition `R = 2(S − Corr) − Box + Mid` splits the *columns* at `a = Y`, but the
complexity split the cost model needs is by *smaller product* `m ≤ P`.  These do not align:
the lens contains high-`m` structure (slopes in `[1, Q]`, `m ∈ (P, N^{1/3}]`).  In dual terms
these are frequency pairs `(n, k)` with `1 ≤ k/n ≤ Q` and `nk > P` — **outside** the cone
`k ≥ Qn` that the B-process of `S` produces.  So either

* **(R2, required):** the lens's high part must also be sent to the dual side — the dual region
  becomes `{(n,k) : nk ∈ (P, M], k/n ∈ [1/Q, ∞)}` (with symmetry), and the cubic-block cost of
  this larger region must be re-derived; this is the "dual identification" item of
  `3-10_low_forest_real_recursion.md` §5, now shown to be essential, not optional; or
* the lens is computed by the uncut recursion and the algorithm's exponent is `1/3`, not `3/10`.

Until (R2)'s cost is settled, `hMid`/`hlow` are not just unformalized — the 3/10 claim for the
lens is unproven at the mathematical level.  `hS` work (the `S`-side B-process) is unaffected.


## 10. Conditional block-cost audit for the widened dual region (2026-12-09)

This section prices the *hypothesized* R2 dual region. It does **not** prove the exact
cut-node-to-frequency identity. Interpret the additional lens contribution, after sorting
the factors, as the balanced sector
\[
P<nk\le M,\qquad 1\le a/b\le Q
\]
with \(a=\min(n,k)\), \(b=\max(n,k)\), up to the harmless orientation/symmetry factor.
The old B-process already handles the complementary unbalanced sector \(b\ge Qa\).
The new sector contains \(a\asymp b\asymp\sqrt X\) on every product shell
\(X\le ab<2X\); that is the worst curvature range.

Write a contiguous block as \(b=B+j\), \(0\le j<K\), and use normalized
\(t=j/K\). On a balanced block, \(B\gg\sqrt X\), \(aB\asymp X\), and the phase
\[
\phi(t)=2\sqrt{Na(B+Kt)}
\]
has Taylor coefficients satisfying
\[
A_\nu(X,K)\ll \sqrt{NX}\left(\frac K{\sqrt X}\right)^\nu
=\sqrt N\,X^{(1-\nu)/2}K^\nu.
\]
The number of blocks on one product shell is \(\widetilde O(X/K)\); the
polylogarithm includes the dyadic slope bands and block-edge work.

### 10.1 The old cubic table does not survive the wider sector

For a cubic phase table the key count is
\[
\widetilde O\bigl(K^3(1+A_3)\bigr),\qquad
A_3\ll\sqrt N\,K^3/X.
\]
But the omitted quartic coefficient is
\[
A_4\ll\sqrt N\,K^4/X^{3/2}.
\]
At the old choice \(K=X^{1/4}\), this is \(\sqrt{N/X}\), which is large
throughout the relevant range. Enforcing \(A_4\ll1\) gives
\[
K\ll N^{-1/8}X^{3/8}.
\]
At the old top shell \(M=N^{2/5+o(1)}\), this permits only
\(K=N^{1/40+o(1)}\), so the block count is
\[
\widetilde O(X/K)=N^{3/8+o(1)}.
\]
The cubic table itself is only \(N^{1/4+o(1)}\) there. Thus the old
\(N^{3/10}\) estimate in §4 cannot simply be reused after widening the cone.

### 10.2 A quartic phase table gives a conditional \(39/110\) cost at the old cutoff

Retain the phase through degree four. The four-coordinate Li table has size
\[
\widetilde O\bigl(K^6(1+A_4)\bigr),\qquad
A_4\ll\sqrt N\,K^4X^{-3/2},
\]
because the first three phase coordinates have at most \(K,K^2,K^3\)
choices, respectively, and the integer part of the quartic coefficient has
\(O(1+A_4)\) choices. The fifth-order residual is
\[
A_5\ll\sqrt N\,K^5X^{-2}.
\]
Choose
\[
K\asymp N^{-1/22}X^{5/22}.
\]
Then
\[
X/K\asymp K^6A_4
\asymp N^{1/22}X^{17/22},
\qquad
A_5\ll N^{3/11}X^{-19/22}.
\]
The residual is bounded once \(X\ge N^{6/19}\). The lower shells
\(P<X<N^{6/19}\) can be enumerated directly at
\(N^{6/19+o(1)}\) cost. Since \(P=N^{4/15}\) lies below this threshold,
this does not affect the top-shell exponent.

At the original smoothing cutoff \(M=N^{2/5+o(1)}\), the balanced-sector
cost is therefore
\[
\widetilde O\left(N^{1/22}M^{17/22}\right)
=N^{39/110+o(1)}.
\]
This is a cost for the stated Li-style table construction, not a lower bound
against other algorithms. It is larger than \(3/10\), but smaller than \(1/3\).

### 10.3 Rebalancing the full-\(M\) construction gives \(9/28\)

If the widened dual really must run to the full smoothing cutoff, set
\[
L=N^{9/28},\qquad M=N/L^2=N^{5/14+o(1)}.
\]
Keep \(P=Q=N^{4/15}\) and \(Y=N^{11/30}\). The quartic-table top-shell cost is
\[
N^{1/22}M^{17/22}
=N^{1/22+85/308+o(1)}
=N^{9/28+o(1)}.
\]
The low-forest charge remains \(N^{3/10+o(1)}\). The old unbalanced
B-process cone has cost bounded by the two terms
\[
M^{3/4}=N^{15/56+o(1)},\qquad
N^{1/2}Q^{-3/2}M^{1/2}=N^{39/140+o(1)},
\]
both below \(N^{9/28}\). The correction costs \(L N^{o(1)}=N^{9/28+o(1)}\).
Thus, **conditional on the exact R2 identity and on the existing \(hS\)
endpoint/remainder estimates surviving this parameter change**, the full-\(M\)
architecture closes at \(N^{9/28+o(1)}\), not \(N^{3/10+o(1)}\).

### 10.4 A possible improvement depends on a genuine lens product cap

The observed branching-node maximum suggests that the *lens-only* high part may
stop at \(M_{\rm lens}=N^{1/3+o(1)}\), even though the S-side smoothed dual
continues to \(M=N^{2/5+o(1)}\). This is only a numerical/geometric heuristic
at present: the maximum over sampled branching nodes is not a proof that every
high cut contribution, including terminal cut nodes and all descendants, is
represented below this product.

If a theorem establishes that cap, the balanced contribution up to
\(N^{1/3+o(1)}\) can be priced at \(N^{10/33+o(1)}\). One way to cover the
whole interval \(P\le X\le N^{1/3}\) is:
- degree-five tables for \(P\le X\le N^{6/19}\), with
  \(K=N^{-1/32}X^{3/16}\), table
  \(K^{10}(1+A_5)\), \(A_5\ll\sqrt N K^5X^{-2}\), and residual
  \(A_6\ll\sqrt N K^6X^{-5/2}\);
- degree-four tables for \(N^{6/19}\le X\le N^{1/3}\), as in §10.2.

For the degree-five range, \(A_6\le1\) follows from \(X\ge N^{5/22}\),
and \(P=N^{4/15}>N^{5/22}\). Its worst table/block exponent at
\(X=N^{6/19}\) is \(175/608<10/33\). The degree-four range increases
to \(N^{10/33+o(1)}\) at \(X=N^{1/3}\). With \(L=N^{3/10}\) and
\(P=Q=N^{4/15}\), the correction, S-side B-process, and low forest are
all at most \(N^{3/10+o(1)}\); the lens table would then dominate at
\[
N^{10/33+o(1)},\qquad 10/33-3/10=1/330.
\]
This is tantalizingly close to \(3/10\), but it is still a fixed exponent
loss, not an \(o(1)\) loss.

**Status.** The widened-sector *cost* now has conditional Li-table estimates:
\(N^{39/110+o(1)}\) at the original full cutoff, or \(N^{9/28+o(1)}\)
after rebalancing; \(N^{10/33+o(1)}\) is available only if a separate
lens-only \(N^{1/3+o(1)}\) product cap is proved. None of these estimates
supplies the missing exact identity from the lens cut residual to the dual
frequency sum. That identity remains the first theorem to attack. No Lean
formalization should start until it is established.


### 10.5 Arithmetic correction to §10.4

The degree-five table from the first bullet of §10.4 remains valid on the **entire**
range \(P\le X\le N^{1/3}\), not merely up to \(N^{6/19}\). Indeed its sixth-order
residual is
\[
A_6\ll \sqrt N K^6X^{-5/2}
=N^{5/16}X^{-11/8},
\]
which is at most 1 as soon as \(X\ge N^{5/22}\), and
\(P=N^{4/15}>N^{5/22}\). Its shell cost is
\[
N^{1/32}X^{13/16},
\]
so at \(X=N^{1/3}\) the exponent is
\[
\frac1{32}+\frac{13}{48}=\frac{29}{96}
=\frac3{10}+\frac1{480}.
\]
Thus the degree-four/degree-five split in §10.4 is unnecessary, and the best
stated Li-table cap estimate there is \(N^{29/96+o(1)}\), not \(N^{10/33+o(1)}\).
It is still a fixed loss over \(3/10\), conditional on a genuine lens product cap
\(M_{\rm lens}\le N^{1/3+o(1)}\). The bespoke rank-one/Farey route is recorded
separately in notes/old_notes/3-10_lens_bespoke_phase.md.
