# Pairing the lens high-side terms with dual terms: what exists, what cancels, what it costs

**Status: analysis + experiments (Claude), 2026-12-09.**  Prompted by the question: is there a
pairing (and cancellation) between the lens's high-side terms (Farey nodes with smaller
product `m > P`) and terms of the dual sum?

## 1. The pairing that exists: Farey node ↔ primitive dual frequency

A Sladkey/Farey node is bounded by two lattice directions `(a₁,b₁)`, `(a₂,b₂)`; it resolves the
hyperbola near the point where its slope is `≈ b/a`.  In Voronoï/B-process language, the dual
frequency `(n, k)` is attached to the supporting line of slope `k/n` touching `xy = N` at
`a* = √(Nn/k)`, with phase `2√(Nnk)`.  So a node with direction `(a, b)` corresponds to the
**primitive** frequency `(n, k) = (a, b)`, product `nk = ab = m`; the non-primitive multiples
`(gn, gk)` (product `g²m`) belong to the same tangent direction and are resolved inside the
*same* node's local count (their sum over `g` is the node's sawtooth/Bernoulli remainder).

Consequences:
* High nodes (`m > P`) ↔ **primitive** balanced frequencies with `nk ∈ (P, ~N^{1/3}]`,
  `k/n ∈ [1, Q]` (near the diagonal, where they were observed).  Dual frequencies with
  `nk > P` that are `g`-multiples of a *low* direction are already inside low nodes.  So
  "node product `m`" is **not** the dual length: the dual of the lens still runs to the
  smoothing cutoff `M = N/H²`.  (This withdraws lead 1 of `3-10_lens_literature.md`.)
* This is an **identification, not a cancellation**: the mirror pair `(n,k) ↔ (k,n)` gives
  equal terms (they add), and the only other oscillatory pieces in
  `R = 2(S − Corr) − Box + Mid` — the `S`-side cone `k ≥ Qn` and the `a = Y` Fresnel
  endpoint — live at slopes `≥ Q`, away from the diagonal where the high nodes sit.  There is
  no partner in the decomposition for them to cancel against.
* Internal cancellation among high-node remainders can reduce their *size* (random phases), but
  the ledger needs the value to `1/N`, so only an exact identity helps, not cancellation in size.

## 2. What the high part actually costs (experiments with a lowered cutoff)

True `P = N^{4/15}` gives no high branching nodes below `N ≈ 10^{16.5}`, so emulate the
asymptotic regime by lowering `P` and measuring, over the lens, the low-forest branch count and
the total size of the subtrees hanging below cut nodes (`lens_cutcost.py`,
`lens_cutscale.py`).  The relevant variable is `g = log₁₀(N^{1/3}/P)` (for the true `P`,
`g = (log₁₀ N)/15`):

| `N` | `g` | low branch | cut nodes | nodes in cut subtrees | max subtree | (low + high)/low |
|---|---|---|---|---|---|---|
| 1e13 | 0.95 | 14080 | 4925  | 4925   | 1  | 1.35 |
| 1e13 | 1.47 | 11905 | 11363 | 15713  | 3  | 2.32 |
| 1e13 | 1.99 | 7095  | 9131  | 23101  | 19 | 4.26 |
| 1e15 | 1.10 | 80075 | 40563 | 40589  | 3  | 1.51 |
| 1e15 | 1.70 | 57029 | 56236 | 102354 | 7  | 2.79 |
| 1e15 | 2.30 | 28222 | 35931 | 139663 | 41 | 5.95 |

* The multiplier `(low + high)/low` is essentially a function of `g` alone (compare `g ≈ 2.0`:
  4.26 vs 3.96; `g ≈ 1.7`: 3.09 vs 2.79).  Locally the excess grows roughly linearly in
  `N^{1/3}/P`.
* Cut subtrees are small (max 41 nodes), and `#cut ≤ 2·#low branch + #roots` (each cut node
  is a child of a low branching node).  So the high part is cheap *per node*; the question is
  purely the growth of the average subtree with `N^{1/3}/P = N^{1/15}`.
* Upper bound for free: the whole lens tree is a Sladkey tree, so total cost `≤ N^{1/3+o(1)}`.
  The high part therefore costs somewhere in `[N^{3/10}, N^{1/3}]`; the data cannot pin it
  (the local linear fit would overshoot `N^{1/3}` and is not trustworthy for extrapolation).

## 3. Assessment and a sharper question

There is no cancellation to exploit between high lens terms and the existing dual terms.
What *could* rescue `3/10` is a **cheap exact evaluator for a high node's whole subtree**: each
high node is a thin region near a rational tangent direction `(a,b)` with `ab = m ∈ (P,
N^{1/3}]`.  In local coordinates the hyperbola is a parabola plus a small cubic; the weighted
lattice count under a parabola is a quadratic (theta-type) exponential sum, computable in
polylog time by Hiary's algorithm (Ann. Math. 2011).  If the cubic term over a high node's region
is below lattice resolution, the subtree can be replaced by one polylog theta evaluation, and
the high part costs `#cut × polylog ≤ N^{3/10+o(1)}`.

**Precise question to settle (math first):** for a lens node with directions `(a₁,b₁),(a₂,b₂)`,
`m = min(a_ib_i) > P`, bound the cubic Taylor term of the hyperbola across the node's region
(in the node's `(u,v)` coordinates of `weighted_sladkey.py`) and decide whether it is `< 1`
uniformly.  The observed max subtree sizes (≤ 41) suggest the regions are small; the needed
inequality is a curvature × size³ estimate, checkable numerically on the recursion before any
theory (record `w, h, a_i, b_i` of every cut node and evaluate the cubic coefficient).

## 4. Test of the theta-evaluator idea: negative

`lens_cut_cubic.py` computes, for every cut node (lowered `P`), the cubic Taylor term of the
boundary curve across the node's width, `max|V'''|·w³/6` in the node's `(u,v)` coordinates
(`V(u) = (Kt − √(t² − 4a₁b₁N))/(2a₁b₁) − c₂`, `t = u + c₁`):

| `N` | `P` | cut nodes | cubic term: median | max | fraction `> 1` |
|---|---|---|---|---|---|
| 1e13 | `N^{0.20}` | 10664 | 859  | 4.4e11 | 0.93 |
| 1e13 | `N^{0.24}` | 9741  | 116  | 1.8e10 | 0.93 |
| 1e15 | `N^{0.20}` | 46685 | 1840 | 3.9e17 | 0.92 |
| 1e15 | `N^{0.24}` | 58179 | 244  | 5.0e13 | 0.93 |

The boundary is far from parabolic across a node: ~93% of cut nodes have a cubic term `> 1`.
This is expected in hindsight — in a node's unimodular frame the boundary is again a full
hyperbola `xy = N` (that self-similarity is why the Sladkey recursion works), so a node is a
small divisor problem, not a theta sum.  A polylog evaluator for a node would be a polylog
evaluator for a (skewed) divisor problem.  **The single-theta-call replacement does not work.**
A theta-based evaluator would have to split each node into `≈ (cubic term)^{1/3}` parabolic
pieces, which is exactly the Sladkey/Hiary-`t^{1/3}`-type cost again.

## 5. Bottom line

* Pairing: high lens nodes are the primitive balanced dual frequencies (`nk ≈ m`, `k/n ≈ 1`);
  this identifies them but gives nothing to cancel against.
* Cost: the high part is cheap per node but its total grows with `N^{1/3}/P`; it is bounded by
  `N^{1/3}` and not shown below it.
* Neither cancellation nor single-theta evaluation rescues `3/10` for the lens.  The remaining
  credible route is analytic on the balanced region (Li-type tables), which is the `9/28`
  regime the project has already proved.
