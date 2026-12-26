# Scripts for `notes/old_notes/3-10_and_4-15_correction_region_cost.md`

Pure-Python, integer arithmetic, no dependencies. Run from this directory.

- `sladkey_model.py` — faithful transcription of `Sladkey/Recursion.lean`
  (`floorLinSqrt`, `Node.H`, `Vfloor`, `Ufloor`, `u4Raw`, `strip1`, `strip2`, `stepCore`,
  `child1`, `child2`) and of the root loop of
  `cuberoot/weighted_sladkey.py::weighted_half_region`. `global_split` returns the
  chart-independent split data `(T, A, B, S) = (U, U+V₀, U+1+V₁, V₁)`.
- `verify_partition.py` — validates the model: checks that the branch partition exactly
  tiles `{(u,v) ∈ R : H ≤ n}` at every root, by brute force. Run this first.
- `intra_state_gap.py` — §3.5. Distribution of `v₄ − v₅` over every branch node.
- `frontier_displacement.py` — §3.6. Max paired displacement of `(U, A, B, V₁)` bucketed by
  `D ≤ P`, `max(p,q) ≤ P`, `min(p,q) ≤ P`.
- `mediant_integer_checks.py` — §3.4. The three integer inequalities behind Theorem 3.2.
  Inequality (i) is sampled on nine lattice points per node and is a transcription guard
  only — Lemma 3.1 is an identity and needs no numerical support.
- `overlay_counterexample.py` — §3.2. Brute-force refutation of
  `Π¹ ∩ band ∩ R⁰ ⊆ G₁⁰ ∪ G₂⁰`; prints the offending lattice points. The `cover` tag
  checks the cover-cone identity (passes); the `overlay` tag is the failure.
- `vfloor_step_drop.py` — §5. Shows the one-column `Vfloor` drop is bounded by 2 only *at*
  the split column (max 2 there, max 257 over all `u ≤ u₄`), which is why the originally
  proposed `weightedVfloor_step_drop_le_two` is false.
- `exponent_lp.py` — §2.4 and §2.5.

For [4-15_cut_to_dual_index_correspondence.md](../4-15_cut_to_dual_index_correspondence.md):

- `farey_dual_index.py` — §2. For every branch node, checks that the B-process stationary
  point `x* = sqrt(b3*n/a3)` of the dual mode `(j,k) = (b3,a3)` lies inside that node.
- `mediant_tangency_stationary.py` — §2. Checks `t*+s* = 2*sqrt(D*n)` (the AM–GM equality
  case) and that the branch polygon's diagonal `max(A,B)` sits within 1 of it.
- `cutoff_mismatch.py` — §3. Node → mediant injectivity and coprimality, and the retained
  node counts under the three candidate frontiers `min(p,q) <= P*`, `max(p,q) <= P*`,
  `D <= P*`. Minimises the four-constraint exponent LP, confirms
  `θ*(κ) = 3κ/(8κ+2)` for `κ ≤ 1`, and the `1/3` cap for the sieve substitute.

Runtimes are minutes at the default `N` ranges; the brute-force scripts are the slow ones.

For [4-15_cut_residual_measurement.md](../4-15_cut_residual_measurement.md) — C, `__int128`,
build with `gcc -O3 -march=native -o band band.c -lm`:

- `band.c` — classifies every band lattice point of the truncated run as cone / low / cut.
  `./band 1e15 F` with `F` = 0 for the `min(p,q) <= P` frontier, 1 for `D <= P`, 2 for
  `max(p,q) <= P`. Reproduces the Python model's counts exactly at `1e7..1e9`.
- `slices.c` — for the cut cells only, counts distinct (node, line) pairs in each of the
  three chart directions of each cut node's own Farey data, i.e. the cost of a thin-slice
  evaluator on the residual. `./slices 1e15`.
- `keyaudit.c` — §8. Traverses the truncated run recording the full node identity
  `(c1,c2,a1,b1,a2,b2)` of every cut node; reports collisions of the reduced `(c1,c2)` key.
- `common.c` — §9. The one-common-tree route: sums the Theorem 3.2 mediant-slice bound and
  `sqrt(D)` over the retained forest. `NOEXACT=1 ./common 1e16` skips the exact
  occupied-line scan (which is quadratic in the node width).
- `dfront.c` — §11. The D-frontier common tree with the top loop stopped at P: retained
  node count, max/sum of the Theorem 3.2 slice bound, terminal and fallback leaf counts.
- `dband.c` — §11. Band mass (cone / retained / cut) under that same configuration.

For [4-15_Dfront_cut_cell_slicing.md](../4-15_Dfront_cut_cell_slicing.md):

- `partA.c` — §1. Walks the D-frontier retained tree checking all eight `stepCore` branch
  tests, reporting the minimum of each and the node-size ratios `w*D^1.5/sqrt(n)`.
- `partB.c` — §§3–4. For each D-frontier cut cell, counts occupied lines in the three chart
  directions (best per cell summed into `S_D`), and separately recurses the cell to
  completion to get the local Sladkey cost.

For [4-15_Dfront_offset_aggregation.md](../4-15_Dfront_offset_aggregation.md):

- `offs.c` — §§1,3,4. Over the full D-frontier cut family: validates the floor normal form
  (1.1)-(1.2) column by column against the recursion's own `Vfloor` test, checks discriminant
  positivity, tests the exact offset closed forms `c1 = isqrt(4 p n1)`, `c2 = isqrt(4 q n1)`
  and the candidate extent forms, reports which rectangle edges bind, and counts cut cells
  sharing one Farey direction `(a1,b1)`.

For [4-15_parent_vector_scaled_geometry.md](../4-15_parent_vector_scaled_geometry.md):

- `pv.c` — §§2,3. Validates all six Part A identities and all five Part B transform
  identities over every band point of every cut cell, plus the first-crossing and shell
  bounds, using the actual node offsets.
- `pv2.c` — §§4,5. Reindexing cardinalities (AB, A+B, A-B, k, p, m, x) and the active-root
  count histogram; also attributes the shell violations to root cells.
- `pv3.c` — §4. Brute-force check that C_p(t,B) equals the multiplicative
  M_p(t,B) = prod (1_{l^e|B} + 1_{l^e|B-t}), and the w/p ratio range.

## `kb.c` — fixed-\(p\) CRT-root batch geometry

Companion to `notes/old_notes/4-15_fixed_p_root_batch_geometry.md`. Mirrors
`Sladkey/Recursion.lean` exactly (`isqrt128`, `flms`, `Vfloor`, `u4Raw`, `poststrip`,
`C2DEF 10`), walks the \(D\)-frontier, and collects every cut cell with its
\((p,q,K,r,k,c_1,c_2,w,h,D,\Delta_K)\).

Checks and reports:

- `[1A]` the \(p\)-range, and that each cut cell's \(k\) is the unique class representative in
  \((T_p,T_p+p]\) with \(T_p=\max(p,\kappa_p)\);
- `[1B]` the shell bound \(D\le4P\), separating roots from non-roots;
- `[2]` the four \((u,z,K)\) identities \(K=2r+1\), \(K^2-1=4pq\), \(K^2\equiv1\ (4p)\), \(K\) odd;
- `[3.1]`/`[3.3]`/`[3.5]`/`[3.6]` whether \(c_1\) is common within a \(p\)-group, the size of
  \(\Delta_K=Kc_1-2pc_2\) against \(Kc_1\), window nesting, and root collisions;
- `[4]` the **batch evaluator** — group by \((p,c_1)\), one \(z\)-scan per column over the
  \(K\)-free band, roots recovered from \(z\equiv Kt\ (2p)\), each root's own window applied —
  cross-checked against per-cell `Vfloor` enumeration. Requires mismatch 0.

Build and run:

    gcc -O3 -march=native -o kb kb.c -lm
    ./kb 1e10 ; ./kb 1e11 ; ./kb 1e12

Grouping by \(p\) alone is **incorrect**: `strip1` can shift \(c_1\) within a group and the
batch then overcounts (112 points at \(N=10^{12}\)). The key must be \((p,c_1)\).

## `gc1.c` — the corrected K-free support condition

Companion to `notes/old_notes/4-15_global_cut_residual_arithmetic.md` §1. For every \(p\le P+1\) and a
slab of columns per \(p\), scans the band \(z\)-interval and compares three predicates:
`4p | t^2-z^2` (what `kb.c` used to generate candidates), `lcm(gcd(A,p),gcd(B,p)) == p` (the
corrected support condition), and brute-force existence of a root \(r\) mod \(p\) with
`p | r(r+1)` and `z = (2r+1)t (mod 2p)`. Reports the false-positive rate of the weak condition
and requires the corrected one to agree with ground truth exactly.

    gcc -O3 -march=native -o gc1 gc1.c -lm && ./gc1 1e10 ; ./gc1 1e11 ; ./gc1 1e12

## `gc2.c` — the continued-fraction characterisation of the cut predicate

Companion to the same note, §2 and §3.C. Enumerates **every** band point in the forest region
(looping \(x\) then \(y\), no factoring), locates its root rectangle, and classifies it twice:

1. by the exact recursion — traversal with `stepCore` and `poststrip`, using the rectangle
   conditions in the children's own charts, strict/weak conventions preserved;
2. by the closed-form Stern–Brocot descent, which uses **only** the comparison `a3*x <= b3*y`
   and the survival test `a3*x + b3*y > isqrt(4*D*n1) + shift`.

Reports the four-way partition (branch-absorbed / cut cell / retained leaf / stripped), the
measured range of `A - isqrt(4Dn1)` and `B - isqrt(4Dn1)` over all node visits, the mismatch
counts for shift 0 and shift 1, and the band points per distinct \(x\).

    gcc -O3 -march=native -o gc2 gc2.c -lm && ./gc2 1e9 ; ./gc2 1e10 ; ./gc2 1e11 ; ./gc2 1e12

Run `./gc2 1e11` for the clean case: 0 mismatches on all 102 137 forest band points.

## `cf.c` — intrinsic branch thresholds and the exact path criterion

Companion to `notes/old_notes/4-15_cf_cut_criterion_and_global_evaluator.md` §§1–2. Walks the retained
\(D\)-frontier family and, at each node, compares the traversal's `stepCore` values against the
**intrinsic** quantities computed from the Farey pair and \(n_1\) alone:

    U    = isqrt((K+2p)^2 * n1 / D)
    V_i  = flms(K*(U+i), (U+i)^2 - 4*p*n1, 2*p)
    th_L = U + V_0          th_R = (U+1) + V_1

Then classifies every forest band point twice — by the exact recursion, and by the path test
using no rectangle data after the root — and reports mismatches. Also reports whether the
mediant comparison `a3*x <= b3*y` agrees with the exact side test `t <= U` (it does not), the
distribution of `th - floor(2*sqrt(D*n1))`, whether the upper caps can bind, and the predicted
number of band points on the single line `r = T_F + 1` summed over the family.

    gcc -O3 -march=native -o cf cf.c -lm && ./cf 1e9 ; ./cf 1e10 ; ./cf 1e11 ; ./cf 1e12

## `cf2.c` — the 8-point boundary-layer case, and tangent-cap intervals

Two modes. With a second argument it traces the eight band points on `5x+2y=6326` at
\(N=10^{6}\), \(F=((3,1),(2,1))\), printing each node on the path with its thresholds and
verdict:

    gcc -O3 -march=native -o cf2 cf2.c -lm && ./cf2 1e6 case

Without it, it records each retained node's tangent-cap \(x\)-interval on the hyperbola at the
band midpoint and reports total cap length against the forest \(x\)-range plus the number of
overlapping cap pairs:

    ./cf2 1e9 ; ./cf2 1e10 ; ./cf2 1e11 ; ./cf2 1e12
