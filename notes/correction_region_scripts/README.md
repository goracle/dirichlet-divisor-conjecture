# Scripts for `notes/3-10_and_4-15_correction_region_cost.md`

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
