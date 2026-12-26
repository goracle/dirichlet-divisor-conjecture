# Three-direction thin-slice moments for paired Farey regions

## 0. Purpose and status

The exact Sladkey branch partition already separates a middle polygon (a signed union of
triangles) from two product-cut child rectangles. The polygon is handled by polynomial
lattice moments; the children retain the hyperbola condition and are recursively processed.
For paired thresholds, the remaining geometric difficulty is the one-sided branch/leaf
mismatch: one state has split while the other has not.

This note develops a reusable exact summation primitive for thin pieces of that mismatch.
The algebraic lemma is unconditional for positive Farey data. Turning it into a complexity
improvement is conditional on proving that the mismatch really is a bounded number of thin
slices. No global \(3/10\) or \(4/15\) cost conclusion is claimed here.

Relevant existing code:
- `Sladkey/Recursion.lean`: `stepCore`, its terminal/fallback cases, and child definitions.
- `Sladkey/WeightedAlgebra.lean`: `Node.H`, the unimodular chart, and child-coordinate
  preservation.
- `Paired/GeneralWeightPartition.lean`: the exact `branchPoly\) + child1 + child2 partition.
- `Paired/RootStability.lean` and `notes/old_notes/4-15_root_pair_stability.md`: root-level parameter
  displacement bounds (not yet a descendant-uniform theorem).
- `notes/old_notes/4-15_polynomial_weight_extension.md`, §9: exact paired-rectangle and common-branch
  identities, and the remaining mismatch obligation.

## 1. The three natural slice directions

Let \(F=((a_1,b_1),(a_2,b_2))\) be a Farey pair, with all four entries positive, and let
\[
 t=u+c_1,\qquad s=v+c_2,
\]
\[
 X=b_2t-b_1s,\qquad Y=a_1s-a_2t,\qquad H_F(u,v)=XY.
\]
The determinant-one condition makes this the exact integer chart used by the node algebra.
Every descendant of a positive root Farey pair has positive entries, since each child replaces
one vector by the sum of the two positive vectors.

The branch partition uses only three types of linear boundary:
\[
 u=\text{constant},\qquad v=\text{constant},\qquad u+v=\text{constant}.
\]
The product \(H_F\), restricted to a line in any of these directions, is a concave quadratic
in the remaining integer parameter.

### Fixed \(u\)

Write
\[
 X_0=b_2(u+c_1)-b_1c_2,\qquad
 Y_0=a_1c_2-a_2(u+c_1).
\]
Then
\[
 H_F(u,v)=(X_0-b_1v)(Y_0+a_1v)
 =-a_1b_1v^2+(a_1X_0-b_1Y_0)v+X_0Y_0.
\]
Its leading coefficient is strictly negative.

### Fixed \(v\)

Write
\[
 X_0=b_2c_1-b_1(v+c_2),\qquad
 Y_0=a_1(v+c_2)-a_2c_1.
\]
Then
\[
 H_F(u,v)=(X_0+b_2u)(Y_0-a_2u)
 =-a_2b_2u^2+(b_2Y_0-a_2X_0)u+X_0Y_0.
\]
Again the leading coefficient is strictly negative.

### Fixed \(r=u+v\)

Substitute \(v=r-u\). Put
\[
 X_0=b_2c_1-b_1(c_2+r),\qquad
 Y_0=a_1(c_2+r)-a_2c_1.
\]
Then
\[
 X=(b_1+b_2)u+X_0,\qquad
 Y=-(a_1+a_2)u+Y_0,
\]
and hence
\[
 H_F(u,r-u)=
 -(a_1+a_2)(b_1+b_2)u^2
 +((b_1+b_2)Y_0-(a_1+a_2)X_0)u+X_0Y_0.
\]
This is also strictly concave.

The point is not merely that the product is quadratic. It is concave in all three directions
which occur as edges of the branch partition.

## 2. A product band cuts each slice into at most two intervals

Let \(q(k)\) be any concave quadratic on the integer line, and let \(r_0<r_1\). The real
superlevel set \(\{x:q(x)>r\}\) is an interval (possibly empty). Therefore, on any finite
integer interval \(I\),
\[
 \{k\in I:r_0<q(k)\le r_1\}
 =
 \bigl(\{q>r_0\}\setminus\{q>r_1\}\bigr)\cap I
\]
is a union of at most two integer intervals: the two sides between the outer and inner
quadratic roots. Degenerate cases (a missing root, tangency, or an empty band) only reduce
the number of intervals.

Every additional half-space constraint defining a rectangle or branch polygon becomes a
linear inequality in \(k\) after fixing one of \(u,v,r=u+v\). Intersecting those inequalities
with the band therefore still gives at most two intervals per convex polygon component.
A fixed finite union of such components gives a fixed finite number of intervals.

This is an exact set statement; it does not use an asymptotic approximation to the square-root
boundary.

## 3. Exact polynomial moment evaluation

Suppose the weight on the product band is a polynomial
\[
 P(z)=\sum_{j=0}^{d}c_jz^j.
\]
On any one of the three slice directions, \(q(k)=H_F(\cdot)\) has degree at most two, so
\(P(q(k))\) has degree at most \(2d\). If the admissible slice is a union of \(J=O(1)\)
integer intervals \([A_\ell,B_\ell]\), then
\[
 \sum_{\substack{k\in I\\r_0<q(k)\le r_1\\\text{linear clips}}}P(q(k))
 =
 \sum_{\ell=1}^{J}\sum_{j=0}^{2d}
       \gamma_j\bigl(S_j(B_\ell)-S_j(A_\ell-1)\bigr),
\]
where \(P(q(k))=\sum_{j=0}^{2d}\gamma_jk^j\) and
\(S_j(m)=\sum_{1\le k\le m}k^j\), extended to the relevant integer endpoints in the usual
signed way. Thus the cost per slice is \(\operatorname{poly}(d)\), independent of the length
of the slice.

For a piecewise-polynomial spline weight, split at its finitely many product knots. Each
additional knot creates at most two more slice intervals, so the cost remains polynomial in
the spline degree and the number of knots.

The endpoints are exactly computable from the quadratic inequalities using integer
\(\lfloor\cdot\rfloor/\lceil\cdot\rceil\) square-root formulas, of the same type already used
by `Node.Vfloor` and `Node.Ufloor`. A Lean implementation should first prove the interval
shape and then reuse/extend the existing floor-linear-square-root boundary lemmas.

## 4. Why this matches the branch polygon

The current branch polygon is the union of
\[
\begin{aligned}
\Pi_L&=\{1\le u\le u_4,\ 1\le v,\ u+v\le u_4+v_4\},\\
\Pi_R&=\{u_4<u,\ 1\le v\le v_5,\ u+v\le u_4+1+v_5\},
\end{aligned}
\]
intersected with the parent node rectangle. By the exact hypotheses in
`nodeWeightSum_branch`, every point of these polygons is already below the product cutoff;
that is why their polynomial moments are available without a hyperbola filter.

Now compare two branch polygons with parameters
\((u_4,v_4,v_5)\) and \((u'_4,v'_4,v'_5)\). Change the parameters one at a time. Moving
\(u_4\) by one changes membership only on a constant number of slices with \(u\) fixed or
\(u+v\) fixed; moving \(v_4\) changes only a slice with \(u+v\) fixed; moving \(v_5\)
changes only slices with \(v\) fixed or \(u+v\) fixed. Therefore, if
\[
 |u_4-u'_4|+|v_4-v'_4|+|v_5-v'_5|\le D,
\]
the symmetric difference is contained in \(O(D)\) slices from the three directions above.
If a product-band weight is present, §2–§3 evaluate these slices in
\(O(D\,\operatorname{poly}(d))\) arithmetic operations. If the polygon is fully below the
cutoff on both sides, the existing triangle-moment formula is simpler and already does this.

The new value of this formulation is at the *clipped* interface: intersection with a second
node's rectangle or with one of the child-region half-spaces adds only linear inequalities
on each slice, so it does not destroy the two-interval property.

## 5. Applying this to a one-sided branch/leaf mismatch

At a paired state with common Farey data, suppose one endpoint branches and the other is a
leaf. The branch-side exact partition is
\[
 \Omega_{\rm br}=\Pi_L\ \dot\cup\ \Pi_R\
                  \dot\cup\ \Omega_{\rm child,L}\ \dot\cup\ \Omega_{\rm child,R}.
\]
Intersect every piece with the leaf-side region before summing. On a fixed \(u\), \(v\), or
\(u+v\) slice, all rectangle and polygon constraints are linear, while the product-band
constraint is one concave quadratic. Thus each clipped slice is a bounded number of integer
intervals and is exactly summable by §3.

This gives a clean *representation* of a mismatch intersection. It gives a fast algorithm
only when at least one slice direction has a small projection width. There are two plausible
sources of that thinness:

1. A terminal leaf has, after its boundary strips, one side of length at most the terminal
   threshold \(C\). Then use fixed-\(u\) or fixed-\(v\) slices; the per-mismatch cost is
   \(O(C\,\operatorname{poly}(d))\).
2. A fallback mismatch occurs near one of the split degeneracies in `stepCore`
   (`u4Left`, `u4Right`, `nonposV`, or `degenerateChild`). The branch-side residue
   should then be thin in \(u\), \(v\), or \(u+v\), respectively. This is a case-analysis
   target, not yet a theorem: it requires quantitative displacement bounds for the split
   parameters and for the post-strip node.

In particular, a large clipped polygon is **not** cheap just because it has constant
combinatorial complexity. The short-slice projection bound is essential.

## 6. Concrete next theorem

The useful Lean target is not another general triangle-moment theorem. It is a generic
slice-evaluation theorem for a positive Farey node:

> Given a node with positive Farey coefficients, a product band
> \(r_0<H_F\le r_1\), and a domain that is a finite union of intersections of a rectangle
> with a fixed number of linear half-spaces, each fixed-\(u\), fixed-\(v\), or fixed-\(u+v\)
> section is a union of at most a fixed number of integer intervals, and its
> polynomial-in-\(H_F\) sum is given by Faulhaber moments.

Then add a separate mismatch theorem supplying a small slice projection:
\[
 \#\{\text{relevant fixed-coordinate slices}\}
 \le O(C+D),
\]
where \(C\) is the terminal threshold and \(D\) is the paired split-parameter displacement.

The first theorem is algebraic/finite and should be straightforward to formalize. The second
is the real analytic-combinatorial obligation. Existing root stability proves bounded
displacement for the root rectangle and first root split only; it does not yet give the
descendant-uniform \(D\) needed here.

## 7. What this does and does not buy

- It turns every thin mismatch piece into exact one-dimensional interval sums, even when the
  thin direction is diagonal rather than horizontal/vertical.
- It reuses the same polynomial moment technology as `triMoments`/`polygonNMoments`,
  but allows the product-band cutoff to remain present.
- It may remove the need to construct a new clipped Node: keep both genuine source nodes and
  evaluate their difference on the thin interface.
- It does **not** show that all branch/leaf mismatches are thin, bound how many mismatches
  occur, or establish the target exponent. Those claims require the missing uniform
  displacement and frontier-count arguments.

## 8. Two refinements: arbitrary integer directions, and the fallback warning

The concavity in the three branch-edge directions is stronger than is actually needed.
Let a slice be any integer-affine line
\[
 (u,v)=(u_0,v_0)+k(\alpha,\beta),\qquad k\in\mathbb Z.
\]
Since \(H_F=XY\) is a product of two affine-linear forms, its restriction is a quadratic
\[
 q(k)=Ak^2+Bk+C
\]
with no sign restriction on \(A\). If \(A>0\), the sublevel sets \(\{q\le r\}\) are
intervals; if \(A<0\), the superlevel sets \(\{q>r\}\) are intervals; if \(A=0\), the
level sets are linear half-lines or are constant. In every case,
\[
 \{k:r_0<q(k)\le r_1\}
\]
is a union of at most two integer intervals (with the linear/constant cases no worse).
Thus the exact moment evaluator works along *any* integer-affine slice direction, not only
the three branch-edge directions. This is useful because a strip inherited from a root-box
edge becomes an oblique family of integer-affine slices after a unimodular Farey coordinate
change.

More explicitly, if the common Farey chart has
\[
 t=a_1x+b_1y,\qquad s=a_2x+b_2y,
\]
then a root-coordinate strip \(t_0<t\le t_0+D\) is the union of exactly \(D\) integer
slices \(a_1x+b_1y=j\). On each slice, \(xy\) is quadratic in the free integer parameter,
so a polynomial-in-\(xy\) product-band contribution is exactly summable in
\(O(D\,\operatorname{poly}(d))\) arithmetic operations. The analogous statement holds for
an \(s\)-strip. Unimodularity guarantees that these are genuine integer lattice slices.

This suggests a potentially better invariant for paired traversal: retain the two original
root boxes and, at every common Farey state, describe the discrepancy using the *root
coordinates* \(t,s\), rather than measuring thickness in the descendant's \(u,v\) axes.
A root-axis strip remains a bounded number of oblique slices in every descendant chart.
The branch-polygon and child constraints only add linear inequalities on each slice, so they
do not spoil the interval structure.

There is an important caveat: this observation applies to discrepancies that are already
known to be inherited root-box strips. A branch split itself depends on \(n\), and the
child rectangles have \(n\)-dependent tangent boundaries. The root-strip argument does
not prove that those moving split boundaries differ by bounded root-coordinate width at
descendant states. That is a separate stability lemma and is still open.

Finally, the fallback cases must not be described as automatically thin. The exact
stepCore_fallback theorem says only
\[
 C<N2.w,\qquad C<N2.h,
\]
and the fallback work is \(1+\min(N2.w,N2.h)\). In particular, the terminal-leaf
argument (one side at most \(C\)) does not apply to fallback leaves. The four fallback
predicates in stepCore identify why the tangent split failed, but by themselves they do
not bound the smaller side by \(O(C)\) or by a constant. A paired mismatch ending in a
fallback therefore needs either:
- a separate bound from the existing fallback/spine charge, or
- a new geometric argument showing that its intersection with the other endpoint is thin.

Until one of those is proved, the thin-slice method is an exact evaluator for a thin
fallback discrepancy, not a proof that every fallback discrepancy is thin.
