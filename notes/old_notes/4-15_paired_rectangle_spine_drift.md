# Paired rectangle drift along smaller-product spines

## 0. Why this is the relevant geometry

For two threshold runs that have followed the same branch choices so far, the Farey pair
at the current node is the same. The one-row/one-column strips removed by step are
evaluated separately as single fixed-coordinate quadratic-moment sums. After those strips
are removed, write the post-strip shifted chart rectangles as
\[
B_i=[T_{0,i},T_{1,i}]_{\mathbb Z}\times
    [S_{0,i},S_{1,i}]_{\mathbb Z},\qquad i=0,1.
\]
The exact paired-region identity in Paired/NodeRegion.lean expresses the difference
of the two product-cut regions as:

1. the product band in \(B_0\cap B_1\);
2. the product-sublevel contribution in \(B_1\setminus B_0\);
3. the negative product-sublevel contribution in \(B_0\setminus B_1\).

When the weight is supported in the threshold band \(n_0<xy\le n_1\), the third term
vanishes. The remaining rectangle difference is a disjoint union of at most four
axis-parallel strips by Paired/Rectangle.lean.

In node chart coordinates the product is
\[
H_F(T,S)=-qT^2+KTS-pS^2.
\]
For fixed \(T\) it is strictly concave quadratic in \(S\), and for fixed \(S\) it is
strictly concave quadratic in \(T\). Thus its intersection with
\(n_0<H_F(T,S)\le n_1\) is a union of at most two integer intervals on either kind of
slice. A polynomial weight \(P(xy)\), with \(\deg P=d\), becomes a
polynomial of degree at most \(2d\) along the slice and is summed exactly by Faulhaber
moments. Therefore:

- the common rectangle costs \(O(\min(w,h)\operatorname{poly}(d))\) slices, using the
  shorter side of the fallback leaf;
- a rectangle-difference strip costs \(O(\text{its thickness}\cdot\operatorname{poly}(d))\).

The geometric task is to sum those strip thicknesses over the mismatch frontier.

## 1. Exact child-rectangle endpoint recurrences

Let \(N\) be a post-strip node with Farey data \(F\), offsets \(c_1,c_2\), and rectangle
\[
T_0=c_1+1,\quad T_1=c_1+w,\quad
S_0=c_2+1,\quad S_1=c_2+h.
\]
At a genuine branch put
\[
U=u_4+c_1=N.u4Raw(n),
\]
\[
V_0=v_4+c_2,\qquad V_1=v_5+c_2.
\]
The Vfloor definitions give
\[
V_j=
\left\lfloor
\frac{K(U+j)-\sqrt{(U+j)^2-4pn}}{2p}
\right\rfloor,\qquad j=0,1.
\]
These are global chart split coordinates: the dependence on the node offsets has
cancelled.

The child definitions in Sladkey/Basic.lean give the following exact rectangles.

### Left child

Since
\[
w_L=u_4,\quad h_L=h-u_4-v_4,\quad
c_{1,L}=c_1,\quad c_{2,L}=c_1+c_2+u_4+v_4,
\]
its endpoints are
\[
\boxed{
(T_{0,L},T_{1,L},S_{0,L},S_{1,L})
=(T_0,\ U,\ U+V_0+1,\ T_0+S_1-1).
}
\tag{1.1}
\]

### Right child

Since
\[
w_R=w-u_4-1-v_5,\quad h_R=v_5,\quad
c_{1,R}=c_1+c_2+u_4+1+v_5,\quad c_{2,R}=c_2,
\]
its endpoints are
\[
\boxed{
(T_{0,R},T_{1,R},S_{0,R},S_{1,R})
=(U+V_1+2,\ T_1+S_0-1,\ S_0,\ V_1).
}
\tag{1.2}
\]

These formulas are the structural reason the strip cost is manageable. On a consecutive
left-child chain, \(T_0\) is inherited unchanged, \(S_1\) changes by adding \(T_0-1\),
and the other two edges are reset to the current split coordinates. On a consecutive
right-child chain, \(S_0\) is inherited unchanged, \(T_1\) changes by adding \(S_0-1\),
and the other two edges are reset.

## 2. Split-point drift in the low region

Let
\[
n_0=N-H,\qquad n_1=N+H+1,\qquad
H=\lfloor N^{2/5}\rfloor,\qquad
\Delta=n_1-n_0.
\]
For a Farey node let \(D=F.D\), \(p=F.p\), \(q=F.q\), \(K=F.K\). Define the
continuous split abscissa
\[
\tau(n)=(K+2p)\sqrt{n/D}.
\]
Then \(U(n)=\lfloor\tau(n)\rfloor\). Since
\[
K^2=4pq+1,\qquad D=p+q+K,
\]
we have \(K+2p=D+p-q\), hence \(0<K+2p\le2D\). Consequently
\[
\begin{aligned}
|U(n_1)-U(n_0)|
&\le 1+\frac{K+2p}{\sqrt D}
       \bigl(\sqrt{n_1}-\sqrt{n_0}\bigr)\\
&\le 1+\frac{2\sqrt D\,\Delta}{\sqrt{n_1}+\sqrt{n_0}}.
\end{aligned}
\tag{2.1}
\]

The other two split coordinates are controlled by the tangent-intercept estimate in
notes/old_notes/4-15_farey_tangent_cap_count.md. At a branch, step_branch_c1_lt and
OffInv give
\[
4pn<(c_1+1)^2\le U(n)^2,
\]
so the square roots in \(V_0,V_1\) are real. The tangent function
\[
f_n(t)=t+\frac{Kt-\sqrt{t^2-4pn}}{2p}
\]
has its minimum \(2\sqrt{Dn}\) at \(t=\tau(n)\). The certified curvature estimate used
in the tangent-cap note, under the spine survival bound
\[
D\le0.62\,N^{1/3},
\tag{2.2}
\]
gives the upper intercept bounds
\[
U(n)+V_0(n)\le2\sqrt{Dn}+2,\qquad
U(n)+1+V_1(n)\le2\sqrt{Dn}+2.
\]
For the lower bounds, the corresponding real root \(s_-(t,n)\) lies on \(xy=n\),
so \(t+s_-(t,n)=Ax+By\ge2\sqrt{Dxy}=2\sqrt{Dn}\) by AM--GM. The integer
floor in Vfloor loses less than one. Hence
\[
U(n)+V_0(n)=2\sqrt{Dn}+O(1),\qquad
U(n)+1+V_1(n)=2\sqrt{Dn}+O(1).
\tag{2.3}
\]
The constants are independent of the node and \(N\). Taking differences between \(n_0\)
and \(n_1\) gives
\[
\boxed{
\max\{|\,\Delta U\,|,\ |\,\Delta(U+V_0)\,|,
                    |\,\Delta(U+1+V_1)\,|\}
\ll 1+\frac{\sqrt D\,\Delta}{\sqrt N}.
}
\tag{2.4}
\]
Here \(\Delta X\) denotes \(X(n_1)-X(n_0)\), not the threshold width.

For all nodes on a certified low-side spine, (2.2) and \(\Delta\asymp N^{2/5}\) imply
\[
\boxed{
|\Delta U|+|\Delta V_0|+|\Delta V_1|
\ll 1+N^{1/15}.
}
\tag{2.5}
\]
The individual \(V_1\) estimate follows by subtracting \(\Delta U\) from
\(\Delta(U+1+V_1)\); \(V_0\) is analogous.

The key point is that the required split-coordinate control is only \(N^{1/15}\), not
\(O(1)\), at deep nodes. The root-only displacement theorem is not being extrapolated
unchanged to descendants.

## 3. Rectangle drift along one maximal smaller-product spine

Let \(k\) be the number of common branch steps already taken along a maximal
smaller-product spine.

At a left spine head (a root or the off-spine left child which starts a new left
smaller-product spine), the two relevant endpoint differences \(\Delta T_0,\Delta S_1\) are \(O(1)\):

- at a root this is the root edge-stability theorem (edge displacement at most \(13\));
- at a non-root head, the preceding parent has \(D\le4m\), where \(m\) is the new
  smaller product. Indeed \(K\le p+q\), since
  \((p+q)^2-K^2=(p-q)^2-1\ge0\), and the new smaller product is \(\max(p,q)\)
  at the off-spine child. If the new head is retained in the low region then \(m\le P\), so
  (2.4) at the parent is \(O(1)\). Formula (1.1), applied to the off-spine left child of a right spine, expresses the new
  head's relevant endpoints using just those split coordinates.

Along the left spine, (1.1) yields
\[
\Delta T_0(k)=\Delta T_0(0),\qquad
\Delta S_1(k)=\Delta S_1(0)+k\,\Delta T_0(0),
\]
while \(T_1(k)\) and \(S_0(k)\) are reset to the current split coordinates. Therefore
\[
\max_{\nu\in\{T_0,T_1,S_0,S_1\}}
|\Delta\nu(k)|
\ll 1+k+N^{1/15}.
\tag{3.1}
\]

The right-spine calculation is symmetric. At a right spine head (a root or the off-spine
right child which starts a new right smaller-product spine), \(\Delta S_0,\Delta T_1=O(1)\); along the
right spine,
\[
\Delta S_0(k)=\Delta S_0(0),\qquad
\Delta T_1(k)=\Delta T_1(0)+k\,\Delta S_0(0),
\]
and the other two endpoints reset to the current split coordinates. At a non-root head,
formula (1.2), applied to the off-spine right child of a left spine, gives the required
\(O(1)\) initial pair. Thus (3.1) holds for both spine directions.

This is the useful correction to an overly strong constant-width intuition: descendant
rectangle edges are not uniformly \(O(1)\)-close. Their displacement grows linearly in
the current spine length, plus the \(N^{1/15}\) split-point motion. The growth is
nevertheless summable over the mismatch frontier.

### 3.1 The strip-decision forcing term (important correction)

Equations (1.1) and (1.2) map a post-strip parent to its **raw child**. Before that
child is used as the next branch state, its own \`strip1\`/\`strip2\` operations may
change the lower endpoints. This cannot simply be ignored.

Along a left-child spine, let \(\alpha_j\in\{0,1\}\) record whether \`strip2\` removes
the first column of the \(j\)-th child. The exact post-strip endpoint recurrences are
\[
T_{0,j+1}=T_{0,j}+\alpha_{j+1},\qquad
S_{1,j+1}=T_{0,j}+S_{1,j}-1.
\tag{3.2}
\]
For the two threshold runs, write \(\delta\alpha_j=\alpha_j(n_1)-\alpha_j(n_0)\).
Then
\[
\begin{aligned}
\delta T_{0,k}
 &=\delta T_{0,0}+\sum_{j=1}^{k}\delta\alpha_j,\\
\delta S_{1,k}
 &=\delta S_{1,0}+k\,\delta T_{0,0}
   +\sum_{j=1}^{k-1}(k-j)\delta\alpha_j.
\end{aligned}
\tag{3.3}
\]
The right-child spine has the transpose recurrence: if \(\beta_j\) records whether
\`strip1\` removes the first row, then
\[
\begin{aligned}
\delta S_{0,k}
 &=\delta S_{0,0}+\sum_{j=1}^{k}\delta\beta_j,\\
\delta T_{1,k}
 &=\delta T_{1,0}+k\,\delta S_{0,0}
   +\sum_{j=1}^{k-1}(k-j)\delta\beta_j.
\end{aligned}
\tag{3.4}
\]

Thus the linear-in-\(k\) estimate (3.1) is valid when the relevant strip decisions agree
along the spine, but in general there is an extra *weighted strip-discrepancy* term
\[
A_F^{L}:=\sum_{j=1}^{k-1}(k-j)|\delta\alpha_j|,
\qquad
A_F^{R}:=\sum_{j=1}^{k-1}(k-j)|\delta\beta_j|.
\tag{3.5}
\]
For a general mismatch spine the correct estimate is
\[
E_F\ll 1+k+N^{1/15}+A_F^{L}+A_F^{R}.
\tag{3.6}
\]
The unweighted number of strip discrepancies is \(O(k)\) and each removed strip is
itself a one-dimensional quadratic-moment sum. But that fact alone does **not** bound
the weighted quantities (3.5): a discrepancy near the head can move the far endpoint
of the final child rectangle through many subsequent shears.

There are two plausible ways to close this:

1. prove a sparsity/telescoping lemma for the strip indicators, giving
   \(\sum_F(A_F^L+A_F^R)\le N^{4/15+o(1)}\); or
2. carry the discrepant strips as a staircase of fixed-coordinate slices in the common
   ancestor chart, and sum that staircase directly by polynomial moments, without
   replacing it by its large axis-aligned bounding rectangle.

Until one of these is proved, the aggregate rectangle-strip estimate below is conditional
on the extra weighted strip-discrepancy budget. This is the current precise geometric gap.

## 4. Aggregate strip budget for fallback mismatches

Consider the paired traversal that:

1. begins with corresponding root nodes at \(n_0,n_1\);
2. whenever both states branch, applies the exact common-branch decomposition and
   continues with the two corresponding child pairs;
3. stops a pair at its first branch/leaf mismatch.

A branch/leaf mismatch belongs to one maximal smaller-product spine. No second
mismatch can occur on that same spine: the paired traversal has already stopped that child
pair. At the mismatch, the other endpoint is a branch. Continue that branching endpoint
along its smaller-product child; the existing survival-to-fallback theorem supplies a
fallback leaf on this continuation. Charge the mismatch to that future fallback leaf.
Different mismatch spines give distinct fallback leaves in the corresponding endpoint
tree, and those leaves form a prefix-antichain.

Split the mismatch set according to which endpoint tree supplies the future fallback.
Applying the existing \`spineIdx\` injection separately to the two endpoint trees gives
\[
\#\mathcal M\ll P\log(2P).
\tag{4.1}
\]
If \(k_F\) is the number of common branch steps from the head of the mismatch spine to
the mismatch, it is no larger than the full branch length from that head to the charged
future fallback. These charged spine segments are disjoint within each endpoint tree, so
\[
\sum_{F\in\mathcal M}k_F
\le B_{\rm low}(n_0)+B_{\rm low}(n_1)
\ll N^{1/6}\sqrt P\log(2P)
\tag{4.2}
\]
by notes/old_notes/4-15_spine_length_charge.md.

Combining (3.1), (4.1), and (4.2),
\[
\begin{aligned}
\sum_{F\in\mathcal M}
\max_\nu|\Delta\nu(F)|
&\ll
\sum_{F\in\mathcal M}(1+k_F+N^{1/15})\\
&\ll
N^{1/6}\sqrt P\log(2P)
+P N^{1/15}\log(2P).
\end{aligned}
\]
For \(P\asymp N^{1/5}\), both terms have exponent \(4/15\):
\[
\boxed{
\sum_{F\in\mathcal M}
\max_\nu|\Delta\nu(F)|
=O(N^{4/15}\log N).
}
\tag{4.3}
\]

At a fallback mismatch, the common-rectangle band uses at most
\(\min(w,h)\) slices of the fallback-side rectangle, exactly the axis charged by the
fallback work model. At a terminal mismatch, one post-strip side is at most \(C=10\);
at an empty mismatch, the post-strip rectangle is empty and the pre-strip node has at
most one row or one column, which is handled separately. In either of the latter cases,
the corresponding side of the other endpoint's rectangle is at most
\(C+O(E_F)\), where
\[
E_F=\max_\nu|\Delta\nu(F)|.
\]
Thus terminal and empty mismatch regions require \(O(C+E_F)\) fixed-coordinate slices.
The strip removed by each application of \`strip1\` or \`strip2\` is also one fixed-coordinate
slice, and is summed separately.

The rectangle-difference strips at every mismatch cost \(O(E_F)\), so their aggregate
cost is (4.3). The sum of fallback-axis costs is
\(O(N^{1/6}\sqrt P\log P)\) by the existing fallback-work theorem. The total terminal/empty
short-side cost is \(O((C+1)P\log P+ \sum_F E_F)\). Each fixed-coordinate product-band
slice is a union of at most two integer intervals and is summed by the exact
quadratic-moment / Faulhaber formula. Hence the **all-leaf mismatch subfrontier**, conditional
on the split-drift and spine-transfer lemmas, has cost
\[
\boxed{
T_{\rm leaf\ mismatch}
=O(N^{4/15}\operatorname{polylog}N).
}
\tag{4.4}
\]
This includes fallback, terminal, and empty leaves; the strip removal accounting is
separate and has only a constant number of slices per mismatch.

## 5. Exact remaining obligations

The preceding estimate is a conditional theorem, not yet a completed correction algorithm.
The formal/research obligations are:

1. **Split drift in Lean.** Formalize (2.1) and transport the tangent-intercept estimate
   from the existing OffInv/branch geometry to the two quantities
   \(U+V_0\) and \(U+1+V_1\). These are precisely the combinations used by the child
   rectangle endpoints.
2. **Spine-head reset.** Formalize the root/off-spine-head cases that give the \(O(1)\)
   initial fixed-edge displacement in §3. The needed parent determinant estimate is
   \(D\le4m\) at an off-spine parent when the new child smaller product is \(m\).
3. **Mismatch antichain.** Show the branch/leaf stopping set in the paired traversal is a
   prefix-antichain with at most one mismatch on each maximal smaller-product spine.
4. **Terminal/empty mismatches.** The estimate above treats branch/fallback mismatches.
   Terminal leaves have a side of length at most \(C=10\), and empty leaves have zero
   node region, but their rectangle-difference pieces still need a separate exact
   charge. Do not silently fold them into (4.4) without proving the needed frontier
   displacement bound.
5. **Polynomial slice evaluator.** Give a Lean theorem turning a fixed-coordinate
   product-band slice into at most two integer intervals and summing \(P(H)\) by
   Faulhaber moments; apply it to each of the four rectangle-difference strips.

The resulting \(4/15\) bound is therefore established for the fallback-mismatch
subfrontier, conditional on the split-drift and spine-transfer lemmas. The terminal
mismatch geometry is still open.

## 6. Relation to the independent-threshold low-side route

The low-side \(4/15\) charge in notes/old_notes/4-15_spine_length_charge.md can alternatively be
applied independently at each of the four cumulative thresholds in the compact-bump
identity. That route does not need a paired recursion tree for its low-side cost, though
the high-\(m\) residual still needs its own exact connection to the dual expansion.

The present note addresses a different potential use of pairing: avoiding separate
rectangle evaluations at a branch/leaf mismatch by paying for one common-rectangle band
and a small aggregate number of boundary slices. It is not needed to claim the existing
conditional low-side \(4/15\) theorem, and it does not resolve the high-side residual.
