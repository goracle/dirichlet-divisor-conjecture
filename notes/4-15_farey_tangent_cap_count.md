# Exact Farey tangent-cap counting for the paired correction

## 0. The new target

The three-direction slice note gives an exact one-dimensional description of a clipped
mismatch piece, but the slice projection can still be long. There is a better coordinate
system for the part of a mismatch lying in the branch polygon: use the primitive tangent
direction of the current Farey cone.

For a Farey pair
\[
F=((a_1,b_1),(a_2,b_2)),\qquad a_1b_2-a_2b_1=1,
\]
write
\[
A=a_1+a_2,\quad B=b_1+b_2,\quad D=AB.
\]
Then \(\gcd(A,B)=1\). In global product coordinates \(x,y\), the continuous split point
of the Sladkey branch is
\[
(x_*(n),y_*(n))
 =\left(B\sqrt{\frac nD},\ A\sqrt{\frac nD}\right),
\]
and its tangent line to \(xy=n\) is
\[
\boxed{Ax+By=2\sqrt{Dn}.}
\tag{0.1}
\]
Indeed \(Ax_*+By_*=2\sqrt{Dn}\), \(x_*y_*=n\), and the line is the tangent because its
normal is \((y_*,x_*)\), up to a positive scalar.

The branch polygon is cut out, among other conditions, by upper bounds on \(u+v\). Since
the affine Farey chart satisfies
\[
t+s=(a_1+a_2)x+(b_1+b_2)y=Ax+By,
\]
these are precisely bounds on the tangent-normal coordinate \(Ax+By\).

## 1. A unimodular normal form

Choose integers \(r,s\) with
\[
Ar+Bs=1,
\]
and put
\[
v=(B,-A),\qquad w=(r,s).
\]
The matrix with columns \(v,w\) has determinant \(Bs+Ar=1\). Thus every lattice point
\((x,y)\in\mathbb Z^2\) has a unique representation
\[
x=Bk+r\ell,\qquad y=-Ak+s\ell,\qquad k,\ell\in\mathbb Z,
\tag{1.1}
\]
and
\[
\ell=Ax+By.
\]
Set \(C=Bs-Ar\). Since \(Ar+Bs=1\),
\[
C^2+4Drs=(Bs-Ar)^2+4ABrs=(Bs+Ar)^2=1.
\]
A direct expansion then gives the exact identity
\[
\boxed{4Dxy=\ell^2-(2Dk-C\ell)^2.}
\tag{1.2}
\]
This is the key normal form: on each integer tangent-normal layer \(\ell\), the product is
a concave quadratic in the single integer \(k\), with leading coefficient \(-D\).

No approximation, asymptotic formula, or factoring is involved in (1.2).

## 2. Exact count for a tangent cap

For \(n_0<n_1\), define the positive-lattice tangent cap
\[
\mathcal C_F(n_0,n_1)
=\{(x,y)\in\mathbb Z_{>0}^2:
       n_0<xy,\quad Ax+By\le 2\sqrt{Dn_1}\}.
\tag{2.1}
\]
The upper tangent inequality already implies \(xy\le n_1\), by (1.2), or by
\((Ax+By)^2\ge4Dxy\). Also \(xy>n_0\) implies
\[
\ell=Ax+By\ge2\sqrt{Dxy}>2\sqrt{Dn_0}.
\]
Consequently the integer layer variable lies in
\[
2\sqrt{Dn_0}<\ell\le2\sqrt{Dn_1}.
\tag{2.2}
\]
There are at most
\[
1+2\sqrt D(\sqrt{n_1}-\sqrt{n_0})
=1+\frac{2\sqrt D\,(n_1-n_0)}{\sqrt{n_1}+\sqrt{n_0}}
\tag{2.3}
\]
such layers.

For a fixed \(\ell\), (1.2) says that \(xy>n_0\) exactly when
\[
|2Dk-C\ell|<\sqrt{\ell^2-4Dn_0}.
\tag{2.4}
\]
The admissible \(k\)'s lie in an interval of length
\(\sqrt{\ell^2-4Dn_0}/D\). Since
\[
\ell\le2\sqrt{Dn_1},
\qquad
\ell^2-4Dn_0\le4D(n_1-n_0),
\]
there are at most
\[
1+2\sqrt{\frac{n_1-n_0}{D}}
\tag{2.5}
\]
integers \(k\) on that layer.

Combining (2.3) and (2.5) proves the unconditional bound
\[
\boxed{
\#\mathcal C_F(n_0,n_1)
\le
\left(1+\frac{2\sqrt D\,\Delta}{\sqrt{n_1}+\sqrt{n_0}}\right)
\left(1+2\sqrt{\frac{\Delta}{D}}\right),
\quad \Delta=n_1-n_0.
}
\tag{2.6}
\]
The proof is an exact enumeration algorithm: loop over the \(\ell\)-layers in (2.2), then
over the \(k\)-interval in (2.4). Each enumerated pair has its product computed from (1.2).

### Slightly enlarged tangent caps

The actual branch-polygon cut is an integer intercept, so it is useful to allow
\[
Ax+By\le2\sqrt{Dn_1}+\kappa,\qquad \kappa\ge0.
\]
Then the number of \(\ell\)-layers is at most
\[
2+\kappa+\frac{2\sqrt D\,\Delta}{\sqrt{n_1}+\sqrt{n_0}},
\]
and on each layer
\[
\frac{\sqrt{\ell^2-4Dn_0}}{D}
\le
2\sqrt{\frac{\Delta}{D}}
+\frac{2\sqrt{\kappa}\,n_1^{1/4}}{D^{3/4}}
+\frac{\kappa}{D}.
\]
Thus the same estimate holds with the second factor enlarged by
\[
1+2\sqrt{\frac{\Delta}{D}}
+\frac{2\sqrt{\kappa}\,n_1^{1/4}}{D^{3/4}}
+\frac{\kappa}{D}.
\tag{2.7}
\]
This absorbs a fixed rounding error in the tangent intercept.

## 3. The root-family calculation gives exactly \(N^{3/10}\)

For the root family
\[
F_a=((a+1,1),(a,1)),
\]
we have
\[
A=2a+1,\quad B=2,\quad D=4a+2.
\]
A particularly convenient Bezout choice is \(r=1,s=-a\). Hence
\[
x=2k+\ell,\qquad y=-(2a+1)k-a\ell,
\]
and
\[
\boxed{
4(4a+2)xy
=\ell^2-\bigl(2(4a+2)k+(4a+1)\ell\bigr)^2.
}
\tag{3.1}
\]
So the cap can be enumerated using only integer square roots and short intervals.

Take
\[
H=\lfloor N^{2/5}\rfloor,\quad
n_0=N-H,\quad n_1=N+H+1,\quad
P=\left\lceil\frac N{H^2}\right\rceil.
\]
For sufficiently large \(N\),
\[
\Delta=n_1-n_0=2H+1\le3N^{2/5},\quad
P\le5N^{1/5},\quad n_0\ge N/2.
\]
For every root \(1\le a\le P\), \(D=4a+2\le22N^{1/5}\). Therefore the number of
\(\ell\)-layers in (2.2) is bounded by an absolute constant:
\[
1+\frac{2\sqrt D\,\Delta}{\sqrt{n_1}+\sqrt{n_0}}=O(1).
\]
For the exact cap, (2.5) gives
\[
O\!\left(1+\frac{N^{1/5}}{\sqrt a}\right)
\]
possible \(k\)'s per layer. For the branch polygon we allow the fixed intercept error
\(\kappa=1\). Formula (2.7), with \(D=4a+2\), then gives
\[
O\!\left(1+\frac{N^{1/5}}{\sqrt a}
              +\frac{N^{1/4}}{a^{3/4}}\right)
\]
possible \(k\)'s per layer. The number of layers is \(O(1)\), so
\[
\begin{aligned}
\sum_{a\le P}\#\mathcal C_{F_a,1}(n_0,n_1)
&\ll \sum_{a\le P}
 \left(1+\frac{N^{1/5}}{\sqrt a}
          +\frac{N^{1/4}}{a^{3/4}}\right)\\
&\ll P+N^{1/5}\sqrt P+N^{1/4}P^{1/4}\\
&=\boxed{O(N^{3/10})}.
\end{aligned}
\tag{3.2}
\]
This is not the generic \(O(\Delta)\) correction-window count. It is a much smaller
enumeration bound for the part of the window lying in one slightly enlarged tangent cap
per low root.

## 4. Why this cap is the branch-polygon correction

In node-local coordinates, \(t=u+c_1\), \(s=v+c_2\), and
\[
t+s=Ax+By.
\]
The two components of branchPoly in Paired/GeneralWeightPartition.lean satisfy,
respectively,
\[
u+v\le u_4+v_4,
\qquad
u+v\le u_4+1+v_5.
\]
Thus their points satisfy
\[
Ax+By\le C_F(n):=
c_1+c_2+\max(u_4+v_4,\ u_4+1+v_5).
\tag{4.1}
\]
The existing branch theorem also supplies hPolyLeft and hPolyRight: every point in
these two polygon pieces is already below the product cutoff \(xy\le n\).

For a correction supported in \(n_0<xy\le n_1\), the part of the \(n_1\)-branch polygon
that survives after subtraction of the \(n_0\)-region is therefore contained in
\[
\{x,y>0:n_0<xy,\quad Ax+By\le C_F(n_1)\}.
\tag{4.2}
\]
If one proves the fixed-intercept estimate
\[
C_F(n_1)\le2\sqrt{Dn_1}+O(1),
\tag{4.3}
\]
then (2.7) applies directly. This turns that entire clipped polygon contribution into
an explicit finite list of at most \(O(N^{3/10})\) product pairs over the low root family.
Any weight depending only on \(xy\), including the compact spline defect \(E(N-xy)\),
can be evaluated on those pairs without factoring the products.

### Root split: a concrete proof of (4.3)

For a general Farey pair write \(p=a_1b_1\), \(q=a_2b_2\), \(K=a_1b_2+a_2b_1\).
The exact split formula is
\[
t_*=(K+2p)\sqrt{n/D},\qquad
t_*^2-4pn=n/D.
\]
The lower product-boundary root in the \(s\)-coordinate is
\[
s_-(t)=\frac{Kt-\sqrt{t^2-4pn}}{2p}.
\]
At \(t=t_*\),
\[
t_*+s_-(t_*)=2\sqrt{Dn},\qquad
\frac{d}{dt}\bigl(t+s_-(t)\bigr)\bigg|_{t=t_*}=0,
\]
and direct differentiation gives
\[
\frac{d^2}{dt^2}\bigl(t+s_-(t)\bigr)
=\frac{2n}{(t^2-4pn)^{3/2}}.
\tag{4.4}
\]
The actual integer split uses \(t_0=\lfloor t_*\rfloor\) and the adjacent value
\(t_0+1\). If \(D^3\le n/256\), then throughout
\([t_*-1,t_*+1]\) the discriminant remains at least \(n/(2D)\); hence (4.4) is at
most \(2^{5/2}D^{3/2}/\sqrt n\). Taylor's theorem, together with
\(|t-t_*|\le1\), gives
\[
t+s_-(t)\le2\sqrt{Dn}+2^{3/2}\frac{D^{3/2}}{\sqrt n}
<2\sqrt{Dn}+1.
\]
Taking floors in the two Vfloor values can only lower the intercept. Thus
\[
C_F(n)\le\lfloor2\sqrt{Dn}\rfloor+1
\]
under this size condition.

For \(F_a\) with \(a\le P\), \(D=4a+2=O(N^{1/5})\), so \(D^3\le n/256\) for
all sufficiently large \(N\). This supplies (4.3) for the low-root branch polygons.
The finite range below that absolute threshold can be absorbed into the implied constant.

## 5. What this closes, and what remains

**Closed unconditionally:** the unimodular normal form (1.2) and the cap count (2.6).
For the root family, one cap per root costs \(O(N^{3/10})\) in total. The root-specific
tangent-intercept estimate (4.3) follows from the exact u4Raw/Vfloor formulas once
the stated discriminant-size condition is established.

**Not yet closed:** the correction on a paired recursive state is not automatically
contained in its one branch polygon. The exact nodeWeightSum_branch partition also has
two child regions; common-branch pairs recurse into those children, while one-sided
branch/leaf mismatches require clipping the child pieces against the leaf-side rectangle.
The tangent-cap evaluator handles the branch-polygon part of that mismatch. The remaining
tasks are:

1. prove that the child/leaf overlap and the rectangle symmetric-difference strips are
   either terminal-width slices or a bounded number of tangent caps of the same form;
2. bound the total cap budget over the actual mismatch frontier, not merely one cap per root;
3. keep the same product pairs from being charged twice when a point lies on a shared
   polygon/child boundary (the existing disjoint branchPoly + child partition gives the
   required half-open convention).

A useful sufficient frontier estimate for the enlarged-cap cost is obtained by summing
\[
1+\frac{\Delta^{1/2}}{\sqrt D}
+\frac{N^{1/4}}{D^{3/4}}
+\frac{\sqrt D\,\Delta}{\sqrt N}
+\frac{\Delta^{3/2}}{\sqrt N}
+\frac{\Delta}{N^{1/4}D^{1/4}}
\tag{5.1}
\]
over mismatch Farey nodes. The final term is the cross-term between the layer count and
the fixed-intercept rounding contribution in (2.7); it should not be dropped. At
\(\Delta=N^{2/5}\), proving that the six sums are
\(O(N^{3/10+o(1)})\) would give the desired correction budget. The root-family
calculation (3.2) verifies this budget at the initial frontier.

### 5.2 Charging a whole mismatch frontier by the existing spine injection

The six-term budget in (5.1) can be summed explicitly if the mismatch nodes are charged
to fallback leaves of one endpoint tree.

Assume a finite mismatch set \(\mathcal M\) has the following properties:

1. Each \(F\in\mathcal M\) is the Farey node of a fallback leaf in a single endpoint
   recursion tree, and these leaves form a prefix-antichain.
2. \(m(F)=\min(p(F),q(F))\le P\).
3. The spine survival theorem applies at each such leaf, so
   \(D(F)\le(62/100)t\), where \(N=t^3\).
4. Each mismatch node contributes at most a fixed number of enlarged tangent caps, with
   a fixed intercept excess \(\kappa=O(1)\).

The existing spine-index injectivity and product identities then inject the mismatch set,
up to the left/right slot, into
\[
\{(a,b)\in\mathbb N^2:1\le a\le b,\ ab\le P\}\times\{\mathrm L,\mathrm R\}.
\tag{5.2}
\]
In particular, for every \(0\le\alpha<1\),
\[
\sum_{F\in\mathcal M}m(F)^{-\alpha}
\le
2\sum_{ab\le P}(ab)^{-\alpha}.
\tag{5.3}
\]
The elementary divisor-pair estimates needed here are
\[
\begin{aligned}
\sum_{ab\le P}1&\ll P\log(2P),\\
\sum_{ab\le P}(ab)^{-1/2}&\ll P^{1/2}\log(2P),\\
\sum_{ab\le P}(ab)^{-3/4}&\ll P^{1/4}\log(2P),\\
\sum_{ab\le P}(ab)^{-1/4}&\ll P^{3/4}\log(2P).
\end{aligned}
\tag{5.4}
\]
For example, the exponent \(\alpha=3/4\) follows from
\[
\sum_{a\le P}a^{-3/4}
\sum_{b\le P/a}b^{-3/4}
\ll P^{1/4}\sum_{a\le P}a^{-1}
\ll P^{1/4}\log(2P),
\]
and the other estimates are identical.

Since \(D(F)\ge m(F)\) and \(D(F)\le0.62N^{1/3}\), the sum over \(\mathcal M\) of the
six terms in (5.1) is bounded by
\[
\begin{aligned}
&\#\mathcal M
+\Delta^{1/2}\sum_{\mathcal M}m(F)^{-1/2}
+N^{1/4}\sum_{\mathcal M}m(F)^{-3/4}\\
&\quad+
\frac{\Delta\sqrt{0.62N^{1/3}}}{\sqrt N}\#\mathcal M
+\frac{\Delta^{3/2}}{\sqrt N}\#\mathcal M
+\frac{\Delta}{N^{1/4}}\sum_{\mathcal M}m(F)^{-1/4}.
\end{aligned}
\tag{5.5}
\]
At \(P\asymp N^{1/5}\), \(\Delta\asymp N^{2/5}\), equations (5.3)--(5.4) give
\[
\boxed{
\sum_{F\in\mathcal M}
\text{(enlarged-cap enumeration cost at \(F\))}
\ll N^{3/10}\log N.
}
\tag{5.6}
\]
Term-by-term, the six exponents are at most
\[
\frac15,\quad
\frac15+\frac1{10},\quad
\frac14+\frac1{20},\quad
\frac1{15}+\frac15,\quad
\frac1{10}+\frac15,\quad
\frac3{20}+\frac3{20},
\]
so none exceeds \(3/10\). This is the desired aggregate cap budget, conditional only on the
four mismatch-frontier hypotheses above.

#### A uniform \(O(1)\) tangent-intercept error at certified fallback nodes

The root-specific \(D^3\le n/256\) estimate in §4 is stronger than necessary. Assume
only
\[
D\le0.62\,n^{1/3},
\]
as supplied at a certified fallback endpoint by the existing spine-survival theorem. Put
\[
a=K+2p,\qquad A=\sqrt{n/D},\qquad t_*=aA,\qquad
f(t)=t+\frac{Kt-\sqrt{t^2-4pn}}{2p}.
\]
The Farey discriminant identity gives \(a^2=4pD+1\), hence
\(t_*^2-4pn=A^2\) and \(f(t_*)=2\sqrt{Dn}\). For any \(t\) with
\(B=\sqrt{t^2-4pn}\) real, direct rationalization gives the exact identity
\[
f(t)-f(t_*)
=(t-t_*)^2\left(
\frac{a(2t_*+t-t_*)}{2p(A+B)^2}
-\frac1{2p(A+B)}
\right).
\tag{5.7}
\]
In particular, if \(|t-t_*|\le1\), then
\[
f(t)-2\sqrt{Dn}
\le\frac{a(2t_*+1)}{2pA^2}
=\frac{4D^{3/2}}{\sqrt n}
 +\frac{\sqrt{D/n}}p
 +\frac{aD}{2pn}.
\tag{5.8}
\]
Here \(p\ge1\), \(a=K+2p\le2D\), and
\[
\frac{D^{3/2}}{\sqrt n}\le0.62^{3/2}<0.489.
\]
The last two terms in (5.8) tend to zero uniformly under \(D\le0.62n^{1/3}\).
Thus, for all sufficiently large \(n\),
\[
f(t)\le2\sqrt{Dn}+2
\qquad(|t-t_*|\le1).
\tag{5.9}
\]
The actual branch polygon uses the two adjacent integer arguments
\(t_0=\lfloor t_*\rfloor\) and \(t_0+1\). Provided their two discriminants are
nonnegative, the corresponding floor-linear-square-root values are no larger than
\(f(t_0)\) and \(f(t_0+1)\), respectively. Therefore its tangent-normal intercept obeys
\[
C_F(n)\le2\sqrt{Dn}+2.
\tag{5.10}
\]

The square-root reality condition is already the content of the existing
\`OffInv\` hypothesis used in \`WeightedTangentGeometry.lean\`: its first field is
\[
4pn<(c_1+1)^2.
\]
For a genuine branch, \(u_4>0\), so the two arguments are
\(t_0=c_1+u_4\ge c_1+1\) and \(t_0+1\). Their discriminants
\(t^2-4pn\) are therefore strictly positive. The geometric proof
\`weightedBranchCover_of_shifted_tangent\` already takes \`OffInv\` as an input, and the
actual branch split theorem supplies \(u_4\), \(v_4\), and \(v_5\). Thus the needed bridge
is to carry the existing \`OffInv\` field through the paired mismatch state; no new analytic
hypothesis or smaller-product orientation is needed for (5.10).

**Important:** (5.6) does not yet prove that the *entire* one-sided branch/leaf mismatch is
contained in these caps. It budgets the caps once that geometric containment is established.
The child-region overlap and rectangle-difference pieces still need their terminal-slice
or cap representation.

### 5.3 Sum a whole tangent layer by moments (do not enumerate its points)

The cardinality estimate above is deliberately conservative. For the actual correction
weight, every fixed-\(\ell\) layer can be summed in one polynomial-moment call.

Recall
\[
x=Bk+r\ell,\qquad y=-Ak+s\ell,\qquad
4Dxy=\ell^2-(2Dk-C\ell)^2.
\]
For fixed integer \(\ell\), \(xy\) is a quadratic polynomial in \(k\). The condition
\(n_0<xy\le n_1\) is therefore a central open interval in \(k\), with at most one
additional central interval removed when \(\ell>2\sqrt{Dn_1}\). Its solution is a union of
at most two integer intervals. Positivity \(x,y\ge1\), a rectangle clip, and every
half-space defining a branch/child polygon become linear inequalities in \(k\), so they
only shorten those intervals; they cannot split an interval further.

If \(P(z)\) has degree \(d\), then \(P(xy)\) on a fixed layer is a polynomial in \(k\) of
degree at most \(2d\). On every admissible interval \([L,U]\),
\[
\sum_{k=L}^{U}P(x(k)y(k))
=\sum_{j=0}^{2d}\gamma_j
 \left(S_j(U)-S_j(L-1)\right),
\qquad S_j(X)=\sum_{1\le k\le X}k^j,
\tag{5.11}
\]
after expanding \(P(x(k)y(k))=\sum_{j\le2d}\gamma_jk^j\). Thus a fixed-\(\ell\) layer
costs \(\operatorname{poly}(d)\) rational operations, independent of the number of
lattice points on it. A spline with a fixed number of polynomial pieces is handled by
splitting the product band at its fixed number of knots; this only multiplies the number
of intervals by a constant.

Now assume the mismatch nodes satisfy the first three hypotheses of §5.2, with the
mismatch set partitioned into at most two prefix-antichains (one for each endpoint tree).
The spine injection gives
\[
|\mathcal M|\ll P\log(2P).
\]
Each enlarged cap has at most
\[
O\!\left(1+\frac{\sqrt D\,\Delta}{\sqrt N}\right)
\]
integer \(\ell\)-layers, because its intercept excess is \(O(1)\) and
\(n_0,n_1\asymp N\). Using \(D\le0.62N^{1/3}\),
\[
\begin{aligned}
\sum_{F\in\mathcal M}\#\{\text{\(\ell\)-layers at \(F\)}\}
&\ll P\log(2P)
 +\frac{\Delta N^{1/6}}{\sqrt N}P\log(2P)\\
&\ll N^{1/5}\log N+
 N^{-1/10}N^{1/6}N^{1/5}\log N\\
&=\boxed{O(N^{4/15}\log N)}.
\end{aligned}
\tag{5.12}
\]
Consequently, **provided the entire one-sided mismatch at each node is contained in a
fixed number of these enlarged tangent caps or terminal-width slices**, its polynomial
product-weight contribution can be evaluated in
\[
\boxed{O(N^{4/15}\operatorname{polylog}N)}
\tag{5.13}
\]
arithmetic operations. Terminal-width slices can be handled by the same fixed-coordinate
quadratic-moment argument from the three-direction note.

This is a stronger algorithmic statement than enumerating all cap points: the \(N^{3/10}\)
bound in (5.6) controls cardinality and therefore approximation error, while exact
polynomial moment evaluation only pays for the number of tangent layers, giving \(N^{4/15}\)
up to logarithms.

The unresolved geometric lemma is now very specific:

> For a one-sided branch/leaf mismatch, prove that the difference of the two source regions
> is a disjoint union of \(O(1)\) enlarged tangent caps and \(O(\delta_F)\) fixed-coordinate
> slices, with \(\delta_F\) bounded by the paired boundary displacement. The cap part is
> charged by (5.12); the slice part must have aggregate projection count at most
> \(N^{4/15+o(1)}\).

The exact paired-node identity in NodeRegion.lean already reduces the mismatch to a product
band in the common chart plus the symmetric differences of the two chart rectangles. What
remains is to show that the common-chart band is covered by the branch cap(s) and that the
rectangle symmetric differences have the stated slice displacement. No claim of a complete
\(4/15\) correction theorem is made until those two containments are proved.

## 6. Lean implementation target

The clean formalization unit is a new file such as
Paired/TangentCap.lean, imported after FareyChart.lean:

1. prove Nat.Coprime A B from the Farey determinant;
2. define a Bezout pair r,s and the unimodular map
   \((k,\ell)\mapsto(Bk+r\ell,-Ak+s\ell)\);
3. prove (1.2) with ring after the Bezout identity;
4. prove the finite Finset layer and k-interval cardinality bounds;
5. add the root specialization A=2a+1,B=2,D=4a+2.

This module can be built independently of the Sladkey recursion. The later bridge theorem
should state (4.2) as a subset of the cap; it should not modify nodeWeightSum_branch.
