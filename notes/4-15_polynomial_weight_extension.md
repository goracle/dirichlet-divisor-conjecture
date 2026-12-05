# Polynomial-weight extension of the paired Sladkey recursion

## Status

This note isolates a concrete way to adapt the existing weighted Farey recursion to the compact-bump local correction. The exact branch/strip geometry is already present in the repository. The key observation is that this geometry is independent of the weight: the current six-moment formulas are just the degree-two case of a general polynomial-moment evaluator.

The algebraic extension below is exact. The uniform Gevrey approximation and the global paired-tree cost remain open, so this is not yet an end-to-end \(N^{4/15+o(1)}\) theorem.

## 1. The geometry is weight-independent

For a node \(N\), write
\[
H_N(u,v)=q(u+c_1)^2-K(u+c_1)(v+c_2)+p(v+c_2)^2.
\]
For any function \(F:\mathbb Z\to\mathbb R\), define
\[
\mathcal W_F(N)=
\sum_{\substack{1\le u\le w,\ 1\le v\le h\\H_N(u,v)\le n}}
F(H_N(u,v)).
\]
The current evaluator uses \(F(z)=n+1-z\).

The determinant-one identities in WeightedAlgebra.lean give
\[
H_N(u,v)=X_N(u,v)Y_N(u,v),
\]
and the two child substitutions preserve both coordinates, hence preserve \(H\):
\[
H_{N_L}(u,v)=H_N(u,v+v_6-u),
\qquad
H_{N_R}(u,v)=H_N(u+u_7-v,v),
\]
on their natural ranges.

The branch-cover theorem in WeightedTangentGeometry.lean partitions the parent point set into the middle polygon and the two child point sets. Its hypotheses concern the node geometry, floor cutoffs, and branch spines. They do not depend on the affine formula \(n+1-H\); that formula is used only to sum the weight after the set partition has been established.

Therefore the same set partition gives, for every \(F\),
\[
\boxed{
\mathcal W_F(N)=
\sum_{(u,v)\in\mathcal P_N}F(H_N(u,v))
+\mathcal W_F(N_L)+\mathcal W_F(N_R),
}
\tag{1.1}
\]
where \(\mathcal P_N\) is the exact middle polygon from the existing branch-cover theorem.

The exact row/column strip partitions and terminal/fallback floor descriptions lift in the same way: they are finite-set partitions, and the strip/child coordinate maps preserve \(H\).

**Consequence:** no new geometric recursion is needed for a product-only correction weight. What is missing is an efficient evaluator for the polygon and terminal sums.

## 2. Exact polynomial weights by generalized moments

Let \(P\in\mathbb Q[z]\) have degree at most \(d\). Since \(H_N(u,v)\) is quadratic, \(P(H_N(u,v))\) is a bivariate polynomial of total degree at most \(2d\):
\[
P(H_N(u,v))=\sum_{i+j\le2d}c_{ij}u^iv^j.
\]
It suffices to evaluate mixed power sums over the middle polygon and terminal rows/columns.

### 2.1 Triangle moments

For \(L,a,b\ge0\), define
\[
T_{a,b}(L;\delta)=
\sum_{\substack{r,s\ge1\\r+s\le L+1}}(r+\delta)^as^b.
\]
Let \(S_b(q)=\sum_{s=1}^q s^b\), the Faulhaber polynomial with \(S_b(0)=0\). Then
\[
T_{a,b}(L;\delta)
=\sum_{r=1}^{L}(r+\delta)^aS_b(L+1-r).
\tag{2.1}
\]
The summand is a polynomial in \(r\) of degree at most \(a+b+1\). A second Faulhaber evaluation therefore expresses (2.1) exactly as a rational polynomial in \(L,\delta\).

The middle polygon used by polygonNMoments is a fixed signed combination of translated triangles. Its moments of every bidegree are obtained by applying (2.1) to those same triangles. There are \(O(d^2)\) moments with \(i+j\le2d\); each is computable using polynomially many rational operations in \(d\).

### 2.2 Terminal columns and rows

For fixed \(u\), \(v\mapsto H_N(u,v)\) is quadratic. Hence \(v\mapsto P(H_N(u,v))\) has degree at most \(2d\). If the exact floor cutoff in that column is \(V_N(u)\), then
\[
\sum_{v=1}^{V_N(u)}P(H_N(u,v))
\]
is evaluated exactly by expanding in powers of \(v\) and applying Faulhaber sums through degree \(2d\). This costs \(\operatorname{poly}(d)\) arithmetic operations per column. The same holds for rows.

Thus the existing smaller-axis fallback remains a smaller-axis fallback: its per-column constant arithmetic cost becomes \(\operatorname{poly}(d)\), rather than a scan over the full rectangle.

### 2.3 Exact polynomial-weight theorem

**Theorem 2.1.** Fix \(d\ge0\). At every node satisfying the existing weighted branch/strip hypotheses, a polynomial weight \(P(H)\), \(\deg P\le d\), can be evaluated exactly with:

- \(\operatorname{poly}(d)\) arithmetic operations for each branch polygon;
- \(\operatorname{poly}(d)\) arithmetic operations per terminal row or column;
- exactly the same recursive children, strips, and floor cutoffs as the affine evaluator.

No branch decision or geometric hypothesis changes. For rational coefficients and integer node parameters, the formulas are exact over \(\mathbb Q\).

## 3. The compact-bump correction is a product-only weight

The compact-bump correction is
\[
c_{s,L}(k)=(\bar x-k)_+
-\int_{-1}^1\eta(u)\big((s+Lu)^2-k\big)_+\,du,
\]
where
\[
\bar x=s^2+L^2\etaVar,\qquad
x_-=(s-L)^2,\quad x_+=(s+L)^2.
\]
It vanishes outside \((x_-,x_+)\). Its sum is exactly
\[
\mathcal C_{N,H}
=\sum_{x_ -<xy<x_+}d(xy)c_{s,L}(xy)
=\sum_{\substack{x,y\ge1\\x_-<xy<x_+}}c_{s,L}(xy).
\tag{3.1}
\]
Thus the local correction is a function of the node product \(H_N(u,v)\), exactly the setting of Theorem 2.1.

There is one nonsmooth point: \(c_{s,L}\) has a derivative jump at \(k=\bar x\), because of \((\bar x-k)_+\). A single globally analytic approximation on the full support is therefore not justified. Split the support into
\[
[x_-,\bar x]\quad\text{and}\quad[\bar x,x_+].
\tag{3.2}
\]
On each side the positive-part term is affine or zero; the remaining term is a tail integral of the pushforward of the Gevrey bump under \(u\mapsto(s+Lu)^2\).

## 4. The remaining approximation lemma

Normalize by \(z=(k-N)/H\), where \(H=4\sqrt N\,L\). In the target regime \(H=N^{2/5}\), \(s\asymp\sqrt N\), \(L/s=O(N^{-1/5})\). The normalized map
\[
u\longmapsto\frac{(s+Lu)^2-N}{H}
\]
has derivative bounded above and below by positive absolute constants for sufficiently large \(N\).

The bump \(\eta(u)=C_\eta\exp(-1/(1-u^2))\) on \(|u|<1\), extended by zero, is Gevrey of order two: for absolute \(A,B>0\),
\[
\|\eta^{(r)}\|_\infty\le A B^r(r!)^2.
\tag{4.1}
\]
Its flat endpoint vanishing should absorb the algebraic factors from the change of variables. This motivates the following precise target.

**Approximation Lemma 4.1 (uniform piecewise Gevrey approximation; open).** There are absolute \(A_0,A_1>0\), independent of \(N\), such that on each normalized half-window in (3.2), the correction profile has a polynomial \(P_D^\pm(z)\) of degree at most \(D\), with rational coefficients of bit length \(O(D+\log N)\), for which
\[
\sup_z|c_{s,L}(N+Hz)-P_D^\pm(z)|
\le A_0e^{-A_1\sqrt D}.
\tag{4.2}
\]
Then \(D=C(\log N)^2\), with sufficiently large absolute \(C\), gives error \(O(N^{-B})\) for any fixed \(B\).

The uniform Gevrey bounds after the \(N\)-dependent change of variables, the one-sided endpoint extensions, and the rational coefficient bit bound in (4.2) still need a complete proof. Equation (4.2) is a target lemma, not an established result.

### 4.1 Error propagation

The number of positive product pairs with \(xy\le2N\) obeys
\[
\#\{(x,y)\in\mathbb Z_{>0}^2:xy\le2N\}
=\sum_{x\le2N}\left\lfloor\frac{2N}{x}\right\rfloor
\le2N(1+\log(2N)).
\]
A uniform correction-weight approximation error \(\varepsilon\) therefore contributes at most
\[
2N(1+\log(2N))\varepsilon
\tag{4.3}
\]
to the full correction. Taking \(\varepsilon\le N^{-6}\) makes this \(O(N^{-5}\log N)\), safely below a fixed rounding margin for large \(N\).

With \(D=O((\log N)^2)\), Theorem 2.1 incurs only a polylogarithmic arithmetic overhead.

## 5. What this closes

The exact polynomial-weight extension means that the compact-bump correction does not require a new Farey recursion. Once Approximation Lemma 4.1 is proved, the correction can be evaluated by the existing branch/strip/fallback geometry using polynomial moments, with only polylogarithmic overhead per existing affine-weight work unit.

In particular, the conditional prefix-antichain fallback estimate in §7.2 of 4-15_proof_ledger.md can then be reused with a polylogarithmic factor, provided the actual paired frontier satisfies its hypotheses.

This does **not** yet close the end-to-end exponent. Still required:

1. prove the paired correction traversal covers (3.1) exactly, with no gaps or multiplicity;
2. establish the fallback prefix-antichain and \(m(F)\le N/H^2\) cutoff for the actual traversal;
3. charge branch, strip, root, and cut-subtree work within \(N^{4/15+o(1)}\);
4. implement the high-side oracle at polylogarithmic bit cost per retained dual index;
5. combine all approximation and analytic errors below the rounding margin.

The immediate next mathematical target is Approximation Lemma 4.1, followed by the paired-frontier coverage theorem.
