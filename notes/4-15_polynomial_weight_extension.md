# Polynomial-weight extension of the paired Sladkey recursion

## Status

This note adapts the existing weighted Farey recursion to the compact-bump local correction. The exact branch/strip geometry is independent of the weight: the current six-moment formulas are just the degree-two case of a general polynomial-moment evaluator.

The algebraic extension and piecewise Gevrey approximation are proved below at the level of existence and coefficient bit size. Section 4.4 gives a concrete polylogarithmic coefficient-construction route; its certified implementation remains to be checked against the repository's quadrature machinery. The global paired-tree cost is still open. This is not yet an end-to-end \(N^{4/15+o(1)}\) theorem.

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
=\sum_{x_-<xy<x_+}d(xy)c_{s,L}(xy)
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

## 4. Uniform piecewise Gevrey approximation

Use an integer window width
\[
H=\lfloor N^{2/5}\rfloor,\qquad H\asymp N^{2/5},
\]
and the parameter choice
\[
L=\frac{H}{4\sqrt N},\qquad
s^2=N-L^2\sigma,\qquad \sigma=\etaVar\in(0,1).
\]
Taking \(H\) integer is useful: the rational polynomial in \(z=(k-N)/H\) then becomes a rational polynomial in the integer product \(k\), as required by Theorem 2.1. Rounding \(N^{2/5}\) to an integer does not change any exponent.
Set
\[
Z(u)=\frac{(s+Lu)^2-N}{H}.
\]
Then
\[
Z'(u)=\frac{s+Lu}{2\sqrt N}.
\]
Since \(s/\sqrt N=1+O(H^2/N^2)\) and \(L/\sqrt N=H/(4N)\), for all sufficiently large \(N\),
\[
\frac13\le Z'(u)\le\frac23\qquad(-1\le u\le1).
\tag{4.1}
\]
The normalized support endpoints satisfy
\[
Z(\pm1)=\pm\frac12+O(H/N),
\]
and the normalized centre \(\bar z=(\bar x-N)/H\) is \(O(H/N)\). Thus the two half-intervals in (3.2), after normalization, have lengths bounded above and below by positive absolute constants.

Let \(U=Z^{-1}\). The inverse is explicit:
\[
U(z)=\frac{\sqrt{N+Hz}-s}{L}.
\]
On a fixed complex neighbourhood of the normalized support, \(N+Hz\) stays away from zero. Differentiating this expression shows that
\[
\sup_z|U^{(r)}(z)|\le C^r r!
\tag{4.2}
\]
with an absolute \(C\), uniformly in \(N\) and \(0\le\sigma\le1\).

### 4.1 Gevrey bound for the pushforward density

The bump
\[
\eta(u)=C_\eta\exp\!\left(-\frac1{1-u^2}\right)
\quad(|u|<1),
\]
extended by zero, satisfies
\[
\|\eta^{(r)}\|_\infty\le A B^r(r!)^2
\tag{4.3}
\]
for absolute \(A,B\).

One direct proof uses Cauchy's estimate. If \(\delta=1-|u|\), a complex disk of radius \(c\delta\) around \(u\) has
\(\Re(1/(1-z^2))\ge c'/\delta\). Hence
\[
|\eta^{(r)}(u)|
\le C r!(C/\delta)^r e^{-c'/\delta}.
\]
Optimizing over \(\delta>0\), and using \(r^r\le e^r r!\), gives (4.3). The extension is flat at \(u=\pm1\), so the same bound holds there.

The density of the pushforward of \(\eta(u)\,du\) under \(Z\) is
\[
\rho(z)=\frac{\eta(U(z))}{Z'(U(z))}
\]
on the normalized support, and zero outside. Gevrey classes are stable under composition with uniformly analytic maps and multiplication by uniformly analytic functions. This follows from the Faà di Bruno formula, (4.2), and (4.3). Therefore
\[
\|\rho^{(r)}\|_\infty\le A_1B_1^r(r!)^2
\tag{4.4}
\]
with constants independent of \(N,\sigma\). Flatness of \(\eta\) at \(\pm1\) makes the zero extension of \(\rho\) Gevrey at the support endpoints as well.

Now define the normalized correction
\[
C(z)=\frac{c_{s,L}(N+Hz)}{H}.
\]
The pushforward formula gives
\[
C(z)=(\bar z-z)_+
-\int_z^{z_+}(w-z)\rho(w)\,dw.
\]
Away from \(z=\bar z\),
\[
C''(z)=-\rho(z).
\]
Thus on each of the two closed half-intervals separated by \(\bar z\), \(C\) is a twice-antiderivative of a uniformly Gevrey-two function, plus an affine function. It follows from (4.4) that
\[
\|C^{(r)}\|_\infty\le A_2B_2^r(r!)^2
\tag{4.5}
\]
on each half-interval, with absolute constants.

### 4.2 Chebyshev approximation

Map either half-interval affinely to \([-1,1]\), and call the resulting function \(f\). The affine maps have uniformly bounded derivatives because the half-interval lengths are bounded above and below. Hence (4.5) holds for \(f\) with uniform constants.

The function \(g(\theta)=f(\cos\theta)\) is an even, \(2\pi\)-periodic Gevrey-two function. Its Fourier/Chebyshev coefficients \(a_j\) satisfy
\[
|a_j|\le A_3e^{-c\sqrt j}.
\tag{4.6}
\]
Indeed, integrating the Fourier coefficient by parts \(r\) times gives
\[
|a_j|\le A_2B_2^r(r!)^2j^{-r}.
\]
Taking \(r\) to be a sufficiently small constant multiple of \(\sqrt j\) proves (4.6). Consequently the degree-\(D\) Chebyshev truncation has uniform error
\[
\left\|f-\sum_{j=0}^Da_jT_j\right\|_\infty
\le A_4e^{-c_1\sqrt D}.
\tag{4.7}
\]

Approximate each of the \(D+1\) coefficients \(a_j\) by a dyadic rational with absolute error at most \(N^{-B}/(D+1)\). Since \(|T_j(x)|\le1\) on \([-1,1]\), this adds at most \(N^{-B}\) to the uniform error. The dyadic coefficient numerators and denominators require \(O(\log N+\log D)\) bits. Converting from the Chebyshev basis to the monomial basis increases coefficient bit length by at most \(O(D)\), since the sum of absolute monomial coefficients of \(T_j\) is at most \(3^j\). Finally, substituting \(z=(k-N)/H\) to express the polynomial in the integer product \(k\) introduces denominators of size at most \(H^D\) and binomial coefficients. The safe final coefficient bit bound is therefore \(O(D\log N+\log N)\), still polylogarithmic for \(D=O((\log N)^2)\).

We have therefore proved the existence statement:

**Theorem 4.1 (uniform piecewise polynomial approximation).** For every fixed \(B>0\), there are absolute constants \(C_B,N_B\) such that, for \(N\ge N_B\) and \(H=\lfloor N^{2/5}\rfloor\), the normalized correction profile on each half-window has a rational polynomial approximant of degree
\[
D\le C_B(\log N)^2
\]
whose coefficient bit lengths are \(O(D\log N+\log N)\) and whose uniform error in the original correction \(c_{s,L}\) is at most \(H N^{-B}\). Equivalently, the normalized profile \(C\) has error at most \(N^{-B}\).

This proves polynomial approximability with the degree and coefficient-size scales needed by Theorem 2.1. It does not yet prove that the rational coefficients can be generated by the repository's certified quadrature routines in polylogarithmic bit complexity; that construction is an implementation/cost lemma still to be supplied.

### 4.3 Error propagation

The number of positive product pairs with \(xy\le2N\) obeys
\[
\#\{(x,y)\in\mathbb Z_{>0}^2:xy\le2N\}
=\sum_{x\le2N}\left\lfloor\frac{2N}{x}\right\rfloor
\le2N(1+\log(2N)).
\]
If the original correction \(c_{s,L}\) is approximated with uniform error \(H N^{-B}\), then the total correction error is at most
\[
2NH(1+\log(2N))N^{-B}.
\tag{4.8}
\]
Since \(H=N^{2/5}\), choosing \(B\ge8\) makes (4.8) \(O(N^{-27/5}\log N)\), well below a fixed rounding margin.

The polynomial evaluator's arithmetic cost is multiplied by \(\operatorname{poly}(D)\), hence by a polylogarithmic factor.

## 5. What this closes

The exact polynomial-weight extension and Theorem 4.1 show that any *already identified finite Farey-cell piece* of the compact-bump correction can be evaluated by polynomial moments of degree \(O((\log N)^2)\). The local weight approximation itself therefore does not force a new power of \(N\) into the cost of a node or column.

This is a meaningful local result, but it does **not** close the end-to-end exponent. Still required:

1. a certified polylogarithmic-cost procedure to construct the rational Chebyshev coefficients;
2. use the fixed-four cumulative-threshold decomposition in §6.1, with exact root/threshold coverage and no gaps or multiplicity;
3. the fallback prefix-antichain and \(m(F)\le N/H^2\) cutoff for the actual traversal;
4. a charge for branch, strip, root, and cut-subtree work within \(N^{4/15+o(1)}\);
5. a polylogarithmic bit-cost implementation of the high-side oracle;
6. a final combined error ledger below the rounding margin.

The next highest-value theorem is now the paired-frontier coverage and traversal-cost theorem, not further manipulation of the correction profile.


### 4.4 A polylogarithmic coefficient-construction route

The correction can be evaluated using only three incomplete bump moments. Write
\[
Z(u)=\alpha+\beta u+\gamma u^2,\quad
\alpha=\frac{s^2-N}{H},\quad
\beta=\frac{2sL}{H},\quad
\gamma=\frac{L^2}{H}.
\]
For \(j=0,1,2\), define
\[
I_j(t)=\int_t^1u^j\eta(u)\,du.
\]
Since \(Z\) is increasing and \(U(z)=Z^{-1}(z)\),
\[
\int_{-1}^1\eta(u)(Z(u)-z)_+\,du
=(\alpha-z)I_0(U(z))+\beta I_1(U(z))+\gamma I_2(U(z)).
\tag{4.9}
\]
Thus
\[
C(z)=(\bar z-z)_+
-(\alpha-z)I_0(U(z))-\beta I_1(U(z))-\gamma I_2(U(z)).
\tag{4.10}
\]

Each integrand \(u^j\eta(u)\) is Gevrey-two uniformly on \([-1,1]\). Approximate it by a Chebyshev polynomial of degree \(Q=O((\log N)^2)\) with uniform error \(N^{-B}\), and integrate that polynomial exactly from \(t\) to \(1\). The resulting polynomial antiderivative approximates \(I_j(t)\) uniformly to \(2N^{-B}\), for every \(t\in[-1,1]\). The normalization constant in \(\eta\) is obtained by the same procedure for \(j=0\).

For each of the two half-windows, compute the Chebyshev coefficients of \(C\) from the periodic function \(g(\theta)=f(\cos\theta)\). The \(j\)-th coefficient is a Fourier coefficient of \(g\). For \(j\le D=O((\log N)^2)\), the integrand \(g(\theta)e^{-ij\theta}\) has Gevrey-two derivative bounds with constants growing at most polynomially in \(D\). The equally spaced periodic trapezoidal rule is an aliasing sum of Fourier coefficients; the same optimized integration-by-parts estimate used in (4.6) bounds its error by
\[
O\!\left(\exp\!\left[-c\sqrt{\frac{M}{D+1}}\right]\right)
\]
with an absolute \(c>0\). Taking \(M=O(D(\log N)^2)=O((\log N)^4)\), with a sufficiently large constant, makes every coefficient error \(O(N^{-B})\).

There are \(O(M)\) sample points. Each sample uses the three polynomial antiderivatives from (4.9), each of degree \(Q=O((\log N)^2)\), plus a square root for \(U(z)\). Even using a naive \(O(MD)\) discrete cosine transform, the total number of fixed-precision arithmetic operations is \(O((\log N)^6)\), with \(O(\log N)\)-bit precision plus guard bits. All polynomial coefficients are rational after dyadic rounding; the sample-point and square-root computations are performed with certified intervals.

This reduces coefficient generation to a concrete certified quadrature implementation with polylogarithmic cost. The remaining verification is to instantiate the derivative/aliasing constants in the repository's interval-arithmetic conventions and account for fixed-point rounding in the \(O((\log N)^6)\) bound. No \(N^\epsilon\) or power-sized preprocessing is needed.


## 6. Important limitation: polynomial weights do not by themselves prune the tree

The definition of weightedRun in WeightedRun.lean still calls the same step n C N as the affine evaluator. The step depends on the upper threshold n, not on the support of the weight. Consequently, running weightedRun at the upper edge \(b\) with a polynomial approximation to a weight supported in \(a< H\le b\) still visits the entire cumulative region \(H\le b\), including the large zero-weight portion \(H\le a\).

Thus Theorem 2.1 is an exact *moment-evaluation extension*, not a band-complexity theorem. It says that once the algorithm has isolated a branch polygon, strip, or terminal column, its polynomially weighted contribution costs only polylogarithmically more. It does not show that only band-intersecting nodes are visited.

The direct paired/band traversal is one option, but it is not necessary for the (4/15) low-side exponent. The companion note 4-15_spine_length_charge.md gives a fixed-four cumulative-threshold alternative, recorded next. The paired/band traversal remains relevant if we want to save constants or pursue the stronger (1/5) target. The band object is
\[
\mathcal B_{a,b}(N)=
\sum_{\substack{1\le u\le w,\ 1\le v\le h\\a<H_N(u,v)\le b}}
P(H_N(u,v)).
\]
Equivalently, one may start from the exact difference of cumulative specifications
\[
\mathcal W_P(N;b)-\mathcal W_P(N;a)=\mathcal B_{a,b}(N),
\]
but must prove a shared traversal which cancels the common regions rather than running the two full trees independently. Its branch, strip, polygon, and terminal pieces must be exact, with no missing or duplicated points. The branch-spine charge in 4-15_spine_length_charge.md is designed to bound the low-product forest of such a traversal once this paired frontier is identified.

A useful safe pruning test follows by completing the square. With \(t=u+c_1\), \(s=v+c_2\),
\[
H_N(u,v)=Kts-qt^2-ps^2
=\frac{s^2}{4q}-q\left(t-\frac{Ks}{2q}\right)^2
=\frac{t^2}{4p}-p\left(s-\frac{Kt}{2p}\right)^2,
\]
because \(K^2-4pq=1\). Therefore, throughout the node rectangle,
\[
H_N(u,v)\le
\min\left\{\frac{(c_2+h)^2}{4q},
             \frac{(c_1+w)^2}{4p}\right\}.
\tag{6.1}
\]
If the right side is at most \(a\), this node contributes nothing to the band and can be skipped exactly. This is a cheap sufficient pruning criterion; it is not a bound on the number of remaining active nodes.

**Status:** the exact polynomial evaluator and the local band-zero test are established algebraically. The paired traversal and its total node count remain open.


## 7. Do not identify the two different dual cutoffs

There are now two distinct objects in the proposed hybrid, and their roles must be kept separate.

The exact smoothing identity is
\[
R(\bar x)=S_{\rm smooth}+\mathcal C,
\]
where \(S_{\rm smooth}=\int\eta(u)R((s+Lu)^2)\,du\) and \(\mathcal C\) is the compact local correction (3.1). The existing Voronoï analysis, including the cutoff
\[
M_H\asymp \frac{N}{H^2}(\log N)^4,
\]
evaluates \(S_{\rm smooth}\). Its tail theorem controls omitted Voronoï indices in this smoothed Riesz term.

It does **not** automatically evaluate any part of \(\mathcal C\). In particular, splitting the Farey recursion for \(\mathcal C\) into nodes with \(m(F)\le P\) and nodes with \(m(F)>P\), then evaluating only the first class by the local recursion, leaves the exact residual
\[
\mathcal C_{>P}
=
\sum_{\substack{\text{correction cells }F\\m(F)>P}}
\ \sum_{(u,v)\in\mathcal P_F}
c_{s,L}(H_F(u,v)).
\]
The fact that \(M_H\asymp P(\log N)^4\) is only an exponent match. It does not identify \(\mathcal C_{>P}\) with the discarded Voronoï tail, nor with any other part of \(S_{\rm smooth}\).

The exact algebra makes the issue unavoidable:
\[
R(\bar x)-S_{\rm smooth}-\mathcal C_{\le P}
=\mathcal C_{>P}.
\]
Therefore a correct hybrid must supply one of the following, with a proof:

1. an exact transform expressing \(\mathcal C_{>P}\) as a specified dual sum, together with its own truncation and rounding bounds;
2. a direct \(N^{4/15+o(1)}\) (or \(N^{1/5+o(1)}\)) evaluator for \(\mathcal C_{>P}\);
3. a uniform bound showing \(|\mathcal C_{>P}|\) is below the allocated error budget.

The current compact-bump Voronoï tail theorem proves none of these three statements by itself. Its dual indices are indices in the Voronoï expansion of \(S_{\rm smooth}\); the Farey \(m(F)\) is the smaller of the two products attached to a recursion cell. No canonical bijection or identity between them has been established in the repo notes.

**Consequence for the \(4/15\) roadmap.** The branch-spine theorem in the companion spine-length note is a valid conditional bound for the low-\(m\) forest, and the polynomial-moment extension evaluates its cell contributions efficiently. The remaining central theorem must partition the *correction itself* into that low forest and a separately evaluated high-\(m\) residual. It is not enough to cite the retained-index bound for the smoothed Riesz mean.



## 8. Exact Fourier decomposition of the compact-bump correction

This section gives an independent Fourier description of the actual compact correction. It is useful because it separates the smooth dual modes from the algebraic kink term exactly; no Gaussian replacement is involved.

Let
\[
X(u)=(s+Lu)^2,\qquad
\bar x=\int_{-1}^1\eta(u)X(u)\,du,
\]
and let \(f_X\) be the probability density of \(X(u)\) under \(\eta(u)\,du\). In normalized coordinates
\[
Z(u)=\frac{X(u)-N}{H},\qquad
\rho(z)=\frac{\eta(U(z))}{Z'(U(z))},
\]
we have
\[
f_X(k)=\frac1H\rho\!\left(\frac{k-N}{H}\right),
\qquad
\widehat{f_X}(\xi)=e^{-2\pi i\xi N}\widehat\rho(H\xi).
\tag{8.1}
\]
The density \(\rho\) is compactly supported and uniformly Gevrey-2 by §4, so
\[
|\widehat\rho(\xi)|\leq C_0e^{-c_0\sqrt{|\xi|}}
\tag{8.2}
\]
for absolute positive constants.

### 8.1 Distributional second derivative and exact transform

Recall
\[
c(k)=(\bar x-k)_+-\int f_X(t)(t-k)_+\,dt.
\]
As a distribution in \(k\),
\[
\boxed{c''=\delta_{\bar x}-f_X.}
\tag{8.3}
\]
The sign is worth recording: \(k\mapsto(a-k)_+\) has second derivative \(+\delta_a\).

Using \(\widehat g(\xi)=\int_{\mathbb R}g(k)e^{-2\pi i\xi k}\,dk\), (8.3) gives, for \(\xi\ne0\),
\[
\boxed{
\widehat c(\xi)=
\frac{e^{-2\pi i\xi N}\widehat\rho(H\xi)
      -e^{-2\pi i\xi\bar x}}{4\pi^2\xi^2}.
}
\tag{8.4}
\]
Both terms in the numerator equal \(1\) at \(\xi=0\), and their first derivatives also agree because \(\bar x=\mathbb E X\). Thus the combined expression has a removable singularity at zero. Separately, neither quotient in (8.4) is integrable at the origin; the two pieces must remain combined there.

The value at zero is explicit. Since \(c\) is compactly supported, pairing (8.3) with \(k^2\) and integrating by parts twice gives
\[
2\int_{\mathbb R}c(k)\,dk
=\bar x^2-\mathbb E[X^2]
=-\operatorname{Var}(X).
\]
Hence
\[
\boxed{\widehat c(0)=-\frac12\operatorname{Var}(X).}
\tag{8.5}
\]
Writing \(\mu_2=\int u^2\eta(u)\,du\) and \(\mu_4=\int u^4\eta(u)\,du\), evenness of \(\eta\) gives
\[
\boxed{
\operatorname{Var}(X)
=4s^2L^2\mu_2+L^4(\mu_4-\mu_2^2).
}
\tag{8.6}
\]
In particular, the zero mode is of order \(H^2\) when \(L=H/(4\sqrt N)\) and \(s\asymp\sqrt N\).

### 8.2 Complete-line Poisson formula

For every positive integer \(x\), \(c(xy)=0\) when \(y\le0\), since the support of \(c\) lies at positive \(k\). Poisson summation therefore gives
\[
\sum_{y\ge1}c(xy)
=\sum_{y\in\mathbb Z}c(xy)
=\frac1x\sum_{j\in\mathbb Z}\widehat c(j/x).
\]
Substituting (8.4)-(8.5) yields the exact formula
\[
\boxed{\begin{aligned}
\sum_{y\ge1}c(xy)
={}&-\frac{\operatorname{Var}(X)}{2x}\\
&+\frac{x}{4\pi^2}
\sum_{j\ne0}\frac{
e(-jN/x)\widehat\rho(Hj/x)
-e(-j\bar x/x)}
{j^2},
\end{aligned}}
\tag{8.7}
\]
where \(e(t)=e^{2\pi it}\). The series is absolutely convergent for each fixed \(x\), since its coefficients are \(O(j^{-2})\).

The two nonzero-frequency pieces have sharply different behavior:

- The smooth-density term has the Gevrey factor \(\widehat\rho(Hj/x)\).
- The kink term has no decay beyond \(j^{-2}\). Its sum is exactly Bernoulli:
  \[
  -\frac{x}{4\pi^2}\sum_{j\ne0}\frac{e(-j\bar x/x)}{j^2}
  =-\frac{x}{2}B_2(\{\bar x/x\}).
  \tag{8.8}
  \]

Thus the algebraic term is not an error term and cannot be discarded.

### 8.3 Exact root-half identity for the algebraic term

For real \(v\ge0\), define
\[
\mathcal R_A(v)=
\sum_{x=1}^{A}\sum_{1\le y\le\lfloor v/x\rfloor}(v-xy),
\qquad
H_A=\sum_{x=1}^{A}\frac1x.
\]
Writing \(q_x=\lfloor v/x\rfloor\) and \(r_x=v-q_xx\), direct expansion of
\(xB_2(r_x/x)\) gives
\[
\boxed{
\sum_{x=1}^{A}xB_2(\{v/x\})
=v^2H_A-vA+\frac{A(A+1)}{12}-2\mathcal R_A(v).
}
\tag{8.9}
\]
No integrality assumption on \(v\) is needed. Consequently, after the root-half reflection, the algebraic part (8.8) is precisely a partial first Riesz mean plus explicit harmonic/polynomial terms. This is the same structural obstruction seen in the Gaussian calculation: the kink carries the root-half Riesz contribution.

### 8.4 Stationary-frequency count for the smooth piece

Set
\[
A=\lfloor\sqrt{x_+}\rfloor,\qquad x_+=(s+L)^2,\quad x_-=(s-L)^2.
\]
In the target regime \(H=\lfloor N^{2/5}\rfloor\), \(x_+-x_-=4sL\asymp H\) while \(A\asymp\sqrt N\). Hence \(A\ge x_+-x_-\) for all sufficiently large \(N\), and
\[
A(A-1)\le A^2-A\le x_+-A\le x_-.
\]
Every point in the square \(1\le x,y\le A\), except possibly \((A,A)\), has product at most \(x_-\) and therefore contributes zero. Product symmetry gives the exact reduction
\[
\boxed{
\mathcal C
=2\sum_{x=1}^{A}\sum_{y\ge1}c(xy)-c(A^2).
}
\tag{8.10}
\]

Consider only the smooth-density term in (8.7). On a dyadic block \(X\le x<2X\), (8.2) allows the truncation
\[
1\le |j|\le K_X,\qquad
K_X\ll \frac{X}{H}(\log N)^2,
\tag{8.11}
\]
with an arbitrarily strong fixed-power tail after increasing the absolute constant. Its phase in \(x\) is \(e(-jN/x)\). After a B-process, the stationary dual integers lie in an interval of length
\[
O\!\left(1+\frac{|j|N}{X^2}\right).
\]
Summing this count over the retained \(j\)'s gives
\[
\begin{aligned}
\sum_{1\le |j|\le K_X}
O\!\left(1+\frac{|j|N}{X^2}\right)
&\ll K_X+\frac{N}{X^2}K_X^2\\
&\ll \frac{X}{H}(\log N)^2
+\frac{N}{H^2}(\log N)^4.
\end{aligned}
\tag{8.12}
\]
Since \(X\le A\ll\sqrt N\), the first term is at most
\(N^{1/10}\operatorname{polylog}N\), while the second is
\(N^{1/5}\operatorname{polylog}N\). Summing over \(O(\log N)\) dyadic blocks, the **stationary-frequency count** is
\[
\boxed{N^{1/5}\operatorname{polylog}N.}
\tag{8.13}
\]

This is a promising high-side count for the smooth part of the compact-correction Poisson transform. It is not yet a B-process complexity theorem: endpoint terms, nonstationary integrals, certified evaluation of the amplitudes involving \(\widehat\rho\), and bit complexity still need bounds.

Most importantly, (8.9) shows exactly what remains outside that smooth dual count: the algebraic part is the root-half first Riesz mean. The low-side Sladkey recursion must account for this contribution, or a further exact identity must split its high-\(m(F)\) portion into the dual transform. The mode count (8.13) alone does not establish that correspondence.



### 8.5 Combined exact identity and its limitation

For compactness, put
\[
D_{\rm sm}(N,H)=
\frac1{2\pi^2}\sum_{x=1}^{A}x
\sum_{j\ne0}\frac{e(-jN/x)\widehat\rho(Hj/x)}{j^2}.
\]
Combining (8.7)--(8.10) gives the exact identity
\[
\boxed{\begin{aligned}
\mathcal C
={}&2\mathcal R_A(\bar x)
-\bar x^2H_A+\bar x A-\frac{A(A+1)}{12}\\
&-\operatorname{Var}(X)H_A
+D_{\rm sm}(N,H)-c(A^2).
\end{aligned}}
\tag{8.14}
\]
Thus the B-process count (8.13) applies to a genuine, explicitly defined component of the correction, not just to a heuristic Gaussian surrogate.

However, (8.14) also exposes the remaining difficulty. The algebraic term is twice a root-half first Riesz mean. In the original smoothing identity
\[
R(\bar x)=S_{\rm smooth}+\mathcal C,
\]
the full first Riesz mean itself is twice its root-half contribution minus the explicit square-overlap correction. Substituting (8.14) therefore cancels the root-half term against the left side and gives an identity relating the smoothed quantity to the smooth dual component. It does not, by itself, compute the target.

A genuine \(4/15\) hybrid must do more than evaluate \(D_{\rm sm}\): it must split the root-half Riesz contribution by the Farey frontier, compute its low-\(m(F)\) part with the branch-spine algorithm, and prove an exact identity or bounded residual for the remaining high-\(m(F)\) part. The smooth dual frequency count is a candidate ingredient for that residual, but (8.14) alone does not identify the two.



## 9. Exact paired-rectangle band primitive

The next useful step is to make the two-threshold subtraction local to a single Farey chart. This gives an exact merge operation whenever the two runs reach the same Farey pair \(F\), even if their local rectangle dimensions and offsets differ.

Let \(F=(a_1,b_1;a_2,b_2)\) satisfy
\[
a_1b_2-a_2b_1=1,\qquad a_i,b_i>0.
\]
For integer coordinates \((t,s)\), define
\[
x=b_2t-b_1s,\qquad y=a_1s-a_2t.
\]
The determinant-one inverse is
\[
t=a_1x+b_1y,\qquad s=a_2x+b_2y,
\]
and the product form is \(xy\).

For an integer rectangle
\[
B=[t_0,t_1]_{\mathbb Z}\times[s_0,s_1]_{\mathbb Z},
\]
let
\[
\mathcal W_P(F,B;r)
=\sum_{\substack{(t,s)\in B\\x,y\ge1\\xy\le r}}P(xy),
\]
where \(P\) is any polynomial. On a certified Farey cell whose represented points all have \(x,y>0\), this is exactly the corresponding polynomial-weighted node region.

### Theorem 9.1 (paired-rectangle identity)

Let \(a\le b\) be nonnegative integers, and let \(B_0,B_1\) be two integer rectangles in the same Farey chart \(F\). Then
\[
\boxed{\begin{aligned}
\mathcal W_P(F,B_1;b)-\mathcal W_P(F,B_0;a)
={}&
\sum_{\substack{(t,s)\in B_0\cap B_1\\x,y\ge1\\a<xy\le b}}P(xy)\\
&+\mathcal W_P(F,B_1\setminus B_0;b)
-\mathcal W_P(F,B_0\setminus B_1;a),
\end{aligned}}
\tag{9.1}
\]
where the notation for a set difference means summing over that finite set rather than over a rectangle.

**Proof.** For each \((t,s)\), write \(I_i=1_{B_i}(t,s)\), and \(J_r=1_{\{x,y\ge1,\ xy\le r\}}\). Then
\[
I_1J_b-I_0J_a
=1_{B_0\cap B_1}(J_b-J_a)
+1_{B_1\setminus B_0}J_b
-1_{B_0\setminus B_1}J_a.
\]
Since \(J_b-J_a=1_{\{x,y\ge1,\ a<xy\le b\}}\), multiply by \(P(xy)\) and sum. \(\square\)

The rectangle difference \(B_1\setminus B_0\) is a disjoint union of at most four axis-parallel integer rectangles: take the intersection \(I=B_0\cap B_1\), remove from \(B_1\) its left and right \(t\)-strips, then its bottom and top \(s\)-strips over the remaining \(t\)-interval. The same decomposition applies to \(B_0\setminus B_1\). If \(I\) is empty, each difference is just its original rectangle. Therefore (9.1) uses at most nine rectangular pieces: one common band and at most four strips from each side.

### 9.1 Exact one-dimensional evaluation of each piece

For one rectangle \(B=[t_0,t_1]\times[s_0,s_1]\), fix an integer \(x\ge1\). The inverse transform gives
\[
t=a_1x+b_1y,\qquad s=a_2x+b_2y.
\]
Thus the admissible \(y\)'s in the band \(a<xy\le b\) are precisely
\[
L(x)\le y\le U(x),
\]
where
\[
\begin{aligned}
L(x)=\max\bigg\{&
\left\lfloor\frac ax\right\rfloor+1,\,
\left\lceil\frac{t_0-a_1x}{b_1}\right\rceil,\,
\left\lceil\frac{s_0-a_2x}{b_2}\right\rceil
\bigg\},\\
U(x)=\min\bigg\{&
\left\lfloor\frac bx\right\rfloor,\,
\left\lfloor\frac{t_1-a_1x}{b_1}\right\rfloor,\,
\left\lfloor\frac{s_1-a_2x}{b_2}\right\rfloor
\bigg\}.
\end{aligned}
\tag{9.2}
\]
The feasible \(x\)-projection is finite and explicitly contained in
\[
\boxed{
\max(1,b_2t_0-b_1s_1)
\le x\le
\min(b,b_2t_1-b_1s_0).
}
\tag{9.3}
\]
For \(P(z)=\sum_{j=0}^d c_jz^j\), the column is evaluated exactly by
\[
\boxed{
\sum_{y=L(x)}^{U(x)}P(xy)
=
\sum_{j=0}^d c_jx^j
\left(S_j(U(x))-S_j(L(x)-1)\right),
}
\tag{9.4}
\]
with \(S_j(q)=\sum_{1\le y\le q}y^j\) the Faulhaber polynomial. An empty column contributes zero.

Thus, once the finite \(x\)-projection is traversed, every column costs \(\operatorname{poly}(d)\) rational operations and does not enumerate its \(y\)-points.

### 9.2 What the paired-rectangle primitive buys us

Suppose two cumulative runs at thresholds \(a,b\) reach the same Farey pair \(F\), represented by rectangles \(B_0,B_1\) in its local chart. Instead of evaluating both cumulative regions independently, (9.1) reduces their difference to:

- the actual product band \(a<xy\le b\) in the common rectangle;
- at most eight cumulative rectangle strips caused by the change of local rectangle.

Every term is an exact finite-node reciprocal-column sum of the form (9.2)--(9.4). This is a genuine shared-work identity, not a heuristic cancellation.

It is not yet a complexity theorem. In particular, the total length of the \(x\)-projections in (9.3) can still be large. To reach \(4/15\), one must show that low-\(m(F)\) paired rectangles are handled by the branch-spine forest in the companion spine-length note, while the remaining high-\(m(F)\) columns are compressed by the smooth dual transform or another exact evaluator. The current result isolates the exact interface those two mechanisms must cover.

### 9.3 Recursive paired-state invariant

The natural paired recursion state is
\[
\mathfrak P=(F,B_0,B_1,a,b),
\]
with the invariant that both cumulative cell specifications use the same Farey pair \(F\), and \(B_i\) is the integer rectangle in the \((t,s)\)-chart of that \(F\). A paired branch step is admissible when both endpoint runs branch at \(F\). The left children then have the same Farey pair \(F_{\rm L}\), as do the right children \(F_{\rm R}\); the determinant-one child coordinate identities in WeightedAlgebra.lean preserve \(x,y\), hence \(xy\), on the child domains.

Under this invariant, apply (9.1) at each common state and recurse on the corresponding left and right child pairs. If only one endpoint branches, use that endpoint's exact polygon-plus-children partition and intersect each piece with the other endpoint's sublevel set \(xy\le a\). This is still an exact set partition, but the intersections need not be axis-parallel rectangles in the child chart. A complete paired algorithm must either prove they are unions of \(O(1)\) rectangles/polygons with polylogarithmic moment evaluation, or provide a different finite clipping representation.

**Open point:** the existing step theorem gives the same child Farey pairs when both sides branch, but it does not yet prove that the paired run reaches only \(O(N^{4/15+o(1)})\) such states, nor that the one-sided branch/leaf mismatch intersections have bounded geometric complexity. Those are the next obligations.



### 9.4 The exact common-branch recurrence

Suppose both paired states at \(F\) branch:
\[
\Omega_i=\Pi_i\ \dot\cup\ \Omega_{i,L}\ \dot\cup\ \Omega_{i,R},
\qquad i=0,1,
\]
where \(\Pi_i\) is the middle branch polygon and \(\Omega_{i,L},\Omega_{i,R}\) are the two child regions. These are the exact disjoint decompositions from weightedRegionSpec_branch_eq_children_of_shifted_tangent.

For any product weight \(P(xy)\), finite additivity gives
\[
\boxed{\begin{aligned}
\mathcal W_P(\Omega_1)-\mathcal W_P(\Omega_0)
={}&\bigl(\mathcal W_P(\Pi_1)-\mathcal W_P(\Pi_0)\bigr)\\
&+\bigl(\mathcal W_P(\Omega_{1,L})-\mathcal W_P(\Omega_{0,L})\bigr)\\
&+\bigl(\mathcal W_P(\Omega_{1,R})-\mathcal W_P(\Omega_{0,R})\bigr).
\end{aligned}}
\tag{9.5}
\]
The two left child regions have the same Farey pair \(F_{\rm L}\); the two right child regions have the same Farey pair \(F_{\rm R}\). The exact child coordinate identities in WeightedAlgebra.lean preserve \(x,y\), so the child differences are paired states of the form treated in Theorem 9.1. Each polygon term is a fixed signed combination of translated triangles, so its polynomial-weighted sum costs \(\operatorname{poly}(d)\) operations by §2.

Thus a common branch pair can be processed without recursively evaluating either endpoint tree independently: evaluate the two middle polygons, then recurse on the left pair and the right pair. The potential cost is one paired state rather than two unrelated states.

This common-branch recurrence is exact. The missing step is a stability theorem guaranteeing that most paired states are common branches. For a branch/leaf mismatch, the leaf-side sublevel set must be intersected with the branch-side polygon and child pieces. The intersections are bounded by explicit floor curves but are not automatically rectangles. One must prove a constant-complexity clipping decomposition (or derive exact row/column moment formulas for the clipped pieces) and then bound the number of mismatch states.



### 6.1 Fixed-four cumulative thresholds: no paired low tree is needed for \(4/15\)

The compact-bump correction is split at its kink into two disjoint integer bands. Put
\[
a_-=\lfloor x_-\rfloor,\qquad
m_0=\lfloor\bar x\rfloor,\qquad
b_+=\lceil x_+\rceil-1.
\]
With the half-open convention, the bands are
\[
a_-<xy\leq m_0,\qquad m_0<xy\leq b_+.
\]
If \(P_-\) and \(P_+\) are the two polynomial approximants, their weighted band sums are exactly
\[
\mathcal W_{P_-}(m_0)-\mathcal W_{P_-}(a_-),
\qquad
\mathcal W_{P_+}(b_+)-\mathcal W_{P_+}(m_0),
\]
where
\[
\mathcal W_P(r)=\sum_{\substack{x,y\geq1\\xy\leq r}}P(xy).
\]
The polynomial approximants need only be accurate on their respective bands. Outside the band their polynomial values cancel exactly in the difference of cumulative sums.

Thus four cumulative threshold evaluations suffice. For each threshold, independently run the same low-\(m\) truncation \(m(F)\leq P_H\). The companion spine-length theorem proves, conditionally on the inherited survival certificates, that each such low forest has
\[
T_{\rm low}(r)
=O\!\left(\operatorname{polylog}N\,
N^{1/6}\sqrt{P_H}\log(2P_H)\right)
=N^{4/15+o(1)}.
\]
There are only four thresholds, so the combined low-side cost retains the \(4/15\) exponent. This avoids having to prove a shared recursion tree for nearby thresholds.

This does **not** solve the high side: for each threshold, every non-spine child cut at \(m(F)>P_H\) must be represented exactly once by the high-side routine. The Voronoï tail cutoff \(M_H\) for the smoothed Riesz term is not, by itself, that identity. The exact matching between the high-\(m\) Farey residual and a noncircular dual expansion remains the main theorem.



## 10. The algebraic kink is a reciprocal-Weyl superposition

The smoothing parameter in §4 can be chosen so that the centre is exactly the integer target. Since \(\eta\) is even and normalized,
\[
\bar x=\int_{-1}^1\eta(u)(s+Lu)^2\,du
=s^2+L^2\etaVar.
\]
With the specialization \(\sigma=\etaVar\) in §4, this gives
\[
\boxed{\bar x=N.}
\tag{10.1}
\]
This is more than a cosmetic normalization: every algebraic phase in §8 is now the rational phase \(e(-jN/x)\).

For \(A=\lfloor\sqrt{x_+}\rfloor\), define the reciprocal Weyl sum
\[
W_a(N;A)=\sum_{k=1}^{A}k\,e(aN/k),
\qquad e(z)=e^{2\pi iz}.
\]
The Fourier series
\[
B_2(\{z\})=\frac1{2\pi^2}
\sum_{a\ne0}\frac{e(az)}{a^2}
\]
is absolutely convergent. Therefore
\[
\boxed{
\sum_{k=1}^{A}kB_2(\{N/k\})
=\frac1{\pi^2}\sum_{a=1}^{\infty}
\frac{\operatorname{Re}W_a(N;A)}{a^2}.
}
\tag{10.2}
\]
Substituting this into (8.14) gives the exact decomposition
\[
\boxed{\begin{aligned}
\mathcal C={}&
-\frac1{\pi^2}\sum_{a=1}^{\infty}
\frac{\operatorname{Re}W_a(N;A)}{a^2}
-\operatorname{Var}(X)H_A\\
&+D_{\rm sm}(N,H)-c(A^2).
\end{aligned}}
\tag{10.3}
\]
Thus the reciprocal-Weyl superposition is exactly the algebraic part of the compact-bump correction, not an analogy or a Gaussian model.

### 10.1 The individual B-process and its stationary modes

Take a smooth dyadic partition in \(k\), with one block \(k\asymp X\), and consider
\[
W_{a,X}=\sum_k k\,w(k/X)e(aN/k),
\]
where \(w\) is supported in a fixed compact subinterval of \((1,2)\). Poisson summation produces integrals with phase
\[
\phi_{a,q}(t)=\frac{aN}{t}+qt.
\]
A stationary point exists exactly when
\[
q=\frac{aN}{t^2},\qquad
t_{a,q}=\sqrt{\frac{aN}{q}}.
\]
Consequently the stationary dual indices lie in
\[
\frac{aN}{4X^2}\ll q\ll\frac{aN}{X^2},
\]
and their number is \(O(1+aN/X^2)\).

At a stationary point,
\[
\phi_{a,q}(t_{a,q})=2\sqrt{aNq},\qquad
\phi_{a,q}''(t_{a,q})=\frac{2q}{t_{a,q}}.
\]
The leading stationary-phase contribution from the amplitude \(t\,w(t/X)\) is therefore
\[
\frac{(aN)^{3/4}}{\sqrt2\,q^{5/4}}\,
w\!\left(\frac{t_{a,q}}X\right)
e\!\left(2\sqrt{aNq}+\frac18\right).
\tag{10.4}
\]
Equation (10.4) records the stationary main term only; a complete B-process identity still has endpoint, nonstationary-integral, and uniform remainder terms to account for.

For a fixed \(a\), the usual direct/B-process balance is
\[
K_0\asymp (aN)^{1/3},
\qquad
K_0+\frac{aN}{K_0^2}\asymp(aN)^{1/3}.
\tag{10.5}
\]
This is only a fixed-\(a\) estimate. It would be incorrect to multiply this operation count by \(a^{-2}\): the coefficient changes the required precision, not the number of modes that must be evaluated. In fact, the elementary bound
\[
|W_a(N;A)|\leq \sum_{k\leq A}k\ll N
\]
gives
\[
\sum_{a>T}\frac{|W_a(N;A)|}{a^2}\ll \frac NT.
\tag{10.6}
\]
Thus absolute truncation at unit error requires \(T\) of order \(N\), not a polylogarithmic cutoff. A term-by-term algorithm would need a nontrivial uniform precision allocation and a way to exploit cancellation across \(a\); neither follows from the fixed-\(a\) B-process. The standalone \(a=1\) sum already has the \(N^{1/3}\) direct/B balance, so a path to \(4/15\) or \(1/5\) must use genuine cross-\(a\) structure rather than simply applying that transform separately.

### 10.2 A common dual index appears after reindexing

There is an exact structural simplification in the stationary main terms. Multiply (10.4) by the outer weight \(a^{-2}\), and put
\[
r=aq.
\]
Then
\[
\frac1{a^2}\frac{(aN)^{3/4}}{q^{5/4}}
=\frac{N^{3/4}}{(aq)^{5/4}}
=\frac{N^{3/4}}{r^{5/4}},
\qquad
2\sqrt{aNq}=2\sqrt{Nr}.
\]
Both the amplitude and the oscillatory phase now depend only on \(r\):
\[
\frac{N^{3/4}}{\sqrt2\,r^{5/4}}\,
e\!\left(2\sqrt{Nr}+\frac18\right).
\tag{10.6}
\]
The remaining dependence on the factorization \(r=aq\) is solely the location of the stationary point,
\[
t_{a,q}=a\sqrt{\frac Nr}.
\]
For the full interval \(1\le t\le A\), the stationary factorization condition is
\[
\sqrt{\frac rN}\le a\le A\sqrt{\frac rN},
\qquad a\mid r.
\tag{10.7}
\]
Thus the formal grouped stationary main term has a divisor-type multiplicity
\[
c_A(r;N)=
\#\left\{a\mid r:
\sqrt{\frac rN}\le a\le A\sqrt{\frac rN}\right\}.
\tag{10.8}
\]
For \(r\le N\), the lower bound in (10.7) is at most \(1\), and since \(A^2\asymp N\), the upper bound is approximately \(\sqrt r\). Hence \(c_A(r;N)\) is essentially the number of divisors of \(r\) not exceeding \(\sqrt r\), with the exact cutoff retained in (10.8).

This is the promising joint-transform observation: all \(a\)-factors and all stationary dual indices \(q\) collapse onto the single product index \(r=aq\), with a divisor-type coefficient and the common phase \(2\sqrt{Nr}\). It is the same square-root phase that appears in divisor Voronoï transforms, but here it has been derived directly from the reciprocal-Weyl superposition.

### 10.3 What this does and does not establish

The reindexing in §10.2 is exact for the stationary main terms once a smooth dyadic B-process has been applied. It is not yet an exact identity for the original infinite superposition: the B-process remainders must be summed uniformly in \(a\), the dyadic partition must be recombined, and the transition where stationary points meet the endpoints must be handled.

More importantly, the grouped dual sum still has to be evaluated. On a dyadic block \(r\asymp R\), its phase derivative is
\[
\frac{d}{dr}\bigl(2\sqrt{Nr}\bigr)=\sqrt{\frac NR}.
\]
A second one-dimensional B-process has \(O(\sqrt{N/R})\) stationary dual frequencies, while direct summation costs \(O(R)\). Balancing these costs again gives the familiar \(N^{1/3}\) scale near \(R=N^{1/3}\). Merely reindexing \(r=aq\) therefore does not improve the exponent.

The useful new target is now sharper:

> Prove that the high-\(m(F)\) Farey residual is represented by the *grouped* \(r=aq\) transform, with a cutoff or coefficient identity that lets the low-\(m(F)\) spine forest absorb the \(r\)-range where the second B-process would otherwise cost \(N^{1/3}\).

In particular, one must not assert \(r=m(F)\). Section 10.4 gives the correct reduced-rational map: the stationary pair \((a,q)\) determines a Farey node \(F\) and dilation \(g\), with \(r=g^2D(F)\), while \(m(F)\) is the smaller product of the two parent fractions. This is an indexing correspondence, not yet the required equality between the high-\(m(F)\) cell residual and the dual stationary sum.


### 10.4 Reduction to a Farey node: the correct relation to the frontier

Rename the positive Poisson stationary index in §10.1 as \(\ell\), to distinguish it from the Farey quantity \(q(F)\). A stationary mode is a pair
\[
(a,\ell)\in\mathbb Z_{>0}^2,\qquad
t_{a,\ell}=\sqrt{\frac{aN}{\ell}}.
\]
Let
\[
g=\gcd(a,\ell),\qquad a=gb,\qquad \ell=gc,\qquad (b,c)=1.
\]
Then the stationary point is independent of the dilation:
\[
t_{a,\ell}=\sqrt{\frac{bN}{c}},
\]
while the phase and the weighted stationary amplitude become
\[
2\sqrt{aN\ell}=2g\sqrt{Nbc},
\]
and
\[
\frac1{a^2}\frac{(aN)^{3/4}}{\sqrt2\,\ell^{5/4}}
=
\frac{N^{3/4}}{\sqrt2}\,
g^{-5/2}(bc)^{-5/4}.
\tag{10.9}
\]

For every positive reduced nonintegral rational \(c/b\), the Stern--Brocot construction gives a unique adjacent Farey pair
\[
F=((a_1,b_1),(a_2,b_2))
\]
whose mediant is \(c/b\):
\[
c=a_1+a_2,\qquad b=b_1+b_2.
\]
The integer-boundary rationals \(c/b\in\mathbb Z\) are treated separately as root-boundary modes. For the nonintegral modes,
\[
\boxed{D(F)=(a_1+a_2)(b_1+b_2)=bc.}
\tag{10.10}
\]
Consequently
\[
\boxed{a\ell=g^2D(F),}
\tag{10.11}
\]
and the stationary main term is indexed by \((F,g)\):
\[
\boxed{
\frac{N^{3/4}}{\sqrt2}\,
D(F)^{-5/4}g^{-5/2}
e\!\left(2g\sqrt{ND(F)}+\frac18\right)
w\!\left(\frac{\sqrt{N b/c}}{X}\right).
}
\tag{10.12}
\]
The cutoff \(w\) depends on the reduced Farey slope \(c/b\), not on \(g\). Summing the leading stationary contributions over \(g\) therefore produces a polylogarithmic weight of order \(5/2\), with argument \(e(2\sqrt{ND(F)})\), before the remaining Farey-node sum is taken.

This identifies the exact relation to the Sladkey tree. If \(p(F)=a_1b_1\) and \(q(F)=a_2b_2\), then
\[
D(F)=p(F)+q(F)+K(F).
\]
Writing \(m(F)=\min(p(F),q(F))\), we have
\[
K(F)=\sqrt{4p(F)q(F)+1}>2\sqrt{p(F)q(F)}\ge2m(F),
\]
and \(p(F)+q(F)\ge2m(F)\). Hence
\[
\boxed{D(F)>4m(F).}
\tag{10.13}
\]
Thus the stationary rational modes are genuinely indexed by the same Farey nodes used by the recursion, and a high-\(m(F)\) condition forces the associated mediant height \(D(F)\), and every \(a\ell=g^2D(F)\), to be large. The relation is
\[
\boxed{m(F)\ \text{is the smaller parent height},\qquad
a\ell=g^2D(F),\qquad D(F)>4m(F),}
\]
not \(a\ell=m(F)\).

There is also a quantitative compatibility with the compact-bump Fourier multiplier. At the stationary point,
\[
\frac{Ha}{t_{a,\ell}}
=H\sqrt{\frac{a\ell}{N}}
=H\sqrt{\frac{g^2D(F)}N}
=\sqrt{\frac{g^2D(F)}P},
\qquad P=\frac{N}{H^2}.
\tag{10.14}
\]
The smooth-density part of the exact correction transform carries the factor
\[
\widehat\rho\!\left(\sqrt{\frac{g^2D(F)}P}\right),
\]
whereas the algebraic kink carries factor \(-1\). Since \(\rho\) is uniformly Gevrey-two,
\[
|\widehat\rho(\xi)|\le C e^{-c\sqrt{|\xi|}}.
\]
If the low-side cutoff is enlarged to
\[
P_* = P(\log N)^4
\]
(up to a sufficiently large absolute constant), then for every node with \(m(F)>P_*\), (10.13)--(10.14) give
\[
\frac{g^2D(F)}P>4(\log N)^4,\qquad
\left|\widehat\rho\!\left(\sqrt{\frac{g^2D(F)}P}\right)\right|
\le C e^{-c'\log N}=O(N^{-B})
\]
for any prescribed fixed \(B\), after increasing the constant in \(P_*\). Thus, beyond this slightly enlarged frontier, the smooth-density multiplier is negligible and the stationary transform is asymptotically the algebraic-kink transform.

The enlargement costs only a polylogarithmic factor on the low side:
\[
N^{1/6}\sqrt{P_*}\operatorname{polylog}N
=N^{4/15+o(1)}.
\]
So the cutoff can be moved from \(P\) to \(P_*\) without changing the \(4/15\) exponent.

**What is now established:** there is an exact combinatorial labeling of every nonintegral rational stationary mode by a unique Farey node \(F\) and dilation \(g\); its mediant height is \(D(F)\), and the compact-bump smooth multiplier is negligible on the high-\(m(F)\) side after a polylogarithmic enlargement of the frontier.

**What is not yet established:** the uniform B-process remainder over all \(a,\ell\), the root-boundary modes, and—most importantly—the cellwise identity showing that the high-\(m(F)\) Farey residual of the original correction is exactly the sum of the \((F,g)\) stationary contributions plus the certified remainder. The node-label correspondence and the Gevrey cutoff calculation make that identity a much more concrete theorem to prove, but do not prove it by themselves.


### 10.5 Exact Poisson formula in Farey-reduced coordinates

The preceding stationary-phase calculation can be placed on an exact footing before making any stationary approximation. Combining (8.7)--(8.14), with \(\bar x=N\), gives
\[
\boxed{\begin{aligned}
\mathcal C={}&-\operatorname{Var}(X)H_A-c(A^2)\\
&+\frac1{\pi^2}\sum_{j=1}^{\infty}\frac1{j^2}
\operatorname{Re}\sum_{k=1}^{A}
k\,e\!\left(-\frac{jN}{k}\right)
\left(\widehat\rho\!\left(\frac{Hj}{k}\right)-1\right).
\end{aligned}}
\tag{10.15}
\]
The combined multiplier \(\widehat\rho(Hj/k)-1\) is essential: it is the nonsingular difference inherited from the compact correction, and the two terms should not be Poisson-transformed separately near zero frequency.

Choose a smooth cutoff \(\omega_A\in C_c^\infty((0,\infty))\) supported in \([1/2,A+1/2]\) and satisfying
\[
\omega_A(k)=1\quad(1\le k\le A,\ k\in\mathbb Z),
\qquad
\omega_A(k)=0\quad(k\in\mathbb Z\setminus[1,A]).
\]
Such a cutoff is obtained from fixed smooth step functions at the two endpoints. For \(j\ge1\), set
\[
f_j(t)=t\,\omega_A(t)
e\!\left(-\frac{jN}{t}\right)
\left(\widehat\rho\!\left(\frac{Hj}{t}\right)-1\right).
\]
Poisson summation is exact for each fixed \(j\):
\[
\sum_{k=1}^{A}
k\,e\!\left(-\frac{jN}{k}\right)
\left(\widehat\rho\!\left(\frac{Hj}{k}\right)-1\right)
=
\sum_{\ell\in\mathbb Z}
\int_0^\infty
t\,\omega_A(t)
\left(\widehat\rho\!\left(\frac{Hj}{t}\right)-1\right)
e\!\left(-\frac{jN}{t}-\ell t\right)\,dt.
\tag{10.16}
\]
The phase derivative is
\[
\frac{jN}{t^2}-\ell.
\]
There is no stationary point for \(\ell\le0\). Put all such terms, with their inherited \(j\)-summation order, into the explicit nonstationary remainder
\[
E_{\rm ns}
=
\frac1{\pi^2}\sum_{j\ge1}\frac1{j^2}
\operatorname{Re}\sum_{\ell\le0}
\int_0^\infty
t\,\omega_A(t)
\left(\widehat\rho\!\left(\frac{Hj}{t}\right)-1\right)
e\!\left(-\frac{jN}{t}-\ell t\right)\,dt.
\tag{10.17}
\]
Its uniform bound/evaluation remains a separate endpoint and integration-by-parts lemma.

For \(\ell>0\), reduce the pair \((j,\ell)\) uniquely as
\[
g=\gcd(j,\ell),\qquad j=gb,\quad \ell=gc,\qquad (b,c)=1.
\]
The stationary point is
\[
t_F=\sqrt{\frac{bN}{c}}.
\]
If \(c/b\) is nonintegral, let \(F\) be its unique Stern--Brocot/Farey parent pair, whose mediant is \(c/b\); then \(D(F)=bc\), as in (10.10). If \(c/b=s\in\mathbb Z_{>0}\), it is the mediant of the boundary Farey pair
\[
B_s=((1,0),(s-1,1)).
\]
This pair has
\[
p(B_s)=0,\quad q(B_s)=s-1,\quad K(B_s)=1,\quad D(B_s)=s,\quad m(B_s)=0.
\]
Its right child is
\[
B_s.\operatorname{rightChild}=((s,1),(s-1,1))=\operatorname{rootS}(s-1).
\]
Thus the integer slopes form the zero-smaller-product boundary spine feeding the positive-root forest; they are not positive-\(m\) nodes, and the assignment \(m(\partial_s)=s\) would be incorrect.

For either a genuine Farey node or a root-boundary label, write \(D= D(F)\) and \(t_F=\sqrt{Nb/c}\) (with \(b=1,c=s\) at a boundary). Substitute \(t=t_Fz\) into the \((j,\ell)\)-integral. Since
\[
\frac{jN}{t}+\ell t
=g\sqrt{ND}\left(z^{-1}+z\right),
\qquad
\frac{Hj}{t}
=\frac{g}{z}\sqrt{\frac DP},
\qquad P=\frac N{H^2},
\]
and \(t_F^2/(j^2)=N/(g^2D)\), the exact positive-\(\ell\) contribution is
\[
\boxed{\begin{aligned}
\mathcal C_{\rm stat}
={}&\frac N{\pi^2}\operatorname{Re}
\sum_{\substack{g\ge1,\ (b,c)=1\\b,c\ge1}}
\frac1{g^2D}\\
&\qquad\cdot
\int_0^\infty
z\,\omega_A(t_Fz)
\left(\widehat\rho\!\left(\frac g z\sqrt{\frac DP}\right)-1\right)
e\!\left(-g\sqrt{ND}\,(z+z^{-1})\right)\,dz,
\end{aligned}}
\tag{10.18}
\]
where the sum is interpreted in the inherited order \(j=gb\) from (10.16), and \(D=bc\) for nonintegral \(c/b\), while \(D=s\) for the boundary label \(c/b=s\). Equation (10.18), together with (10.17), is an exact Poisson representation; no stationary-phase approximation has yet been made. The integrals with \(t_F\) outside the support of \(\omega_A\) are nonstationary and may be included with the nonstationary remainder instead.

Localizing (10.18) to \(z\) near \(1\) gives the stationary modes of §§10.1--10.4. In that neighborhood, the smooth-density factor is
\[
\widehat\rho\!\left(\frac g z\sqrt{\frac DP}\right),
\]
and the algebraic kink contributes \(-1\). For a genuine Farey node, \(D(F)>4m(F)\). Hence if
\[
m(F)>P_*=C_B P(\log N)^4,
\]
then \(g\sqrt{D(F)/P}\gg\log^2N\); on a fixed neighborhood of \(z=1\), the Gevrey bound makes the smooth-density factor \(O(N^{-B})\), after choosing \(C_B\) sufficiently large. For the boundary pair \(B_s\), the smooth multiplier is negligible when \(D(B_s)=s>P_*\), but \(m(B_s)=0\). Therefore this is a separate boundary-spine cutoff, not a consequence of the positive-node condition \(m(F)>P_*\).

This is the cleanest exact interface obtained so far:

- the dual stationary modes are indexed by precisely the Farey nodes \(F\) (and root-boundary labels) used by the recursion, together with a dilation \(g\);
- the high-\(m(F)\) stationary modes see only the algebraic-kink part, up to a power-saving smooth-density contribution;
- the low-side cutoff can be enlarged by \((\log N)^4\) without changing the \(4/15\) exponent.

The remaining theorem is now a concrete comparison of two \(F\)-indexed representations: prove that the original correction cell attached to \(F\) equals the corresponding \(g\)-summed dual integral in (10.18), with the nonstationary and endpoint terms assigned exactly once. The global Poisson formula alone does not yet imply this cellwise identity, but it supplies the explicit candidate dual contribution and the correct Farey index for it.


### 10.6 Compatibility with the actual positive-root forest and the boundary obstruction

There is a small but important distinction between the full Stern--Brocot tree and the root forest used by the implementation. \`Chain.lean\` defines
\[
F_s=\operatorname{rootS}(s)=((s+1,1),(s,1)),
\qquad s\in\mathbb Z_{\ge1},
\]
and proves that its descendants have both parent fractions in \([s,s+1]\). Thus the implementation's root forest covers nonintegral slopes \(c/b>1\), but not the interval \((0,1)\). The latter can be reflected.

Suppose \(0<c/b<1\) is reduced and \(c\ge2\). Let
\[
F=((a_1,b_1),(a_2,b_2))
\]
be its unique Farey parent pair, ordered so that \(a_1/b_1>a_2/b_2\), with mediant \(c/b\). Since \(c=a_1+a_2\ge2\), both \(a_1,a_2\) are positive. Define the reciprocal-transpose pair
\[
\boxed{
F^\vee=((b_2,a_2),(b_1,a_1)).
}
\tag{10.19}
\]
Its determinant is
\[
b_2a_1-b_1a_2=1,
\]
and its mediant is
\[
\frac{b_2+b_1}{a_2+a_1}=\frac bc>1.
\]
Furthermore,
\[
\boxed{
p(F^\vee)=q(F),\quad q(F^\vee)=p(F),\quad
D(F^\vee)=D(F)=bc,\quad m(F^\vee)=m(F).
}
\tag{10.20}
\]
The involution preserves the arithmetic labels \(D\) and \(m\), and it preserves the stationary phase parameter
\[
\lambda_F=g\sqrt{Nbc}.
\]
It therefore identifies the *candidate Farey label* with a positive-root node. It does **not** identify the exact Poisson integrals in (10.18). Indeed, the stationary point changes to
\[
t_{F^\vee}=\sqrt{\frac{Nc}{b}}=\frac{N}{t_F}.
\]
The integral for \(F\) contains \(\omega_A(t_Fz)\), whereas the integral for \(F^\vee\) contains \(\omega_A((N/t_F)z)\). Even after \(z\mapsto z^{-1}\), the latter has amplitude
\[
z^{-3}\omega_A\!\left(\frac{N}{t_Fz}\right)
\left(\widehat\rho\!\left(gz\sqrt{D/P}\right)-1\right),
\]
which is not the amplitude
\[
z\,\omega_A(t_Fz)
\left(\widehat\rho\!\left(\frac g z\sqrt{D/P}\right)-1\right)
\]
in the original integral. Thus (10.20) is a combinatorial index identification, not a change-of-variables identity for (10.18). It does **not** close the below-one interior-slope coverage problem.

For \(c/b<1\), the actual saddle is \(t_F>\sqrt N\). It can lie on the support of \(\omega_A\) only if
\[
\frac cb\ge \frac{N}{(A+1/2)^2}=1-O(N^{-1/2}),
\]
using \(A=\lfloor\sqrt{x_+}\rfloor\) and \(H/\sqrt N=o(1)\). Hence only a very narrow family of below-one slopes can be stationary; the rest belong to the nonstationary remainder. This observation narrows the missing estimate, but does not bound the total of that remainder or identify the near-one integrals with the reflected positive-root integrals.

The exceptional reduced slopes below one have \(c=1\), so they are \(1/b\), \(b\ge2\). Their stationary point is
\[
t_F=\sqrt{Nb}\ge\sqrt{2N}.
\]
On the support of \(\omega_A\), we have \(t\le A+1/2=\sqrt N+O(1+H/\sqrt N)\), hence \(t\le(6/5)\sqrt N\) for all sufficiently large \(N\). Therefore
\[
\frac{jN}{t^2}-\ell
=g\left(\frac{bN}{t^2}-1\right)
\ge g\left(\frac{2}{(6/5)^2}-1\right)
=\frac{7g}{18}>0.
\tag{10.21}
\]
These modes have no stationary point on the support and belong to the nonstationary remainder. A uniform repeated-integration-by-parts estimate is still needed to show that their *total* contribution is within the allocated error budget; absence of a stationary point alone is not a size bound.

The remaining boundary slopes are the positive integers \(c/b=s\), i.e. \(b=1,c=s\). They are the \(\partial_s\) terms in §10.5, not mediants of the positive-root nodes. For such a mode,
\[
D(B_s)=s,\qquad m(B_s)=0,\qquad
t_{\partial_s}=\sqrt{N/s}.
\]
Unlike the \(1/b\) family, these modes do have stationary points on the support for a long range of \(s\). They must therefore be treated explicitly; they cannot be put into the nonstationary remainder.

The actual top-level root loop emits only the initial segment
\[
1\le s\le R_N,\qquad R_N=\operatorname{rootLoopLastRoot}(N,\operatorname{rootLoopXMin}(N)).
\]
From \`SurvHexLoopModel.lean\`,
\[
\operatorname{rootLoopXMin}(N)=\lceil(2N)^{1/3}\rceil
\]
for sufficiently large \(N\), and the stopping condition is
\[
\left\lfloor\sqrt{\frac{N}{R_N+2}}\right\rfloor
\le \operatorname{rootLoopXMin}(N).
\]
Equivalently, using \(\lfloor\sqrt{x}\rfloor\le X\iff x<(X+1)^2\), the first failed candidate is
\[
R_N+2
=\left\lfloor\frac{N}{(\operatorname{rootLoopXMin}(N)+1)^2}\right\rfloor+1
\]
once this quantity is at least \(2\). In particular,
\[
\boxed{R_N\asymp N^{1/3}.}
\tag{10.22}
\]
The integer labels are the zero-\(m\) boundary pairs \(B_s\), whose right children are \(\operatorname{rootS}(s-1)\). The full legacy loop emits only the child roots up to \(R_N\asymp N^{1/3}\), but that is a different cutoff from the proposed \(m(F)\le P_*\) forest truncation. We may evaluate the boundary spine directly for \(s\le P_*\), at \(O(P_*)=N^{1/5+o(1)}\) arithmetic operations; for \(s>P_*\), its smooth multiplier is negligible but its algebraic-kink contribution remains a separate high-side obligation. This boundary split is by the mediant height \(D(B_s)=s\), not by \(m(B_s)\), which is identically zero.

**Corrected interface.** Reciprocal transpose gives a bijection of the *combinatorial labels* for nonintegral slopes on the two sides of one, preserving \(D\), \(m\), and the stationary phase value. It does not preserve the saddle location or the cutoff amplitude in (10.18), so it cannot yet be used to replace below-one integrals by positive-root integrals. The \(1/b\) modes are genuinely nonstationary and need a uniform total-remainder bound; the \(c\ge2\) near-one modes still need an exact integral comparison or an independent endpoint estimate. The root-loop endpoint \(R_N\) describes where the legacy implementation switches to its initial-column region; it does not classify the zero-\(m\) boundary spine. For the proposed hybrid, the boundary split is \(s=P_*\): direct evaluation covers \(s\le P_*\), and all \(s>P_*\) remain in the high-side algebraic-kink sum. This is a genuine extra obligation in the high-side theorem, not a finite endpoint correction.


### 10.6.1 An exact smooth ratio partition (candidate interface)

There is an exact way to express the root-half symmetry without choosing a one-dimensional cutoff in \(t\). Let \(\psi\in C^\infty(\mathbb R)\) be odd, with \(\psi(u)=-1\) for \(u\le-1\) and \(\psi(u)=1\) for \(u\ge1\), and put
\[
\chi_\delta(r)=\frac12\left(1+\psi\!\left(\frac{\log r}{\delta}\right)\right).
\]
Then
\[
\chi_\delta(r)+\chi_\delta(r^{-1})=1.
\]
Since \(c(xy)=c(yx)\), the full correction has the exact identity
\[
\boxed{\displaystyle
\mathcal C=\sum_{x,y\ge1}c(xy)
=2\sum_{x,y\ge1}c(xy)\chi_\delta(x/y).
}
\tag{10.23}
\]
This chooses the \(x/y>1\) orientation: \(\chi_\delta(r)=0\) for \(r\le e^{-\delta}\) and \(=1\) for \(r\ge e^\delta\).

The transition lattice points are few. If \(c(xy)\ne0\), then \(x_-<xy<x_+\). If also \(|\log(x/y)|\le\delta\), then, since \(x^2=(x/y)(xy)\),
\[
\sqrt{x_-e^{-\delta}}\le x\le\sqrt{x_+e^\delta}.
\]
With \(\sqrt{x_\pm}=s\pm L\), their \(x\)-range has length
\[
(s+L)e^{\delta/2}-(s-L)e^{-\delta/2}+O(1)
=O(\sqrt N\,\delta+1+H/\sqrt N).
\]
For each such \(x\), the admissible \(y\)-interval has length
\[
\frac{x_+-x_-}{x}=O(H/\sqrt N)=O(N^{-1/10})<1
\]
for sufficiently large \(N\), so it contains at most one integer. Taking
\[
\delta=N^{-7/30}
\]
makes this transition contribution directly enumerable in \(O(N^{4/15})\) arithmetic operations.

This exact identity is useful because a two-variable Poisson transform of \(c(xy)\chi_\delta(x/y)\) has its ratio stationary condition at the Fourier slope \(\ell/j=x/y\). Away from the transition, the stationary slopes are on the \(>1\) side and hence have positive-root Farey labels; the \(<1\) side is suppressed by the cutoff. It is a better starting point than claiming that reciprocal-transposed one-dimensional integrals are identical.

**What this does not yet prove.** The two-variable Poisson formula has positive-quadrant boundary terms, and the transition band must be separated from its dual stationary contribution without double-counting. The algebraic kink remains present, including the integer boundary family \(B_s\). The \(O(N^{4/15})\) count above bounds the *original lattice points* in the transition strip; it does not, by itself, bound or remove the corresponding dual-frequency cone. A rigorous two-variable Poisson/ stationary-phase identity with explicit axes, transition, and \(B_s\) terms is still required.

### 10.7 The integer-boundary stationary sum is a square-divisor exponential sum

The integer-slope contribution deserves a more explicit form. Restrict (10.18) to \(b=1,c=s\), so \(D=s\) and \(t_F=\sqrt{N/s}\). The exact boundary contribution is
\[
\begin{aligned}
\mathcal C_{\partial}
=\frac N{\pi^2}\operatorname{Re}
\sum_{g,s\ge1}\frac1{g^2s}
\int_0^\infty
&z\,\omega_A\!\left(\sqrt{\frac Ns}\,z\right)\\
{}\cdot&
\left(\widehat\rho\!\left(\frac gz\sqrt{\frac sP}\right)-1\right)
e\!\left(-g\sqrt{Ns}(z+z^{-1})\right)\,dz,
\end{aligned}
\tag{10.23}
\]
with the inherited order \(j=g\), \(\ell=gs\). For the target truncated low/high split, the high-side portion has \(s>P_*\).

For the relevant high-side range \(s>P_*\), the stationary parameter
\[
\lambda=g\sqrt{Ns}
\]
is at least of order \(N^{2/3}\). Standard stationary phase at \(z=1\), provided the cutoff is supported smoothly and the nonstationary complement is handled separately, gives the leading term
\[
\boxed{
\frac{N^{3/4}}{\pi^2\sqrt2}\,
g^{-5/2}s^{-5/4}
\omega_A\!\left(\sqrt{\frac Ns}\right)
\left(\widehat\rho\!\left(g\sqrt{\frac sP}\right)-1\right)
e\!\left(-2g\sqrt{Ns}-\frac18\right).
}
\tag{10.24}
\]
This is a stationary main term, not an exact replacement for (10.23); a uniform expansion and summed remainder estimate are still required.

Now put \(r=g^2s\). The phase and the power weight collapse:
\[
g\sqrt{Ns}=\sqrt{Nr},\qquad
g^{-5/2}s^{-5/4}=r^{-5/4},\qquad
g\sqrt{s/P}=\sqrt{r/P}.
\]
Hence the formal grouped stationary main term for \(s>P_*\) is
\[
\boxed{\begin{aligned}
\frac{N^{3/4}}{\pi^2\sqrt2}
\sum_{r\ge1} r^{-5/4}
&\left(\widehat\rho\!\left(\sqrt{\frac rP}\right)-1\right)
e\!\left(-2\sqrt{Nr}-\frac18\right)\\
{}\cdot&
\sum_{\substack{g\ge1\\g^2\mid r\\r/g^2>P_*}}
\omega_A\!\left(g\sqrt{\frac Nr}\right).
\end{aligned}}
\tag{10.25}
\]
The inner coefficient is a *cutoff square-divisor count*. Without the cutoff and the restriction \(r/g^2>R_N\), the arithmetic coefficient
\[
a(r)=\#\{g\ge1:g^2\mid r\}
\]
has Dirichlet series
\[
\boxed{
\sum_{r\ge1}\frac{a(r)}{r^w}
=\zeta(w)\zeta(2w),\qquad \Re w>1.
}
\tag{10.26}
\]
Indeed,
\[
\sum_{r\ge1}\frac1{r^w}\sum_{g^2\mid r}1
=\sum_{g\ge1}\sum_{s\ge1}\frac1{(g^2s)^w}
=\zeta(2w)\zeta(w).
\]

This is a genuine simplification of the boundary obstruction: after stationary phase, all dilation variables \(g\) can be combined into a single square-divisor-weighted square-root exponential sum. It is not yet an algorithmic speedup. The coefficient in (10.25) has an \(N\)-dependent cutoff, and the phase \(2\sqrt{Nr}\) still requires cancellation or a fast transform to evaluate to the absolute precision needed by the rounding step. A trivial absolute tail bound is far too weak:
\[
N^{3/4}\sum_{s>S}s^{-5/4}\asymp N^{3/4}S^{-1/4},
\]
so an \(O(1)\) truncation by size alone would require \(S\gg N^3\). The high-boundary sum therefore remains a real part of the \(4/15\) bottleneck, not something removed by the Farey relabeling.

The next analytic target is a uniform fast evaluator for the cutoff square-divisor sum (10.25), or an exact identity that merges it with the non-boundary Farey-node sum before stationary phase. Any proposed estimate must retain the oscillatory factor and certify the total absolute error; bounding each summand separately cannot reach the target.


### 10.8 The boundary \(B\)-process returns to square-parameter reciprocal Weyl sums

Work on a smooth dyadic \(s\)-block in (10.24), and suppose \(s>P_*\), so the smooth-density factor is power-saving near the stationary point and the multiplier is \(-1\) there. The remaining stationary main term has the form
\[
-\frac{N^{3/4}}{\pi^2\sqrt2}
\sum_{g\ge1}g^{-5/2}
\sum_s s^{-5/4}V(s/S)
e\!\left(-2g\sqrt{Ns}-\frac18\right),
\tag{10.27}
\]
where \(V\) is a fixed smooth dyadic cutoff. Apply Poisson summation in \(s\), using the negative Poisson frequencies \(-m\), \(m>0\). The phase in the resulting integral is
\[
f_{g,m}(s)=-2g\sqrt{Ns}+ms.
\]
It has a unique stationary point
\[
s_0=\frac{g^2N}{m^2},
\qquad
f_{g,m}(s_0)=-\frac{g^2N}{m},
\qquad
f_{g,m}''(s_0)=\frac{m^3}{2g^2N}>0.
\]
The leading stationary-phase term is therefore
\[
\begin{aligned}
\int s^{-5/4}V(s/S)e(f_{g,m}(s))\,ds
\sim{}&
\sqrt2\,g^{-3/2}N^{-3/4}m\\
&\cdot V\!\left(\frac{g^2N}{m^2S}\right)
e\!\left(-\frac{g^2N}{m}+\frac18\right).
\end{aligned}
\tag{10.28}
\]
The \(+1/8\) in (10.28) cancels the \(-1/8\) already present in (10.27). After multiplying the prefactors, the dyadic boundary main term becomes
\[
\boxed{
-\frac1{\pi^2}\operatorname{Re}
\sum_{g\ge1}g^{-4}
\sum_{m\ge1}
m\,V\!\left(\frac{g^2N}{m^2S}\right)
e\!\left(-\frac{g^2N}{m}\right).
}
\tag{10.29}
\]
The \(m\)-range is \(m\asymp g\sqrt{N/S}\). In particular, after summing the dyadic blocks with \(s>P_*\), it is contained in
\[
m\ll g\sqrt{\frac{N}{P_*}}.
\]
Thus each fixed-\(g\) inner sum is a smoothly weighted, incomplete conjugate of the reciprocal Weyl sum
\[
W_{g^2}(N;K)=\sum_{m\le K}m\,e(g^2N/m),
\qquad K_g\asymp g\sqrt{\frac{N}{P_*}}.
\tag{10.30}
\]
At this length, the usual reciprocal \(B\)-process has dual length
\[
\frac{g^2N}{K_g^2}\asymp P_*.
\tag{10.31}
\]
So the high integer-boundary piece of the compact-bump correction is linked directly to the square-parameter subfamily \(W_{g^2}\), and a second reciprocal transform returns to the same \(P_*\)-scale.

This is a structural identity at the level of stationary main terms. To promote it to an evaluator one still needs: a uniform \(B\)-process expansion on all dyadic blocks; endpoint and nonstationary estimates; smooth-weight handling for the incomplete \(W_{g^2}\); and a joint treatment of the \(g\)-sum. In particular, multiplying the operation count for each \(W_{g^2}\) by \(g^{-4}\) is invalid. The \(g^{-4}\) coefficient controls value tails, not the number of operations needed to evaluate each term.

**Interpretation.** The two \(B\)-processes do not by themselves improve the exponent: they form a self-dual loop. The possible speedup must come from exploiting the *joint square-parameter family*
\[
\sum_{g\ge1}g^{-4}W_{g^2}(N;K_g)
\]
before evaluating its members independently. This links the high-side boundary obligation to the separate reciprocal-Weyl-sum optimization problem, but does not yet close either complexity bound.


### 10.9 GCD reduction of the square-parameter Weyl family

There is a useful joint reindexing of the stationary main term (10.29). Write
\[
d=\gcd(g,m),\qquad g=dq,\qquad m=dp,\qquad (p,q)=1.
\]
Then
\[
g^{-4}m=d^{-3}\frac{p}{q^4},
\qquad
\frac{g^2N}{m}=d\,\frac{Nq^2}{p},
\qquad
\frac{g^2N}{m^2S}=\frac{Nq^2}{p^2S}.
\]
In particular, the dyadic cutoff is independent of the common dilation \(d\). Since
\[
\sum_{d\ge1}\frac{e(-d\theta)}{d^3}
=\operatorname{Li}_3(e(-\theta))
\]
is absolutely convergent, the double stationary main term (10.29) becomes the exact reindexing
\[
\boxed{
-\frac1{\pi^2}\operatorname{Re}
\sum_{\substack{p,q\ge1\\(p,q)=1}}
\frac{p}{q^4}
V\!\left(\frac{Nq^2}{p^2S}\right)
\operatorname{Li}_3\!\left(e\!\left(-\frac{Nq^2}{p}\right)\right).
}
\tag{10.32}
\]
Here “exact” refers to the reindexing of the already-formed stationary main term; it does not remove the stationary-phase remainder in passing from (10.27) to (10.29). The reduced rational \(p/q\) again has a unique Farey/Stern--Brocot label. The ratio support of \(V\) is
\[
\frac pq\asymp \sqrt{\frac NS}.
\]

A crude absolute estimate illustrates why this identity is not yet a speedup. Since \(|\operatorname{Li}_3(e(\theta))|\le\zeta(3)\), the contribution from a fixed \(q\) is
\[
\ll \sum_{p\asymp Kq}\frac{p}{q^4}
\ll \frac{K^2}{q^2},
\qquad K=\sqrt{\frac NS}.
\]
Therefore the tail \(q>Q\) is
\[
\ll \frac{K^2}{Q}=\frac{N}{S\,Q}.
\tag{10.33}
\]
Absolute truncation to \(O(1)\) still requires \(Q\gg N/S\). The new representation has moved the difficulty from a large family of \(W_{g^2}\) to cancellation in the reduced-rational sum (10.32); it has not made the tail small by itself.

The promising feature is that all dilation variables have been summed analytically into a weight of order three, while the remaining terms are indexed by reduced rationals. The next possible gain would have to come from a reciprocity or a fast summation theorem for
\[
\sum_{\substack{p/q\asymp K\\(p,q)=1}}
\frac{p}{q^4}\operatorname{Li}_3\!\left(e\!\left(-\frac{Nq^2}{p}\right)\right),
\]
not from termwise stationary phase.


### 10.10 Möbius inversion cancels the dilation polylogarithm

The reduced-rational expression (10.32) has an exact arithmetic simplification that is easy to miss. Let
\[
\Phi_S(p,q)=
\frac p{q^4}V\!\left(\frac{Nq^2}{p^2S}\right),
\qquad
\theta(p,q)=\frac{Nq^2}{p}.
\]
For fixed \(N,S\) and compactly supported \(V\), the sum
\[
\sum_{\substack{p,q\ge1\\(p,q)=1}}
|\Phi_S(p,q)|
\]
converges absolutely: the support forces \(p/q\asymp K=\sqrt{N/S}\), and the contribution from fixed \(q\) is \(O(K^2q^{-2})\). The Möbius-expanded sum below is also absolutely convergent, since writing \(p=rP,q=rQ\) introduces the summable factor \(r^{-3}\).

Use
\[
1_{(p,q)=1}=\sum_{r\mid p,\ r\mid q}\mu(r),
\qquad p=rP,\quad q=rQ.
\]
Then
\[
\frac p{q^4}=\frac{P}{r^3Q^4},\qquad
\frac{Nq^2}{p}=\frac{NrQ^2}{P},
\qquad
\frac{Nq^2}{p^2S}=\frac{NQ^2}{P^2S}.
\]
Consequently (10.32) is
\[
\sum_{P,Q\ge1}\frac{P}{Q^4}V\!\left(\frac{NQ^2}{P^2S}\right)
\sum_{r\ge1}\frac{\mu(r)}{r^3}
\operatorname{Li}_3\!\left(e\!\left(-\frac{NrQ^2}{P}\right)\right).
\]
Expand the absolutely convergent trilogarithm:
\[
\begin{aligned}
\sum_{r\ge1}\frac{\mu(r)}{r^3}
\operatorname{Li}_3(e(-r\theta))
&=\sum_{r,d\ge1}\frac{\mu(r)}{r^3d^3}e(-rd\theta)\\
&=\sum_{n\ge1}\frac{e(-n\theta)}{n^3}
\sum_{r\mid n}\mu(r)\\
&=e(-\theta).
\end{aligned}
\]
This proves the exact identity
\[
\boxed{
\sum_{\substack{p,q\ge1\\(p,q)=1}}
\frac p{q^4}V\!\left(\frac{Nq^2}{p^2S}\right)
\operatorname{Li}_3\!\left(e\!\left(-\frac{Nq^2}{p}\right)\right)
=
\sum_{P,Q\ge1}\frac{P}{Q^4}
V\!\left(\frac{NQ^2}{P^2S}\right)e\!\left(-\frac{NQ^2}{P}\right).
}
\tag{10.33}
\]
No asymptotic approximation is involved in (10.33); it is an exact identity for the stationary main term already isolated in §10.9.

### 10.10.1 A second Poisson transform leaves a one-dimensional polylogarithmic sum

For each fixed \(Q\), the \(P\)-support in (10.33) is
\[
P\asymp Q\sqrt{\frac NS}.
\]
Apply Poisson summation to the smooth compactly supported function
\[
t\longmapsto t\,V\!\left(\frac{NQ^2}{t^2S}\right)e\!\left(-\frac{NQ^2}{t}\right).
\]
The Poisson frequencies with the stationary sign are \(\ell\ge1\), with phase
\[
\phi_{Q,\ell}(t)=-\frac{NQ^2}{t}-\ell t.
\]
The saddle is
\[
t_0=Q\sqrt{\frac N\ell},\qquad
\phi_{Q,\ell}(t_0)=-2Q\sqrt{N\ell},\qquad
\phi''_{Q,\ell}(t_0)=-\frac{2\ell}{t_0}.
\]
The leading stationary-phase contribution to the \(P\)-sum, including its \(Q^{-4}\) weight, is
\[
\frac{N^{3/4}}{\sqrt2}\,
Q^{-5/2}\ell^{-5/4}
V\!\left(\frac{\ell}{S}\right)
e\!\left(-2Q\sqrt{N\ell}-\frac18\right).
\tag{10.34}
\]
Summing over \(Q\) is absolutely convergent and gives
\[
\sum_{Q\ge1}Q^{-5/2}e(-2Q\sqrt{N\ell})
=\operatorname{Li}_{5/2}(e(-2\sqrt{N\ell})).
\]
Thus the stationary main term is the one-dimensional sum
\[
\boxed{
\frac{N^{3/4}}{\sqrt2}
\sum_{\ell\ge1}\ell^{-5/4}V\!\left(\frac{\ell}{S}\right)
e(-1/8)\,
\operatorname{Li}_{5/2}(e(-2\sqrt{N\ell})).
}
\tag{10.35}
\]
The nonstationary Poisson frequencies and the uniform stationary-phase remainder are not included in (10.35); they require separate bounds. The minimum large parameter on a high-side block \(S\ge P_*\) is \(\sqrt{NS}\), so the stationary expansion is in a favorable large-parameter regime, but its derivatives and the \(Q,\ell,S\) sums still need a uniform error ledger.

### 10.10.2 Why this does not yet close the exponent

The polylogarithm in (10.35) is bounded absolutely by \(\zeta(5/2)\), but this is not enough. A dyadic block \(\ell\asymp S\) contains \(O(S)\) terms, and the trivial absolute contribution is
\[
O\!\left(N^{3/4}S^{-1/4}\right).
\]
The \(\ell\)-phase is still \(\sqrt{N\ell}\), and a second B-process returns to a square-divisor-weighted sum:
\[
\sum_{\ell\asymp S}\ell^{-5/4}
\sum_{Q\ge1}Q^{-5/2}e(-2Q\sqrt{N\ell})
=
\sum_{r\ge1}r^{-5/4}e(-2\sqrt{Nr})
\sum_{Q^2\mid r}V\!\left(\frac{r}{Q^2S}\right).
\]
So the exact Möbius cancellation removes the reduced-rational dilation bookkeeping, but the remaining one-dimensional oscillatory sum is self-dual under the next transform. It has not supplied a \(N^{4/15+o(1)}\) or \(N^{1/5+o(1)}\) evaluator.

**Net gain:** the high-boundary stationary main term has now been reduced, exactly, from a Farey-reduced double sum with a trilogarithm to a simple two-variable reciprocal-phase sum (10.33), and then, at the stationary-main-term level, to a one-dimensional \(\operatorname{Li}_{5/2}\)-weighted square-root sum (10.35). The remaining obstruction is now concentrated in one explicit oscillatory sum rather than hidden in the Farey/dilation indices.


### 10.11 The integer modes are the zero-product left spine of the global tree

The boundary pairs \(B_s\) in §10.5 are not merely exceptional rationals. They form an explicit chain in the global Stern--Brocot tree. Let
\[
B_1=\operatorname{Farey.root}=((1,0),(0,1)),
\qquad
B_s=((1,0),(s-1,1)).
\]
Since the left-child operation sends \(((1,0),(r,1))\) to \(((1,0),(r+1,1))\),
\[
\boxed{
B_s=\operatorname{Farey.root}.\
\operatorname{walk}(\operatorname{replicate}(s-1,\mathrm{false})).
}
\tag{10.36}
\]
Its mediant is \(s/1\), and its right child is
\[
\boxed{B_s.\operatorname{rightChild}=\operatorname{rootS}(s-1).}
\tag{10.37}
\]
Thus every positive-root subtree is attached as the right child of one node on this zero-product spine (with the \(s=1\) child being \(\operatorname{rootS}(0)\), outside the implemented \(s\ge1\) forest).

For every \(s\ge1\),
\[
p(B_s)=0,\quad q(B_s)=s-1,\quad K(B_s)=1,\quad D(B_s)=s,\quad m(B_s)=0.
\]
By the actual definition in Chain.lean,
\[
\operatorname{spineIdx}(B_s)
=\bigl(\langle b_1,a_1\rangle,\mathrm{false}\bigr)
=\bigl(\langle0,1\rangle,\mathrm{false}\bigr),
\]
independent of \(s\). In particular,
\[
\boxed{\operatorname{spineIdx}(B_s)=\operatorname{spineIdx}(B_t)
\quad\text{for all }s,t\ge1.}
\tag{10.38}
\]
The injection theorem spineIdx_injOn cannot count this family: it requires a prefix-antichain, whereas the \(B_s\) form one nested left-child chain. This is exactly why the positive-\(m\) spine-charge argument does not automatically control the integer-boundary modes.

**Algorithmic interpretation.** The global Farey decomposition consists of the zero-product left spine \(B_s\), with the positive-root subtree \(\operatorname{rootS}(s-1)\) attached at each spine node. The \(s\)-th integer stationary mode is therefore the boundary/initiation datum for the \((s-1)\)-st root family. A successful \(4/15\) or \(1/5\) proof must do one of two things:

1. evaluate the initial segment \(B_s\), \(s\le P_*\), directly (which costs \(O(P_*)\)), and give a separate fast evaluator for the remaining spine \(s>P_*\); or
2. prove an exact telescoping identity in which the \(B_s\) contributions cancel against the adjacent root-family boundary terms, leaving only a small number of global endpoints.

The current notes establish neither alternative. The equality (10.37) makes the second route concrete: the missing identity should be sought at the interface between a zero-product spine node \(B_s\) and its attached root \(\operatorname{rootS}(s-1)\), rather than by trying to force \(B_s\) into the positive-\(m\) prefix-antichain injection.
