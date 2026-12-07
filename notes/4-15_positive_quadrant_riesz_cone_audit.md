# Higher-Riesz positive-quadrant transform: endpoint audit

Date: 2026-12-06

## Status

This note records an audited analytic reduction for the higher-Riesz compact-transition kernel. It is deliberately not an end-to-end complexity claim.

The following reductions are now explicit in this note:

1. the exact finite-difference ramp and double integration-by-parts identities;
2. the correctly normalized complete-positive-quadrant \(K_0-Y_0\) transform;
3. the spatial-square / Sladkey root-half identity and exact transition-band allocation;
4. the central-strip endpoint, axis, and boundary-row formulas;
5. the exact quadratic coordinate for the incomplete angular integral, with a fixed-order local-amplitude expansion and nonstationary tail recurrence;
6. the all-order rational endpoint recurrence in the original angular coordinate, with exact finite b-aggregation into the existing S_v/T_v sums;
7. fixed-order DLMF Bessel-symbol expansion with an absolutely summable full remainder;
8. finite endpoint denominator sums expressed in digamma/Hurwitz-zeta values, with polylogarithmic certified evaluators;
9. the exact self-dual return of the Li point-kink tail to the Lean partial initial-column Riesz primitive.

The remaining global obstructions include the complementary restricted reciprocal cone, a genuinely faster evaluator for the partial Riesz primitive it returns, and the certified interval/rounding realization of the candidate (N^{8/95+o(1)}) endpoint evaluator. The proposed \(X^{6/7}\) finite Li table is not yet justified by Hiary alone: §27 shows that the direct Hiary cubic theorem's raw-coefficient condition forces shorter blocks. A custom restricted-query table may still improve this, but its interpolation grid, modulo-one wrapping, preprocessing, and query costs must be proved. The final combined smoothing/transition/low-side error ledger remains conditional.

Thus \(6/19+o(1)\) is an architecture balance, not an established algorithm for the first Riesz mean.
---

## 1. Exact finite-difference ramp

Fix an integer \(s\ge 2\), an integer \(h\ge1\), and define
\[
c_j=(-1)^{s-j+1}\binom sj
\left(\frac{s+1}{2}-\frac js\right),
\qquad 0\le j\le s.
\]
The binomial moment identities are
\[
\sum_{j=0}^s c_jj^r=0\quad(0\le r\le s-2),
\qquad
\sum_{j=0}^s c_jj^{s-1}=(s-1)!,
\qquad
\sum_{j=0}^s c_jj^s=0.
\]
Equivalently,
\[
\sum_{j=0}^s c_j(t+j)^s=s!\,t.
\]

Put
\[
\Phi_{s,h}(u)=\frac{h^{1-s}}{s!}
\sum_{j=0}^s c_j(u+jh)_+^s.
\]
Then exactly
\[
\Phi_{s,h}(u)=u\quad(u\ge0),
\qquad
\Phi_{s,h}(u)=0\quad(u\le-sh).
\]
It is a piecewise polynomial of degree \(s\), globally \(C^{s-1}\).

For \(T=N+1\), the target first Riesz mean
\[
R_1(N)=\sum_{ab\le N}(N+1-ab)
\]
has the exact finite-transition representation
\[
\boxed{
R_1(N)=
\sum_{a,b\ge1}\Phi_{s,h}(T-ab)
-\sum_{r=1}^{sh-1}\Phi_{s,h}(-r)d(T+r).
}
\tag{1.1}
\]
The second term involves only \(sh-1\) consecutive divisor values. Its factorization / evaluation cost must still be charged in the chosen computational model.

A useful coefficient bound is
\[
\sum_{j=0}^s|c_j|
\le (s+1)2^{s-1}.
\]
Writing
\[
p_s(t)=\frac1{s!}\sum_{j=0}^s c_j(j-t)_+^s,
\qquad \Phi_{s,h}(-ht)=h\,p_s(t),
\]
gives, for \(0\le k\le s\),
\[
p_s^{(k)}(t)=
\frac{(-1)^k}{(s-k)!}
\sum_{j>t}c_j(j-t)^{s-k}.
\]
Hence
\[
\max_{0\le k\le s}\|p_s^{(k)}\|_\infty
\le (s+1)2^{s-1}e^s
=\exp(O(s)).
\tag{1.2}
\]
The exact rational coefficients on the \(s\) transition pieces have bit lengths \(O(s\log(sh))\). Cruder derivative / composition bounds of the form \(\exp(O(s\log s))\) are therefore safe for the later diagonal-order discussion.

---

## 2. Exact double integration by parts

Let
\[
f(x,y)=\Phi_{s,h}(T-xy),
\]
and for positive integers \(a,b\) define the Abel-regularized cosine coefficient
\[
F_{a,b}=
\int_1^\infty\int_1^\infty
f(x,y)\cos(2\pi ax)\cos(2\pi by)\,dx\,dy.
\]
On the domain \(x,y\\ge1\), the support of \(f\) is bounded because \(xy\\le T+sh\); hence \(F_{a,b}\) is an ordinary finite integral and no Abel factor is needed. The complete-quadrant transform in Section 3 is unbounded in the ratio direction and is the part requiring the Abel prescription.

For an integer frequency \(a\),
\[
\int_1^\infty u(x)\cos(2\pi ax)\,dx
=-\frac{u'(1)}{(2\pi a)^2}
-\frac1{(2\pi a)^2}
\int_1^\infty u''(x)\cos(2\pi ax)\,dx,
\]
whenever the boundary terms at infinity vanish; this applies directly to the compactly supported derivative expressions used here. Applying this successively in \(x\) and \(y\) gives
\[
\boxed{
\begin{aligned}
(2\pi a)^2(2\pi b)^2F_{a,b}
={}& f_{xy}(1,1)\\
&+\int_1^\infty f_{xyy}(1,y)\cos(2\pi by)\,dy\\
&+\int_1^\infty f_{xxy}(x,1)\cos(2\pi ax)\,dx\\
&+\int_1^\infty\int_1^\infty
f_{xxyy}(x,y)\cos(2\pi ax)\cos(2\pi by)\,dx\,dy.
\end{aligned}
}
\tag{2.1}
\]
The derivatives are
\[
f_{xy}(1,1)=-1,
\]
\[
f_{xyy}(1,y)=2\Phi''(T-y)-y\Phi'''(T-y),
\]
\[
f_{xxy}(x,1)=2\Phi''(T-x)-x\Phi'''(T-x),
\]
and
\[
f_{xxyy}(x,y)
=2\Phi''(T-xy)-4xy\Phi'''(T-xy)+(xy)^2\Phi''''(T-xy).
\]

Define
\[
g(r)=\Phi(T-r),\qquad G(r)=(r^2g''(r))''.
\]
Then
\[
G(r)=2\Phi''(T-r)-4r\Phi'''(T-r)+r^2\Phi''''(T-r),
\]
and the double integral in (2.1) is
\[
B^+_{a,b}=
\int_1^\infty\int_1^\infty
G(xy)\cos(2\pi ax)\cos(2\pi by)\,dx\,dy.
\]
The function \(G\) is supported on \([T,T+sh]\).

The two one-dimensional edge functions are supported on \([T,T+sh]\) as well. For \(L=s-3\), their derivatives through order \(L-1=s-4\) vanish at both endpoints, and
\[
\|[2\Phi''(T-\cdot)-(\cdot)\Phi'''(T-\cdot)]^{(L)}\|_1
\le C_s N h^{-L-1},
\]
where \(C_s=\exp(O(s\log s))\) is a safe bound. Repeated integration by parts in the edge variable therefore gives, after summing with the \(a^{-2}b^{-2}\) factors over \(b>qa\),
\[
E_{\rm edge}
\ll C_s N h^{-L-1}q^{-L-1}.
\tag{2.2}
\]
The corner term contributes at most
\[
\sum_{a\ge1}\sum_{b>qa}
\frac1{(2\pi a)^2(2\pi b)^2}
\ll q^{-1}.
\tag{2.3}
\]
These are explicit lower-dimensional corrections, not part of the Bessel bulk.

---

## 3. Complete-positive-quadrant Bessel transform

Define the complete-quadrant coefficient
\[
B^{\rm all}_{a,b}
=\int_0^\infty\int_0^\infty
G(xy)\cos(2\pi ax)\cos(2\pi by)\,dx\,dy,
\]
again with the natural Abel prescription.

Use
\[
x=\sqrt r\,e^{v/2},\qquad y=\sqrt r\,e^{-v/2},
\qquad dx\,dy=\frac12\,dr\,dv.
\]
The product of cosines is half the sum of the matching-sign and opposite-sign cosine phases. Recentring \(v\) at \(\log(b/a)\) for the matching-sign phase, and using the standard Abel integral representations of \(Y_0\) and \(K_0\), yields
\[
\boxed{
B^{\rm all}_{a,b}
=\int_T^{T+sh}G(r)
\left[
\frac12K_0(4\pi\sqrt{abr})
-\frac{\pi}{4}Y_0(4\pi\sqrt{abr})
\right]\,dr.
}
\tag{3.1}
\]
Indeed,
\[
\cos(2\pi ax)\cos(2\pi by)
=\frac12\{\cos(2\pi(ax+by))+\cos(2\pi(ax-by))\},
\]
and the product/ratio substitution has Jacobian \(dx\,dy=\tfrac12\,dr\,dv\), where
\[
x=\sqrt r\,e^{v/2},\qquad y=\sqrt r\,e^{-v/2}.
\]
After recentering \(v\) at \(\log(b/a)\), the matching-sign phase becomes \(z\cosh w\), while the opposite-sign phase becomes \(z\sinh w\), with \(z=4\pi\sqrt{abr}\). The Abel integral identities are
\[
\int_{-\infty}^{\infty}\cos(z\cosh w)\,dw=-\pi Y_0(z),
\qquad
\int_{-\infty}^{\infty}\cos(z\sinh w)\,dw=2K_0(z).
\]
Multiplication by the combined factor \(1/4\) gives (3.1).

### 3.1 Error from replacing \(x,y\ge1\) by \(x,y>0\)

The difference between \(B^+_{a,b}\) and \(B^{\rm all}_{a,b}\) is supported on \(x<1\) or \(y<1\). These regions are disjoint on the support \(xy\ge T>1\).

On \(x<1\), set \(r=xy\), so \(dx\,dy=dr\,dx/x\), with \(0<x<1\). Each exponential sign choice has phase
\[
\pm ax\pm br/x,
\]
whose \(r\)-derivative has magnitude \(b/x\). Integrating by parts \(L\) times in \(r\), with no boundary terms because \(G^{(j)}\) vanishes at both product-window endpoints for \(j<L\), gives
\[
|E_x(a,b)|\le \frac{\|G^{(L)}\|_1}{L(2\pi b)^L}
\int_0^1x^{L-1}\,dx
\ll_L b^{-L}\|G^{(L)}\|_1.
\]
On \(y<1\), use \(x=r/y\) instead; the phase derivative is \(a/y\), giving the analogous bound \(a^{-L}\|G^{(L)}\|_1\).

For \(0\le L\le s-4\), scaling of the transition spline gives
\[
\|G^{(L)}\|_1
\le C_s N^2h^{-L-2}.
\tag{3.2}
\]
Therefore
\[
\boxed{
\sum_{\substack{a\ge1,\ b>qa}}
\frac{|B^+_{a,b}-B^{\rm all}_{a,b}|}{a^2b^2}
\ll_L C_s N^2h^{-L-2}
\left(q^{-1}+q^{-L-1}\right).
}
\tag{3.3}
\]
The \(q^{-1}\) term is the worse one. For any slowly increasing \(s\) with \(L=s-4\), \(h=N^{6/19+o(1)}\), and \(q=N^{1/5+o(1)}\), this is negligible. This justifies the complete-quadrant Bessel kernel for the *high-cone Fourier coefficients* after the explicit corner/edge ledger; it does not identify that frequency cone with the spatial low-side Sladkey region.

---

## 4. Finite-square cone geometry

Let \(X\) be a positive integer and \(r\in[T,T+sh]\). The stationary point of
\[
ax+\frac{br}{x}
\]
is \(x_*=\sqrt{br/a}\), with \(y_*=r/x_*=\sqrt{ar/b}\).

It lies in the spatial square \(x,y\ge X\), equivalently \(X\le x\le r/X\), exactly when
\[
\frac{X^2}{r}\le\frac ba\le\frac r{X^2}.
\]
Hence the slopes whose saddle is in the square for every \(r\) in the window are
\[
\frac{X^2}{T}\le\frac ba\le\frac{T}{X^2}.
\]
The two moving-boundary transition bands have width
\[
\Delta q\asymp\frac{sh}{X^2}.
\]

For product cutoff \(ab\le M\) and slopes \(b/a\asymp q\asymp N^{1/5}\), one has
\[
a\ll\sqrt{M/q}.
\]
The number of integer pairs in either transition band is therefore
\[
\#\mathcal T
\ll \sqrt{M/q}+\frac{sh}{X^2}\frac Mq.
\tag{4.1}
\]
At \(X=N^{2/5}\), \(M=N^{7/19+o(1)}\), \(h=N^{6/19+o(1)}\), and \(q=N^{1/5+o(1)}\),
\[
\boxed{\#\mathcal T=N^{8/95+o(1)}.}
\tag{4.2}
\]
The second term in (4.1) has exponent \(\delta+\rho-1\to-6/19\), so the first term dominates. This corrects the earlier \(N^{2/95}\) count.

---

## 5. Exact leading upper-boundary sum in the far high cone

For fixed \(r\), consider the square integral
\[
I_{a,b}(r)=
\int_X^{r/X}e\!\left(ax+\frac{br}{x}\right)\frac{dx}{x},
\qquad e(t)=e^{2\pi it}.
\]
Put \(t=\log x\) and \(\Psi(t)=2\pi(ax+br/x)\). Choose
\[
Q=\left\lceil\frac{T+sh}{X^2}\right\rceil,\qquad
b=Qa+d,\quad d\ge1,\qquad
\theta(r)=Q-\frac r{X^2}\ge0.
\]
At the upper endpoint \(x=r/X\),
\[
\Psi'=-2\pi X(d+a\theta),
\qquad
e\!\left(\frac{ar}{X}+bX\right)=e(ar/X),
\]
because \(bX\in\mathbb Z\). The first integration-by-parts boundary term at this endpoint is, up to its fixed factor \(i/(2\pi)\),
\[
\frac{e(ar/X)}{X(d+a\theta)}.
\]
For a finite product cutoff \(ab\le M\), put
\[
D_a=\left\lfloor\frac Ma\right\rfloor-Qa.
\]
Only \(a\) with \(D_a\ge1\) occur, and the boundary sum is
\[
\mathcal E_{Q,M}(r)=
\frac{i}{2\pi X}
\sum_{a:D_a\ge1}\frac{e(ar/X)}{a^2}
\sum_{1\le d\le D_a}
\frac1{(Qa+d)^2(d+a\theta(r))}.
\tag{5.1}
\]
The infinite \(d\)-sum below is a convenient majorant and special-function primitive. The finite sum in (5.1) is the difference of two such infinite sums: subtract from the sum starting at \((A,B)=(Qa,a\theta)\) the tail starting at \((A+D_a,B+D_a)\).

The inner sum is exactly evaluable. For \(A=Qa\), \(B=a\theta\), and \(D=A-B=a(Q-\theta)\), partial fractions give
\[
\frac1{(d+A)^2(d+B)}
=-\frac1{D^2(d+A)}
-\frac1{D(d+A)^2}
+\frac1{D^2(d+B)}.
\]
Summing over \(d\ge1\) yields
\[
\boxed{
\sum_{d\ge1}
\frac1{(Qa+d)^2(d+a\theta)}
=
\frac{\psi(Qa+1)-\psi(a\theta+1)}
{a^2(Q-\theta)^2}
-\frac{\zeta(2,Qa+1)}{a(Q-\theta)}.
}
\tag{5.2}
\]
Here \(\psi\) is the digamma function and \(\zeta(s,z)\) is the Hurwitz zeta function. Since \(Q-\theta=r/X^2\asymp q\) and \(0\le\theta\le1+o(1)\),
\[
\boxed{
S_a(\theta):=
\sum_{d\ge1}
\frac1{(Qa+d)^2(d+a\theta)}
\ll \frac{\log(2Qa)}{Q^2a^2}.
}
\tag{5.3}
\]

### 5.1 A candidate \(N^{8/95+o(1)}\) evaluator for the leading boundary term

Assume
\[
X=N^{2/5+o(1)},\quad Q=N^{1/5+o(1)},\quad
h=N^{\delta+o(1)},\quad \delta\to6/19.
\]
The finite product cutoff \(ab\le M\) and \(b=Qa+d\ge Qa+1\) imply
\[
a^2Q+a\le M,\qquad
a\le A_*:=\sqrt{M/Q}=N^{8/95+o(1)}.
\]
Thus there is no \(a\)-tail beyond \(A_*\) in (5.1).

For every occurring \(a\), expand only \(S_a(\theta(r))\), not \(e(ar/X)\). The nearest digamma pole is at \(\theta=-1/a\), so the Taylor parameter is
\[
\eta_*=\frac{A_*sh}{X^2}=N^{-2/5+o(1)}.
\]
A degree-three Taylor expansion has a power-saving remainder. Using the same uniform derivative bound as in (5.3), the crude aggregate bound
\[
E_{\rm Taylor}\ll
C_s\frac{N^2h^{-2}}{XQ^2}\eta_*^4
=N^{-98/95+o(1)}
\]
is sufficient. The remaining integrals are
\[
J_{a,k}=
\int_T^{T+sh}G(r)(r-r_0)^k e(ar/X)\,dr,
\qquad 0\le k\le3,
\]
where \(r_0=T+sh/2\). On each transition piece, the nonexponential factor is a rational polynomial, and its exponential integral is evaluated by the recurrence in Section 5. There are \(A_*=N^{8/95+o(1)}\) values of \(a\), so the leading upper endpoint symbol has candidate cost \(N^{8/95+o(1)}\), conditional on certified special-function evaluation.


## 6. Size of higher angular endpoint symbols

For \(b>Qa\), the logarithmic phase derivative is negative throughout \(X\le x\le r/X\), and
\[
|\Psi'(t)|\ge 2\pi X(d+a\theta)\ge2\pi X.
\]
Moreover, at the upper endpoint,
\[
\frac{\Psi''}{|\Psi'|^2}
=
\frac{ar/X+bX}{2\pi X^2(d+a\theta)^2}
=
\frac{ar}{\pi X^3(d+a\theta)^2}
+\frac1{2\pi X(d+a\theta)},
\]
where in the last display the first term is bounded using \(d+a\theta\ge1\). Thus, uniformly on the square,
\[
\sup_t\frac{\Psi''(t)}{|\Psi'(t)|^2}
\ll \frac{aN}{X^3}+\frac1X.
\]
For \(ab\le M\) and \(b>Qa\), \(a\le\sqrt{M/Q}\). At \(M=N^{7/19+o(1)}\),
\[
\boxed{
\frac{aN}{X^3}+\frac1X
\ll N^{-11/95+o(1)}.
}
\tag{6.1}
\]
The ratio decreases as one moves away from the upper endpoint. This supplies a small parameter for iterating the nonstationary integration-by-parts expansion.

The all-order recurrence and the endpoint-symbol ledger are developed in Section 9. They show that, for the finite cone \(ab\le M\), only the first two correction orders require explicit special-function summation; higher orders and the lower endpoint have power-saving absolute bounds. The remaining certification is the uniform bit-cost of the special-function and polynomial-exponential evaluations.

---

## 7. Conditional high-cone tail balance

For the complete-quadrant Bessel term, the large-\(z\) expansion of \(Y_0(z)\), \(z=4\pi\sqrt{mr}\), has leading oscillatory size \((mr)^{-1/4}\). Combining it with the two Poisson denominators gives a radial sum with coefficient \(D_q(m)m^{-9/4}\), where
\[
D_q(m)=\#\{a\mid m:m\ge qa^2+a\}.
\]
For \(L\le s-4\), scaling gives
\[
\|(G(r)r^{-1/4})^{(L)}\|_1
\ll C_sN^{7/4}h^{-L-2}.
\]
A repeated radial integration-by-parts argument, using the square-root phase derivative \(\asymp\sqrt{m/N}\), suggests the tail bound
\[
E_{\rm tail}(M)
\ll C_s
N^{7/4+L/2}h^{-L-2}M^{-5/4-L/2+\epsilon}.
\tag{7.1}
\]
The full Bessel remainder is handled in §24 by a fixed-order DLMF expansion and absolute summation; it is not necessary to differentiate the Bessel remainder at order \(L=s-4\). The remaining tail estimate is therefore reduced to the finite oscillatory Bessel symbols in §24.2.

If the finite restricted Li-table evaluator costs \(M^{6/7+o(1)}\), balance \(h=N^\delta\), \(M=N^\rho\), and \(L=s-4\) by
\[
\delta=\frac67\rho,\qquad
\frac74+\frac L2-(L+2)\delta-\left(\frac54+\frac L2\right)\rho=0.
\]
This gives
\[
\boxed{
\rho_s=\frac{14s-7}{38s-69},
\qquad
\delta_s=\frac{12s-6}{38s-69}.
}
\tag{7.2}
\]
Hence \(\delta_s\to6/19\), \(\rho_s\to7/19\). Formula (7.2) is only a conditional balance until (7.1), the finite-table bit-cost theorem, and the endpoint ledger are made uniform.

For a diagonal order such as
\[
s(N)=\max\{40,\lfloor\sqrt{\log\log N}\rfloor\},
\]
any constants bounded by \(\exp(O(s\log s))\) are \(N^{o(1)}\), and the \(O(s)\) shifts / pieces are also \(N^{o(1)}\). This makes a slowly growing order plausible. It does not by itself establish uniformity of the Li-table theorem or of every endpoint symbol.

---

## 8. Central-wedge interface remains open

The spatial-square saddle condition is
\[
X^2/r\le b/a\le r/X^2.
\]
The central frequency cone
\[
X^2/T\le b/a\le T/X^2
\]
has its saddle in \(x,y\ge X\) throughout the product window. The exterior cones have their saddle outside the square. The narrow moving-boundary bands have only \(N^{8/95+o(1)}\) modes below \(ab\le M\).

This is geometric information, not yet an exact arithmetic partition of the target. In particular, one must still prove that the central frequency wedge plus its two transition boundaries is exactly the contribution handled by the paired Sladkey square/frontier, with no missing terms or multiplicity. The fact that the saddle maps to the spatial boundary does not establish that identity.

### Next proof obligations

1. Prove the all-order nonstationary expansion for the square integral, including every endpoint symbol and the lower endpoint.
2. Sum all higher upper-endpoint symbols over \(d\) and show they admit the same polylogarithmic / \(N^{1/5+o(1)}\) evaluation as (5.1).
3. Give a certified bit-cost bound for the leading special-function sums and polynomial-exponential integrals.
4. Prove the uniform radial Bessel-symbol estimate needed for (7.1) with \(L=s(N)-4\).
5. Prove the exact central-wedge / paired-Sladkey boundary identity.
6. Only after 1–5, combine the high side with the existing low-side \(N^{4/15+o(1)}\) conditional traversal.

**Bottom line:** the positive-quadrant integration-by-parts reduction and the leading high-cone endpoint sum are genuine analytic simplifications. The \(N^{1/5+o(1)}\) leading-boundary calculation and the \(6/19+o(1)\) high-side balance are promising conditional targets. Neither is presently a proof of a faster end-to-end first-Riesz algorithm.


## 9. Closed recurrence for all angular endpoint symbols

The integration-by-parts expansion in Section 6 has a particularly simple algebraic structure. This is useful because it separates the finitely many endpoint terms that need evaluation from a remainder that can be bounded absolutely.

For \(t=\log x\), put
\[
p=ae^t=ax,\qquad q=bre^{-t}=br/x,\qquad
P=p+q,\qquad D=q-p.
\]
On the far high cone \(b>Qa\), \(D>0\) throughout \(X\le x\le r/X\). The logarithmic derivatives are
\[
P'=-D,\qquad D'=-P,\qquad \Psi'=-2\pi D.
\]
Let
\[
B(t)=\frac1{i\Psi'(t)}=\frac{i}{2\pi D},
\qquad A_0(t)=1,\qquad
A_{n+1}(t)=-\left(A_n(t)B(t)\right)'.
\]
Repeated integration by parts is the exact identity
\[
\boxed{
I_{a,b}(r)=
\sum_{n=0}^{K-1}
\left[A_n(t)B(t)e^{i\Psi(t)}\right]_{t=\log X}^{t=\log(r/X)}
+\int_{\log X}^{\log(r/X)}A_K(t)e^{i\Psi(t)}\,dt.
}
\tag{9.1}
\]

### 9.1 Algebraic form of the coefficients

Induction using \(P'=-D\) and \(D'=-P\) shows that
\[
\boxed{
A_n(t)=
\sum_{\substack{0\le k\le n\\k\equiv n\pmod2}}
C_{n,k}P^kD^{-(n+k)},
}
\tag{9.2}
\]
where \(C_{n,k}\) are rational constants with
\[
\max_k|C_{n,k}|\le (Cn)^n.
\]
Indeed, differentiating \(P^kD^{-(n+k+1)}\) produces only
\[
-kP^{k-1}D^{-(n+k)}
+(n+k+1)P^{k+1}D^{-(n+k+2)},
\]
which has exactly the required form at order \(n+1\).

At the upper endpoint, write \(d_0=d+a\theta\). Then
\[
D=X d_0,\qquad
P=\frac{2ar}{X}+Xd_0.
\]
Expanding \(A_nB\) using (9.2) shows that every upper endpoint symbol is a finite linear combination of
\[
\boxed{
a^j r^jX^{-n-2j-1}(d+a\theta)^{-n-j-1},
\qquad 0\le j\le n.
}
\tag{9.3}
\]
After multiplying by \(a^{-2}(Qa+d)^{-2}\), the \(d\)-sum is
\[
\Sigma_v(a,\theta;D_a)
=
\sum_{1\le d\le D_a}
\frac1{(Qa+d)^2(d+a\theta)^v},
\qquad v=n+j+1.
\tag{9.4}
\]
For \(n\ge1\), \(v\ge2\), so this is absolutely convergent even with \(D_a=\infty\). Partial fractions at the two poles \(d=-Qa\) and \(d=-a\theta\) express (9.4) as a finite combination of digamma / polygamma and Hurwitz-zeta values. For finite \(D_a\), subtract the same formula with both shifts increased by \(D_a\).

### 9.2 Which endpoint orders actually need evaluation?

For \(n\ge1\), the crude bound
\[
\Sigma_v(a,\theta;D_a)
\le (Qa)^{-2}\zeta(v)
\]
gives
\[
E_{n,j}\ll
C_{n,j,s}
N^2h^{-2}Q^{-2}
X^{-n-2j-1}N^j
\sum_{a\le A_*}a^{j-4},
\qquad
A_*=\sqrt{M/Q}=N^{8/95+o(1)}.
\tag{9.5}
\]
At the limiting scales, the exponent is
\[
\frac{54}{95}-\frac25n+\frac15j+
\begin{cases}
0,&0\le j\le2,\\
o(1),&j=3,\\
\frac8{95}(j-3),&j\ge4.
\end{cases}
\tag{9.6}
\]
Since \(j\le n\), every term with \(n\ge3\) has a negative exponent. Thus all upper endpoint symbols of orders \(n\ge3\) are negligible by absolute summation over the finite cone.

The only higher upper endpoint symbols needing explicit evaluation are
\[
(n,j)=(1,0),(1,1),\qquad
(n,j)=(2,0),(2,1),(2,2).
\]
Their sums have \(a\le A_*\); there is no need for the earlier \(N^{39/200}\) cutoff or its artificial high-\(a\) tail. For each symbol, the finite \(d\)-sum is a finite combination of polygamma / Hurwitz-zeta values. Its dependence on \(\theta(r)\) has Taylor parameter at most
\[
\eta_*=\frac{A_*sh}{X^2}=N^{-2/5+o(1)}.
\]
A fixed Taylor degree, followed by polynomial-exponential integration on the \(s\) spline pieces, gives candidate cost \(N^{8/95+o(1)}\) for this finite list, subject to certified special-function evaluation.

### 9.3 The remaining \(K\)-fold integration-by-parts remainder

From (9.2), each monomial in \(A_K\) is \(P^kD^{-(K+k)}\), with \(k\le K\). Since \(D\ge X\), and since \(P/D^2\le\epsilon_0\) with \(\epsilon_0\ge X^{-1}\), each such monomial is at most \(\epsilon_0^kX^{-(K-k)}\le\epsilon_0^K\). The ratio \(P/D^2\) is maximal at the upper endpoint. There,
\[
\frac{P}{D^2}
=
\frac{2ar}{X^3(d+a\theta)^2}
+\frac1{X(d+a\theta)}.
\]
For \(ab\le M\), \(a\le\sqrt{M/Q}=N^{8/95+o(1)}\), hence
\[
\epsilon_0:=\frac{aN}{X^3}+\frac1X
\ll N^{-11/95+o(1)},
\qquad
\sup_t|A_K(t)|\ll C_K\epsilon_0^K.
\tag{9.7}
\]
The \(t\)-interval has length \(O(\log N)\). Summing the remainder over the finite high cone with the Poisson weights gives
\[
E_{\rm rem}
\ll C_{K,s}N^2h^{-2}Q^{-1}
N^{-11K/95+o(1)}\log N.
\]
At \(h=N^{6/19+o(1)}\), choosing \(K=11\) makes the exponent
\[
2-\frac{12}{19}-\frac15-\frac{121}{95}
=-\frac2{19}.
\]
Thus the \(K=11\) nonstationary remainder is negligible, assuming the elementary derivative induction in (9.2) is carried through with its stated constants.

### 9.4 Lower endpoint \(x=X\)

At the lower endpoint,
\[
\frac{br/X}{aX}=\frac{br}{aX^2}\gg N^{2/5},
\]
so \(P\asymp D\asymp br/X\). The \(n\)-th lower boundary symbol is therefore
\[
O_n\left((X/(br))^{n+1}\right).
\]
The worst one is \(n=0\). Its phase is \(e(br/X)\), and one integration by parts in \(r\) gains \(X/b\). Repeating \(k\) times and using
\[
\left\|\left(\frac{G(r)}r\right)^{(k)}\right\|_1
\ll C_sN h^{-k-2}
\]
gives
\[
E_{\rm lower}
\ll C_s X^{k+1}Q^{-(k+2)}N h^{-k-2}.
\]
At the limiting exponents this is
\[
N^{\,1+\frac{k}{5}-(k+2)\frac6{19}+o(1)}.
\]
For \(k=4\) the exponent is \(-9/95\). Thus four radial integrations by parts make the lower endpoint negligible. Higher lower-endpoint symbols have additional powers of \(X/(br)\) and are smaller.

### 9.5 Scope

Sections 9.1–9.4 give a plausible complete finite-cone endpoint ledger: only the leading symbol and the first two corrections require explicit summation; orders three and higher, the \(K=11\) interior remainder, and the lower endpoint have power-saving bounds.

This still does not prove the central-wedge / paired-Sladkey identity, the radial Bessel-tail theorem, or the certified bit-cost of the special-function sums. The \(N^{8/95+o(1)}\) endpoint cost is a conditional arithmetic-operation estimate, not an end-to-end algorithmic result.


## 10. Exact strip/square decomposition of the mixed-derivative transform

For each \(r\in[T,T+sh]\), define the matching-sign kernels
\[
J_\infty(a,b;r)=\int_0^\infty
e\!\left(ax+\frac{br}{x}\right)\frac{dx}{x},
\qquad
J_X(a,b;r)=\int_X^{r/X}
e\!\left(ax+\frac{br}{x}\right)\frac{dx}{x}.
\]
These are understood with Abel regularization where needed. Since \(r\ge T>X^2\),
\[
\boxed{
J_\infty-J_X
=
\int_0^X e\!\left(ax+\frac{br}{x}\right)\frac{dx}{x}
+
\int_{r/X}^{\infty}
e\!\left(ax+\frac{br}{x}\right)\frac{dx}{x}.
}
\tag{10.1}
\]
This is an exact identity: the difference between the complete-quadrant and square transforms is precisely the two spatial strips.

The stationary point is
\[
x_*=\sqrt{\frac{br}{a}},\qquad y_*=\sqrt{\frac{ar}{b}}.
\]
It lies in the square iff
\[
X^2/r\le b/a\le r/X^2.
\]
Consequently:

- if \(b/a<X^2/(T+sh)\), the saddle lies in the left strip for every \(r\) in the transition window;
- if \(b/a>(T+sh)/X^2\), it lies in the right strip for every \(r\);
- if \(X^2/T<b/a<T/X^2\), it lies in the square for every \(r\), so both strip integrals in (10.1) are nonstationary;
- the two remaining slope intervals are the narrow moving-boundary transition bands counted in (4.1).

Thus the central cone is not a missing-frequency region: it is the region where the complete and square integrals have the same interior saddle, and their difference is represented entirely by nonstationary strip integrals. The exterior cones are precisely where the saddle belongs to one of the strips.

This is the exact geometric content behind the proposed spatial/frequency split. It is not yet the desired Sladkey interface theorem: the lower-order boundary terms from applying Poisson / integration by parts on the square still have to be identified with the exact root-half decomposition and its paired frontier. In particular, a stationary-point location argument is not a proof that the central cone is already evaluated by the existing recursion.

### Suggested next lemma

Prove a uniform summed estimate for the two nonstationary strip integrals in (10.1) on the strict central cone, with the transition bands kept separate. Then compare the square-side axis and boundary terms to the exact S2+S3 decomposition in notes/4-15_initial_strip_reciprocal_weyl.md. This is the local analytic/geometric statement needed to turn the saddle correspondence into an exact low/high interface.


## 11. Exact zero-frequency axes and one-dimensional boundary rows

The positive-quadrant half-line Poisson formula also has zero-frequency terms. They can be evaluated exactly and should not be obtained by taking \(a\to0\) or \(b\to0\) in (3.1).

For a sufficiently smooth compactly supported function on \([1,\infty)^2\), tensoring the one-dimensional half-line identity
\[
\sum_{n\ge1}u(n)
=\frac12u(1)+\int_1^\infty u(x)\,dx
+2\sum_{k\ge1}\int_1^\infty u(x)\cos(2\pi kx)\,dx
\]
gives, with \(f(x,y)=\Phi(T-xy)\),
\[
\begin{aligned}
\sum_{m,n\ge1}f(m,n)
={}&\frac14 f(1,1)
+\frac12\int_1^\infty f(1,y)\,dy
+\frac12\int_1^\infty f(x,1)\,dx\\
&+\iint_{x,y\ge1}f(x,y)\,dx\,dy\\
&+\sum_{k\ge1}\int_1^\infty f(1,y)\cos(2\pi ky)\,dy\\
&+\sum_{k\ge1}\int_1^\infty f(x,1)\cos(2\pi kx)\,dx\\
&+2\sum_{k\ge1}F_{k,0}
+2\sum_{k\ge1}F_{0,k}
+4\sum_{a,b\ge1}F_{a,b}.
\end{aligned}
\tag{11.1}
\]
The formula is valid here for fixed sufficiently large \(s\); the finite support on \(x,y\ge1\) and \(C^{s-1}\) regularity give absolute convergence of the needed Fourier series.

Define
\[
A(u)=\int_{-\infty}^{u}\Phi(v)\,dv,\qquad
H(x)=\Phi(T-x),\qquad
J(x)=\frac{A(T-x)}x.
\]
Then
\[
\int_1^\infty f(x,y)\,dy=J(x),
\qquad
\iint_{x,y\ge1}f(x,y)\,dx\,dy
=\int_1^\infty J(x)\,dx.
\]
By symmetry, \(F_{k,0}=F_{0,k}=\int_1^\infty J(x)\cos(2\pi kx)\,dx\).

Apply one-dimensional half-line Poisson separately to \(H\) and \(J\). The one-dimensional boundary terms and the two cosine boundary rows in (11.1) combine to
\[
\sum_{n\ge1}H(n)-\frac14H(1),
\]
while the zero-frequency double integral and the two nonzero axes combine to
\[
2\sum_{n\ge1}J(n)-J(1)-\int_1^\infty J(x)\,dx.
\]
Therefore the full two-dimensional formula simplifies to
\[
\boxed{
\sum_{m,n\ge1}\Phi(T-mn)
=
B(T)+2C(T)-A(T-1)-I(T)
+4\sum_{a,b\ge1}F_{a,b},
}
\tag{11.2}
\]
where
\[
B(T)=\sum_{n\ge1}\Phi(T-n)-\frac14\Phi(T-1),
\]
\[
C(T)=\sum_{n\ge1}\frac{A(T-n)}n,
\qquad
I(T)=\int_1^\infty\frac{A(T-x)}x\,dx.
\]

The primitive \(A\) has the exact form
\[
\boxed{
A(u)=\frac{u^2}{2}-\kappa_s h^2\quad(u\ge0),
\qquad
A(u)=0\quad(u\le-sh),
\qquad
\kappa_s=\frac{(s-1)(3s+2)}{24}.
}
\tag{11.3}
\]
Indeed,
\[
A(0)=\frac{h^2}{(s+1)!}\sum_{j=0}^s c_jj^{s+1}
=-\kappa_s h^2.
\]

For integer \(T>1\), all three terms in (11.2) are explicit:
\[
\boxed{
B(T)=\frac{T(T-1)}2-\frac{T-1}{4}
+\sum_{r=1}^{sh-1}\Phi(-r),
}
\tag{11.4}
\]
\[
\boxed{
C(T)=
\left(\frac{T^2}{2}-\kappa_s h^2\right)H_T
-\frac{3T^2-T}{4}
+\sum_{r=1}^{sh-1}\frac{A(-r)}{T+r},
}
\tag{11.5}
\]
and
\[
\boxed{
\begin{aligned}
I(T)={}&
\left(\frac{T^2}{2}-\kappa_s h^2\right)\log T
-T(T-1)+\frac{T^2-1}{4}\\
&+\int_{-sh}^{0}\frac{A(u)}{T-u}\,du.
\end{aligned}
}
\tag{11.6}
\]
Here \(H_T=\sum_{n=1}^T1/n\).

### 11.1 Exact evaluation cost of the axes

The transition functions \(\Phi(-r)\) and \(A(-r)\) are polynomials of degree at most \(s\) and \(s+1\), respectively, on each of the \(s\) intervals
\[
-jh\le -r\le -(j-1)h.
\]
Since \(h\) is an integer, the sums in (11.4) and (11.5) split into \(s\) integer intervals.

- The sum of \(\Phi(-r)\) is evaluated by Faulhaber polynomials.
- On each interval, divide the polynomial \(P(r)\) representing \(A(-r)\) by \(T+r\):
  \[
  P(r)=(T+r)Q(r)+P(-T).
  \]
  The quotient sum is a Faulhaber sum; the remainder is a harmonic-number difference.
- The transition integral in (11.6) is evaluated by the same polynomial division, with the remainder producing a logarithm of the interval endpoints.

Thus for fixed \(s\), the entire zero-frequency / one-dimensional-boundary contribution (11.2) is computable using \(\operatorname{poly}(s)\) rational operations, harmonic numbers, and logarithms. For slowly growing \(s(N)=N^{o(1)}\), this axis cost is still \(N^{o(1)}\) in the arithmetic model, with the corresponding precision / bit-size ledger to be supplied in an implementation.

This closes the axis algebra exactly. It does not close the nonzero-frequency central wedge or the uniform high-cone radial tail.


## 12. The central frequency wedge is a nonstationary spatial strip

This section gives a more concrete route to the central-wedge interface. The key is to use the exact *spatial* partition before applying Poisson, rather than trying to identify the central frequency wedge with the Sladkey recursion by stationary-point intuition alone.

Let \(X\) be an integer with \(X^2<T\), and write
\[
\mathcal S_\Phi(T)=\sum_{x,y\ge1}\Phi(T-xy).
\]
Partition the positive lattice into
\[
\mathcal Q_X=\{x,y\ge X\},\quad
\mathcal L_X=\{x<X,\ y\ge X\},\quad
\mathcal L_X^\top=\{x\ge X,\ y<X\},\quad
\mathcal O_X=\{x,y<X\}.
\]
Symmetry gives the exact identity
\[
\boxed{
\mathcal S_\Phi(T)=
\mathcal S_{\mathcal Q_X}(T)+2\mathcal S_{\mathcal L_X}(T)
+\mathcal S_{\mathcal O_X}(T).
}
\tag{12.1}
\]
On the overlap, \(xy<X^2<T\), so \(\Phi(T-xy)=T-xy\). Hence
\[
\boxed{
\mathcal S_{\mathcal O_X}(T)
=(X-1)^2T-\left(\frac{X(X-1)}2\right)^2.
}
\tag{12.2}
\]
This identity is exact for the compact-transition kernel, not merely for the unsmoothed target.

The square term \(\mathcal S_{\mathcal Q_X}\) is the natural object to compare with the residual Farey/Sladkey recursion. The exact identification with the repository's \(S_2+S_3\) root-half pieces (including reflection and diagonal conventions) must still be proved; (12.1) isolates precisely what that comparison must establish.

### 12.1 Mixed-derivative transform of one strip

After the two-variable integration by parts, the mixed-derivative kernel on the strip \(x\ge X,\ 1\le y<X\) is
\[
\boxed{
B^{\rm strip}_{a,b}
=
\int_T^{T+sh}G(r)
\int_1^X
e\!\left(\frac{ar}{y}+by\right)\frac{dy}{y}\,dr.
}
\tag{12.3}
\]
Indeed, put \(r=xy\), so \(dx\,dy=dr\,dy/y\). Since \(r\ge T>X^2\), the condition \(x=r/y\ge X\) is automatic on \(1\le y<X\).

The phase in \(y\) is
\[
\varphi(y)=\frac{ar}{y}+by,
\qquad
y_*=\sqrt{\frac{ar}{b}}.
\]
Thus:
- if \(b/a>(T+sh)/X^2\), the saddle is inside the strip for every \(r\) in the transition interval;
- if \(b/a<T/X^2\), the saddle is outside the strip for every \(r\);
- the moving transition band has width \(sh/X^2\).

The first region is the outer cone handled by the restricted Bessel/Li table after exchanging the labels \(a,b\). The second is the central wedge, but its strip integral is nonstationary and can be handled separately.

### 12.2 Exact partition of central modes into a thin boundary band and a far-central part

Set
\[
Q_-=\left\lfloor\frac{T}{X^2}\right\rfloor,\qquad
R=T-Q_-X^2,\qquad 0\le R<X^2,
\]
and
\[
Q_+=\left\lceil\frac{T+sh}{X^2}\right\rceil.
\]
The two integers differ by \(O(1)\), since \(sh<X^2\) for the chosen exponents. Use the finite product cutoff \(ab\le M\), with \(M=N^{7/19+o(1)}\), and put
\[
A_*=\sqrt{M/Q_-}=N^{8/95+o(1)}.
\]

The *far-central region* is
\[
1\le b\le Q_-a-1.
\]
The remaining modes with \(Q_-a\le b\le Q_+a\) form a rounded/moving-boundary band. In this band \(ab\le M\) and \(b\ge Q_-a\) imply \(a\le A_*\). Since \(Q_+-Q_-=O(1)\), the number of such modes is
\[
\boxed{
\#\mathcal T_{\rm boundary}
\ll (Q_+-Q_-+1)\sum_{a\le A_*}a
\ll A_*^2=N^{16/95+o(1)}.
}
\tag{12.4}
\]
This includes the exact stationary-endpoint resonances \(aT=bX^2\) and all moving Fresnel modes; no coprimality assumption on \(X,T\) is needed.

For far-central modes, put \(u=r-T\). Then
\[
ar-bX^2=(aT-bX^2)+au,
\]
and
\[
aT-bX^2=aR+(Q_-a-b)X^2\ge X^2.
\tag{12.5}
\]
Thus the logarithmic phase derivative in \(y\) never vanishes on \(1\le y\le X\), and its endpoint gap at \(y=X\) is uniformly at least \(X\). The outer cone \(b>Q_+a\) has its saddle in the strip for every \(r\) in the window, and is the cone used for the restricted Li table.

### 12.3 Large-\(a\) far-central modes: integrate in the product variable

For fixed \(y\), the phase in (12.3) is linear in \(r\), with derivative \(a/y\ge a/X\). Integrating by parts \(L\) times in \(r\) and then integrating \(y\) gives
\[
|B^{\rm strip}_{a,b}|
\ll_{L,s}
N^2h^{-L-2}\frac{X^L}{a^L},
\qquad L\le s-4.
\tag{12.6}
\]
The bound uses
\[
\|G^{(L)}\|_1\ll C_sN^2h^{-L-2},
\qquad
\int_1^X y^{L-1}\,dy\ll X^L.
\]
Summing with the Poisson weights \(a^{-2}b^{-2}\), and using
\(\sum_{b\le Qa}b^{-2}\le\zeta(2)\), gives for \(a>A_0=N^{3/20}\)
\[
E_{\rm far,large\ a}
\ll C_sN^2h^{-L-2}X^L A_0^{-L-1}.
\]
At \(X=N^{2/5}\), \(h=N^{6/19+o(1)}\), and \(L=20\), the exponent is
\[
2-\frac{22\cdot6}{19}+20\cdot\frac25-21\cdot\frac3{20}
=-\frac{37}{380}<0.
\]
So this large-\(a\) part is absolutely negligible, with a fixed number of integrations by parts.

### 12.4 Small-\(a\) far-central modes: sum the boundary symbols before enumerating \(b\)

For \(a\le A_0=N^{3/20}\), the phase in \(y\) is nonstationary with logarithmic derivative gap at least \(X\). At \(y=X\), write
\[
k=aT-bX^2,\qquad
D=\frac{k+au}{X},\qquad
P=\frac{a(T+u)+bX^2}{X}.
\]
For the far-central region, \(k\ge X^2\), and
\[
\frac{P}{D^2}\ll\frac{aN}{X^3}+\frac1X
\ll N^{-1/20+o(1)}.
\tag{12.7}
\]
The all-order recurrence of Section 9 therefore applies, now with the logarithmic variable \(\log y\). Truncating after \(K=30\) terms gives a remainder bounded by
\[
C_{s,K}N^2h^{-2}N^{-K/20+o(1)}=o(1).
\]
Only finitely many upper/lower endpoint symbols remain.

At the upper endpoint \(y=X\), each symbol is a finite sum of terms with factors
\[
b^{-2}(k+au)^{-v}
=b^{-2}\big(a(T+u)-bX^2\big)^{-v},
\]
times a polynomial in \(a,b,T+u,X\). For fixed \(a\), the \(b\)-range is
\[
1\le b\le B_a,\qquad
B_a=\min\!\left(Qa-1,\left\lfloor\frac Ma\right\rfloor\right).
\]
Put
\[
c_a(u)=\frac{a(T+u)}{X^2}.
\]
Then
\[
k+au=X^2(c_a(u)-b),\qquad c_a(u)-B_a\ge1.
\]
Partial fractions reduce every finite sum
\[
\sum_{b=1}^{B_a}\frac{P(b)}{b^2(c_a(u)-b)^v}
\]
to harmonic numbers, generalized harmonic numbers, and polygamma values at \(c_a(u)\) and \(c_a(u)-B_a\). These are explicit one-dimensional special-function expressions; they do not require enumerating the \(b\)-values.

The \(u\)-variation of \(c_a\) over the transition interval is
\[
\Delta c_a=\frac{a sh}{X^2}
\le \frac{A_0sh}{X^2}
=N^{-1/3+o(1)}.
\]
A fixed Taylor degree therefore suffices for every endpoint symbol. The remaining integrals are polynomial-exponential moments
\[
\int_T^{T+sh}G(r)(r-r_0)^j e(ar/X)\,dr
\]
or their lower-endpoint counterparts; each is evaluated piecewise by the recurrence in Section 5. Since there are only \(A_0=N^{3/20}\) choices of \(a\) and \(K=30\) is fixed, the candidate arithmetic-operation cost for the small-\(a\) far-central symbols is
\[
\boxed{N^{3/20+o(1)}.}
\tag{12.8}
\]
This estimate is conditional on writing out the finite partial-fraction formulas for every \(K=30\) endpoint symbol and certifying their special-function evaluation. The lower endpoint \(y=1\) has phase \(e(ar+b)=e(ar)\); its product-variable frequency is \(a\), so it has stronger radial oscillation and can be included in the same finite symbol ledger.

### 12.5 Central-wedge cost target and what this accomplishes

Equations (12.4), (12.6), and (12.8) suggest that the central strip contribution can be handled within
\[
N^{16/95+o(1)}+N^{3/20+o(1)}
\]
operations, both below \(N^{4/15}\). This is materially better than treating the central wedge as a generic Li-table sum.

The remaining assembly is now explicit:

1. evaluate the spatial square term \(\mathcal S_{\mathcal Q_X}\) with the paired Sladkey/Farey recursion, after proving its exact equality with the corresponding \(S_2+S_3\) pieces;
2. evaluate the outer strip cone by the restricted \(M^{6/7+o(1)}\) Li table, with the square-side endpoint corrections of Sections 5 and 9;
3. evaluate the central strip with the near-boundary enumeration and far-central endpoint sums above;
4. evaluate the axes and overlap by Sections 11 and (12.2);
5. combine with the exact short divisor correction in (1.1), and charge the radial Bessel tail (7.1).

The spatial partition is exact. The far-central exponent bounds are conditional on completing the finite endpoint-symbol ledger. The near-boundary count is exact, but evaluating each moving-saddle mode with certified precision still requires the incomplete-Fresnel routine. The strip Poisson formula also has one-dimensional boundary terms at \(y=1,X\); these must be included in the explicit edge ledger. The exact identification of \(\mathcal S_{\mathcal Q_X}\) with the repository's Sladkey residual, and the uniform radial Li-table theorem, remain open. Therefore the overall \(N^{6/19+o(1)}\) remains a conditional target, not a proved end-to-end algorithm.


## 13. Exact identification of the spatial square with the Sladkey \(S_2+S_3\) region

This is an exact finite-lattice identity, not a stationary-phase correspondence. It resolves the reflection/diagonal convention that was left open at the end of Section 12.

Let
\[
m=\lfloor\sqrt N\rfloor,\qquad L=X-1,\qquad
\mathfrak w_N(x,y)=N+1-xy,
\]
with \(1\le X\le m\). Define the root-half region
\[
\mathcal H_X=
\{(x,y)\in\mathbb Z_{>0}^2:
X\le x\le m,\ xy\le N\}.
\]
The Lean theorem
\[
\texttt{weightedS1\_add\_weightedS2\_add\_weightedS3\_eq\_sqrtHalfRegion}
\]
together with the exact initial-column identity identifies the complement of the initial columns:
\[
\boxed{
S_2(N,X)+S_3(N,X)
=\sum_{(x,y)\in\mathcal H_X}\mathfrak w_N(x,y).
}
\tag{13.1}
\]
Here \(S_2\) is the diagonal-line lower portion of each root-half column and \(S_3\) is the complementary interval above that line. The pointwise partition is exact, including the diagonal-line endpoint: \(S_2\) ends at \(y=\lfloor N/m\rfloor+m-x\), and \(S_3\) begins at the next integer \(y=\lfloor N/m\rfloor+m-x+1\).

Now define the lower cross-rectangle and high square:
\[
\mathcal B_X=\{(x,y):X\le x\le m,\ 1\le y<X\},
\]
\[
\mathcal D_X=\{(x,y):X\le x\le m,\ X\le y\le m\}.
\]
Because \(x,y\le m\) implies \(xy\le m^2\le N\), every point in these rectangles is admissible; there are no product cutoffs inside them. Removing \(\mathcal B_X\) from \(\mathcal H_X\) leaves exactly the part of the spatial high square with \(x\le m\):
\[
\mathcal H_X\setminus\mathcal B_X
=\{(x,y):X\le x\le m,\ y\ge X,\ xy\le N\}.
\]
Every pair with \(x,y\ge X\) and \(xy\le N\) has at least one coordinate at most \(m\), since \((m+1)^2>N\). The two reflected root halves therefore cover the high square, with intersection exactly \(\mathcal D_X\). Thus
\[
\boxed{
\sum_{\substack{x,y\ge X\\xy\le N}}\mathfrak w_N(x,y)
=
2\big(S_2(N,X)+S_3(N,X)-B_X(N)\big)-D_X(N),
}
\tag{13.2}
\]
where \(B_X,D_X\) are the weighted sums over \(\mathcal B_X,\mathcal D_X\).

The cross-rectangle and high-square corrections are elementary. Put
\[
r=m-X+1,\qquad
U=\sum_{x=X}^m x=\frac{m(m+1)-(X-1)X}{2},
\qquad
V=\sum_{y=1}^{X-1}y=\frac{X(X-1)}2.
\]
Then
\[
\boxed{
B_X(N)=(X-1)r(N+1)-UV,
\qquad
D_X(N)=r^2(N+1)-U^2.
}
\tag{13.3}
\]
The low overlap square from (12.2) is
\[
O_X(N)=(X-1)^2(N+1)-V^2.
\tag{13.4}
\]

Since the initial columns are the disjoint union of the low overlap square and one spatial strip,
\[
S_1(N,X)=O_X(N)+L_X(N),
\]
the full positive-lattice target has the exact spatial decomposition
\[
\boxed{
R_1(N)=2S_1(N,X)-O_X(N)
+2(S_2(N,X)+S_3(N,X)-B_X(N))-D_X(N).
}
\tag{13.5}
\]
Equivalently,
\[
R_1(N)=2(S_1+S_2+S_3)
-\big(O_X+2B_X+D_X\big).
\]
The parenthesized correction is exactly the root diagonal square:
\[
\boxed{
O_X(N)+2B_X(N)+D_X(N)
=m^2(N+1)-\left(\frac{m(m+1)}2\right)^2
=\texttt{weightedDiagonalSquare}(N).
}
\tag{13.6}
\]
This agrees with the existing reflection formula
\[
\texttt{weightedEvaluate}=2\,\texttt{weightedHalfRegion}
-\texttt{weightedDiagonalSquare}
\]
in WeightedTop.lean / WeightedTarget.lean.

### Consequence for the analytic split

For the *unsmoothed ramp portion* \(xy\le N\), the spatial square term in Section 12 is exactly the existing Sladkey residual, with only the explicit rectangles \(B_X,D_X\) to correct. Both have closed forms (13.3). The initial-column ramp term \(S_1\) splits into the overlap \(O_X\) and the two symmetric strips, again with \(O_X\) explicit.

The compact-transition kernel has an additional band \(N<xy<N+sh\). It is not part of \(S_2+S_3\); its spatial allocation is given separately in Section 14. Thus the *combinatorial ramp interface* is closed, while the smoothed interface also requires the short transition-factor ledger.

What remains open is analytic and algorithmic:

1. certify the finite restricted Li-table bit-cost and query construction;
2. finish the combined strip/square endpoint and precision ledger, including uniformity for \(s=s(N)\);
3. combine the short divisor correction (1.1), the strip/square transform, and the existing low-side cost into one end-to-end complexity theorem.

The identity (13.5) is exact regardless of the proposed Fourier method. It should be formalized directly from the existing Lean theorem and the two rectangle formulas before being used in any complexity theorem.


## 14. Exact allocation of the short Riesz transition band

The distinction in Section 13 matters because
\[
\Phi_{s,h}(T-xy)=
\begin{cases}
N+1-xy,&xy\le N,\\
\Phi_{s,h}(-(xy-N-1)),&N+1\le xy\le N+sh,\\
0,&xy>N+sh.
\end{cases}
\]
Thus
\[
\boxed{
\sum_{x,y\ge1}\Phi_{s,h}(T-xy)
=
R_1(N)+
\sum_{r=1}^{sh-1}\Phi_{s,h}(-r)d(N+1+r).
}
\tag{14.1}
\]
This is the same exact short correction as (1.1), with \(T=N+1\).

For sufficiently large \(N\), \(X^2<N+1\). Hence no transition-band pair can have both coordinates \(<X\). For each \(k=N+1+r\), define
\[
d_{\rm hh}(k;X)
=\#\{a\mid k:X\le a\le k/X\},
\]
and
\[
d_{\rm lh}(k;X)
=\#\{a\mid k:1\le a<X\}.
\]
Every factor pair \(xy=k\) belongs to exactly one of:
- high-high: \(x,y\ge X\), counted by \(d_{\rm hh}(k;X)\);
- low-high: exactly one coordinate is \(<X\), counted by \(2d_{\rm lh}(k;X)\).

There is no low-low case because \(xy<X^2<k\). Therefore
\[
\boxed{
d(k)=d_{\rm hh}(k;X)+2d_{\rm lh}(k;X).
}
\tag{14.2}
\]

Consequently the transition correction itself splits exactly:
\[
\boxed{
\begin{aligned}
C_{\rm hh}(N;X)
&=\sum_{r=1}^{sh-1}
\Phi_{s,h}(-r)\,d_{\rm hh}(N+1+r;X),\\
C_{\rm lh}(N;X)
&=2\sum_{r=1}^{sh-1}
\Phi_{s,h}(-r)\,d_{\rm lh}(N+1+r;X),\\
C_{\rm hh}+C_{\rm lh}
&=\sum_{r=1}^{sh-1}\Phi_{s,h}(-r)d(N+1+r).
\end{aligned}
}
\tag{14.3}
\]
Once the short interval factorizations of \(N+2,\ldots,N+sh\) have been obtained for the global finite-difference correction, both restricted divisor counts in (14.2) are obtained by filtering the divisor list at \(X\) and \(k/X\). There is no second factorization problem. The arithmetic cost is therefore no larger than the existing short correction factorization cost, plus \(O(sh)\) divisor-filter operations; its expected \(N^{\delta+o(1)}\) cost remains conditional on the same factorization oracle used for (1.1).

This is the exact way to combine the spatial partition with the higher-Riesz lift:
- use (13.2)–(13.6) for the ramp portion \(xy\le N\);
- allocate the compact-transition band by (14.2)–(14.3);
- subtract the full transition correction (14.1) as required by the finite-difference identity.

Thus the smoothed high-square contribution is the unsmoothed Sladkey high square plus \(C_{\rm hh}\), while the two strips receive \(C_{\rm lh}\). The transition correction is not silently absorbed into the \(S_2+S_3\) formulas.


## 15. Central-strip all-order recurrence and the small/large-\(a\) split

This section makes the central far-cone calculation in §12.3–12.4 more explicit. It is the same nonstationary recurrence as §9, but with the spatial variable \(y\in[1,X]\).

For one sign choice, the strip phase is
\[
\Psi(y;r)=2\pi\left(\frac{ar}{y}+by\right).
\]
Put \(t=\log y\), \(p=by\), \(q=ar/y\), \(P=p+q\), \(D=q-p\). Then
\[
P'=-D,\qquad D'=-P,\qquad \Psi'=-2\pi D.
\]
For the strict far-central modes \(b\le Q_-a-1\), where
\[
Q_-=\left\lfloor T/X^2\right\rfloor,\quad
R=T-Q_-X^2,
\]
we have at the upper endpoint \(y=X\)
\[
D(X)=\frac{aT-bX^2+au}{X}
=\frac{aR+(Q_-a-b)X^2+au}{X}\ge X,
\qquad u=r-T\ge0.
\]
The gap increases as \(y\) decreases, so \(D(y)\ge X\) throughout \(1\le y\le X\). The opposite-sign phase \(ar/y-by\) is also nonstationary, with an even larger derivative gap.

The same recurrence
\[
B(t)=\frac1{i\Psi'(t)}=\frac{i}{2\pi D(t)},\qquad
A_0=1,\qquad A_{n+1}=-(A_nB)'
\]
therefore gives an exact \(K\)-step endpoint expansion for the central strip integral. Its coefficients again have the form
\[
A_n(t)=\sum_{\substack{0\le j\le n\\j\equiv n\ (2)}}
C_{n,j}P(t)^jD(t)^{-(n+j)},
\qquad |C_{n,j}|\le(Cn)^n.
\]

### 15.1 Large \(a\): product-variable integration

For fixed \(y\), the phase \(ar/y+by\) is linear in \(r\), with derivative \(a/y\ge a/X\). Integrating by parts \(L\) times in \(r\) gives
\[
|B^{\rm strip}_{a,b}|
\ll_{L,s}
\|G^{(L)}\|_1\frac{X^L}{a^L}
\ll C_sN^2h^{-L-2}\frac{X^L}{a^L},
\qquad L\le s-4.
\]
After inserting the Poisson weights \(a^{-2}b^{-2}\), summing \(b\le Q_-a\) by \(\sum b^{-2}\le\zeta(2)\), and summing \(a>A_0\), one obtains
\[
\boxed{
E_{\rm strip,large}
\ll C_sN^2h^{-L-2}X^L A_0^{-L-1}.
}
\tag{15.1}
\]
With \(A_0=N^{3/20}\), \(L=20\), \(X=N^{2/5}\), \(h=N^{6/19+o(1)}\), the exponent is \(-37/380+o(1)\). This part is absolutely negligible.

### 15.2 Small \(a\): a uniform nonstationary endpoint parameter

For \(a\le A_0=N^{3/20}\), at the upper endpoint \(y=X\), write
\[
k=aT-bX^2\ge X^2,\qquad
D=\frac{k+au}{X},\qquad
P=\frac{a(T+u)+bX^2}{X}.
\]
Then
\[
\frac{P}{D^2}
=
\frac{X(a(T+u)+bX^2)}{(k+au)^2}
\ll\frac{aN}{X^3}
\ll N^{-1/20+o(1)}.
\tag{15.2}
\]
The ratio decreases as \(y\) moves into the interval. Hence the \(K\)-step remainder after \(K=30\) integrations by parts is bounded, after summing the Poisson weights, by
\[
C_{s,K}N^2h^{-2}N^{-K/20+o(1)}=o(1).
\]
Only the finitely many endpoint symbols \(n<K\) remain.

### 15.3 Exact summation over the central \(b\)-range

Fix \(a\le A_0\) and put
\[
B_a=\min\left(Q_-a-1,\left\lfloor M/a\right\rfloor\right),
\qquad
c_a(u)=\frac{a(T+u)}{X^2}.
\]
At \(y=X\),
\[
k+au=X^2(c_a(u)-b),\qquad c_a(u)-B_a\ge1.
\]
Each endpoint symbol is a finite linear combination of sums
\[
\sum_{b=1}^{B_a}
\frac{P_{n,j}(a,b,u)}{b^2(c_a(u)-b)^v},
\]
where \(P_{n,j}\) is a polynomial of degree bounded in terms of the fixed truncation order \(K\), and \(v\ge1\).

Partial fractions in \(b\) reduce these to:
- Faulhaber sums of polynomial powers of \(b\);
- ordinary/generalized harmonic sums from \(b^{-j}\);
- finite polygamma differences from \((c_a-b)^{-j}\).

The nearest pole \(c_a-b=0\) lies at distance at least one from the summation interval. As \(u\) ranges over \([0,sh]\), the parameter moves by
\[
\Delta c_a=\frac{a sh}{X^2}
\le\frac{A_0sh}{X^2}
=N^{-1/3+o(1)}.
\]
Therefore a fixed Taylor degree gives a power-saving uniform approximation to each special-function coefficient. The phase at the upper endpoint is \(e(ar/X+bX)=e(ar/X)\), since \(bX\in\mathbb Z\). The remaining \(r\)-integrals are polynomial-exponential moments on the \(s\) transition pieces.

At the lower endpoint \(y=1\), the phase is \(e(ar+b)=e(ar)\). Moreover,
\[
\frac{b}{ar}\le\frac{Q_-}{r}\ll N^{-4/5},
\]
so the rational endpoint symbols can be expanded uniformly in \(b/(ar)\); the finite sums in \(b\) again reduce to power sums and harmonic numbers.

There are \(A_0=N^{3/20}\) possible \(a\)'s and a fixed number of endpoint symbols. Thus the small-\(a\) central-strip endpoint calculation has candidate cost
\[
\boxed{N^{3/20+o(1)}.}
\tag{15.3}
\]
This remains conditional on writing out the finite partial-fraction coefficients for all \(K=30\) symbols and certifying their polygamma / polynomial-exponential evaluations.

### 15.4 Scope of the central-strip estimate

The transition band \(Q_-a\le b\le Q_+a\) is not covered by this nonstationary expansion; it is the \(N^{16/95+o(1)}\) finite set in (12.4) and must be evaluated with the incomplete Fresnel profile. The outer cone \(b>Q_+a\) is handled by the restricted high-cone Bessel/Li table. The zero axes are handled by §11.

Consequently, the central strip has a plausible total cost below \(N^{4/15+o(1)}\):
\[
N^{16/95+o(1)}+N^{3/20+o(1)},
\]
provided the finite special-function endpoint ledger is certified. This is an arithmetic-operation estimate for the central strip, not a proof of the global high-side algorithm.


## 16. Exact mixed-derivative identity for the finite/infinite spatial strip

The central strip is
\[
\mathcal L_X=\{(x,y):1\le x<X,\ y\ge X\}.
\]
Use the closed integration interval \([1,X]\) with the trapezoidal endpoint convention; the integer sum over \(1,\ldots,X-1\) is obtained by the endpoint correction \(\tfrac12(g(1)-g(X))\). For positive integer frequencies \(a,b\), define
\[
F^{\rm strip}_{a,b}
=\int_1^X\int_X^\infty
f(x,y)\cos(2\pi ax)\cos(2\pi by)\,dy\,dx,
\qquad f(x,y)=\Phi(T-xy).
\]
Two integrations by parts in the finite \(x\)-interval and two in the half-line \(y\)-interval give the exact identity
\[
\begin{aligned}
(2\pi a)^2(2\pi b)^2F^{\rm strip}_{a,b}
={}&-f_{xy}(X,X)+f_{xy}(1,X)\\
&-\int_X^\infty
\big(f_{xyy}(X,y)-f_{xyy}(1,y)\big)
\cos(2\pi by)\,dy\\
&+\int_1^X f_{xxy}(x,X)\cos(2\pi ax)\,dx\\
&+\int_1^X\int_X^\infty
f_{xxyy}(x,y)\cos(2\pi ax)\cos(2\pi by)\,dy\,dx.
\end{aligned}
\tag{16.1}
\]
Because \(xX\le X^2<T\) on \(1\le x\le X\), the kernel is exactly affine there:
\[
f_{xy}(x,X)=-1,\qquad f_{xxy}(x,X)=0.
\]
The first two terms and the \(y=X\) edge therefore vanish. The remaining one-dimensional edge functions are
\[
e_1(y)=2\Phi''(T-y)-y\Phi'''(T-y),
\]
\[
e_X(y)=2X\Phi''(T-Xy)-X^2y\Phi'''(T-Xy).
\]
They are supported respectively on
\[
T\le y\le T+sh,\qquad
T/X\le y\le(T+sh)/X.
\]
For \(L\le s-4\), the correct derivative scales are
\[
\|e_1^{(L)}\|_1\ll C_sNh^{-L-1},
\qquad
\|e_X^{(L)}\|_1\ll C_sNX^Lh^{-L-1}.
\tag{16.2}
\]
The extra \(X^L\) in the second estimate is essential: the \(e_X\) transition is compressed to width \(sh/X\). The first edge is negligible after summing its \(b^{-2}\)-weighted Fourier coefficients:
\[
\sum_{b\ge1}b^{-2}
\left|\int e_1(y)\cos(2\pi by)\,dy\right|
\ll C_sNh^{-L-1}.
\]
For the compressed edge, retain modes through
\[
B=\left\lceil\frac Xh\,N^{(3/5+A)/(L+1)}\right\rceil,
\]
where \(A>0\) is any fixed desired tail-saving exponent. For \(b>B\), \(L\) integrations by parts give
\[
\sum_{b>B}b^{-2}
\left|\int e_X(y)\cos(2\pi by)\,dy\right|
\ll C_sNX^Lh^{-L-1}B^{-L-1}
\ll C_sN^{-A}.
\]
Here \(X=N^{2/5+o(1)}\), \(h=N^{6/19+o(1)}\), and \(L=s-4\to\infty\), so
\[
B=N^{8/95+o(1)}.
\]
For \(b\le B\), each integral is a finite sum of polynomial-exponential integrals on the \(s\) transition pieces of \(e_X\); it is evaluated by the same recurrence used in Sections 5 and 9. The compressed boundary therefore has candidate cost \(N^{8/95+o(1)}\), rather than being discarded by an invalid \(X\)-independent derivative bound. The double integral in (16.1) is exactly the mixed-derivative strip kernel in (12.3), with
\[
f_{xxyy}(x,y)=G(xy).
\]
Thus the positive-positive strip transform is reduced to the central-strip oscillatory integral plus two explicit one-dimensional transition edges. The (x=1) edge is negligible for slowly increasing (s); the compressed (x=X) edge is retained through (B=N^{8/95+o(1)}) frequencies and has that candidate evaluation cost, conditional on certified polynomial-exponential evaluation.

The other three sign combinations in the cosine product are handled by the same formula after changing signs in the phases; the derivative identities and edge supports are unchanged.

---

## 17. Exact zero-axis evaluation for the spatial strip

The two zero-frequency axes of the strip can also be evaluated without a two-dimensional oscillatory sum. Use the primitive
\[
A(u)=\int_{-\infty}^u\Phi(v)\,dv
=
\begin{cases}
u^2/2-\kappa_s h^2,&u\ge0,\\
0,&u\le-sh,
\end{cases}
\]
with its piecewise-polynomial transition on \([-sh,0]\).

### 17.1 Integrating the long \(y\)-direction first

For fixed integer \(1\le x<X\),
\[
J_X(x)=\int_X^\infty\Phi(T-xy)\,dy
=\frac{A(T-Xx)}x.
\]
Since \(Xx<X^2<T\), this is exactly
\[
\boxed{
J_X(x)=
\frac{T^2/2-\kappa_sh^2}{x}
-TX+\frac{X^2x}{2}.
}
\tag{17.1}
\]
Therefore its sum over the small-coordinate columns is
\[
\boxed{
\sum_{x=1}^{X-1}J_X(x)
=
\left(\frac{T^2}{2}-\kappa_sh^2\right)H_{X-1}
-TX(X-1)
+\frac{X^2(X-1)X}{4}.
}
\tag{17.2}
\]
This is the exact zero-frequency contribution in the long direction. The associated \(x\)-cosine axis terms combine with it by the finite-interval Poisson formula, so no separate high-frequency evaluation of \(J_X\) is required.

### 17.2 Integrating the short \(x\)-direction first

For fixed \(y\ge X\), define
\[
K_X(y)=\int_1^X\Phi(T-xy)\,dx
=\frac{A(T-y)-A(T-Xy)}y.
\tag{17.3}
\]
Its integer sum over \(y\ge X\) is explicitly decomposed into the following ranges (all endpoints rounded by the indicated floor/ceiling convention):

1. **Both arguments nonnegative**, \(X\le y\le T/X\). Here the \(-\kappa_sh^2\) constants cancel and
   \[
   \boxed{
   K_X(y)=T(X-1)-\frac{X^2-1}{2}\,y.
   }
   \tag{17.4}
   \]
   Its sum is a Faulhaber polynomial.

2. **First moving transition**, \(T/X<y<(T+sh)/X\). This interval has length \(sh/X<1\), so it contains at most one integer. Its contribution is either zero or one explicit evaluation of (17.3) using the transition polynomial for \(A(T-Xy)\).

3. **Only the first primitive remains active**, \((T+sh)/X\le y\le T\). Here \(A(T-Xy)=0\) and \(A(T-y)\) is quadratic, so
   \[
   \boxed{
   K_X(y)=
   \frac{T^2/2-\kappa_sh^2}{y}
   -T+\frac y2.
   }
   \tag{17.5}
   \]
   Its sum is a harmonic-number difference plus first-power sums.

4. **Final transition**, \(T<y<T+sh\). Here
   \[
   K_X(y)=\frac{A(T-y)}y.
   \]
   Split this interval into the \(s\) subintervals on which \(A(T-y)\) is a polynomial of degree \(s+1\). Divide each polynomial by \(y\); the quotient sums by Faulhaber and the remainder by a harmonic-number difference.

5. For \(y\ge T+sh\), \(K_X(y)=0\).

Consequently,
\[
\boxed{
\sum_{y\ge X}K_X(y)
}
\]
is computable with \(\operatorname{poly}(s)\) rational operations, harmonic numbers, and at most one exceptional transition sample near \(T/X\). The endpoint half-weights at \(x=1,X\) are given by the same explicit primitive \(A\) and are likewise elementary.

The zero-frequency axis in the \(x\)-direction is handled by (17.2); the zero-frequency axis in the \(y\)-direction is handled by (17.3)–(17.5). Thus the strip's axes do not require a new power-sized computation. The remaining analytic work is the nonzero/nonzero strip transform (16.1), whose central far-cone part is treated conditionally in §15 and whose moving-saddle band is counted in §12.2.


### 17.3 The finite Poisson endpoint rows are explicit lattice sums

For completeness, the endpoint terms in the tensor half-line / finite-interval Poisson formula can be recombined by one-dimensional Poisson summation into the actual boundary rows of the strip. These are all elementary.

At \(x=1\),
\[
\boxed{
\sum_{y\ge X}\Phi(T-y)
=
\frac{(T-X)(T-X+1)}2
+\sum_{r=1}^{sh-1}\Phi(-r).
}
\tag{17.6}
\]
The first term is the affine ramp over \(X\le y\le T\); the second is the \(s\)-piece transition sum.

At \(x=X\), put \(q_X=\lfloor T/X\rfloor\) and
\[
r_X=X(q_X+1)-T,\qquad 0\le r_X<X.
\]
Since \(sh<X\), at most one integer \(y\) lies in the transition band \(T<Xy<T+sh\). Thus
\[
\boxed{
\sum_{y\ge X}\Phi(T-Xy)
=
\sum_{y=X}^{q_X}(T-Xy)
+\mathbf 1_{\,0<r_X<sh}\Phi(-r_X).
}
\tag{17.7}
\]
The first sum is an arithmetic progression and the second is at most one transition value.

At \(y=X\), every \(1\le x<X\) satisfies \(Xx<T\), so
\[
\boxed{
\sum_{x=1}^{X-1}\Phi(T-Xx)
=(X-1)T-\frac{X^2(X-1)}2.
}
\tag{17.8}
\]
The corner values \(f(1,X)\) and \(f(X,X)\) are just \(T-X\) and \(T-X^2\), respectively.

Applying the one-dimensional Poisson identity to the boundary functions shows that the endpoint half-weights, boundary cosine rows, and corner terms in the tensor formula combine to the half-weighted versions of (17.6)–(17.8). Therefore they require only arithmetic progressions and the already-present \(s\)-piece transition sums; they do not introduce another oscillatory two-dimensional cost.

Together, §§16–17 account for the central strip's nonzero/nonzero mixed transform, its zero axes, and its finite/infinite boundary rows. The only still-conditional part of its nonzero/nonzero transform is the finite special-function evaluation of the far-central endpoint symbols in §15 and the incomplete-Fresnel evaluation of the \(N^{16/95+o(1)}\) moving-saddle modes in §12.2.


## 18. Lean target for the exact high-square / Sladkey identity

The repository already contains the exact ingredients in
DirichletDivisor/Sladkey/WeightedTop.lean:

- weightedS1_eq_nestedSum;
- weightedS2_eq_diagonalSum;
- weightedS3_eq_nestedSum;
- weightedS1_add_weightedS2_add_weightedS3_eq_sqrtHalfRegion;
- weightedDiagonalSquare_eq_squareBoxSum.

The finite-set theorem should be formalized independently of the asymptotic argument. A clean helper definition is
\[
\operatorname{wRect}(N,a,b,c,d)
=\sum_{x\in[a,b]}\sum_{y\in[c,d]}(N+1-xy),
\]
with integer casts as in the existing weightedS1/2/3.

Set \(m=\operatorname{Nat.sqrt}N\), assume \(1\le X\le m\), and abbreviate
\[
S_{23}= \operatorname{weightedS2}(N,X,m,N/m)
+\operatorname{weightedS3}(N,X,m,1,N/m).
\]
The first theorem target is
\[
\boxed{
S_{23}
=
\sum_{x=X}^{m}\sum_{y=1}^{\lfloor N/x\rfloor}(N+1-xy).
}
\tag{18.1}
\]
A short proof is to take weightedS1_add_weightedS2_add_weightedS3_eq_sqrtHalfRegion, rewrite weightedS1 by weightedS1_eq_nestedSum, and split the outer Finset.Icc 1 m at \(X-1\).

Next define the lower cross-rectangle and high overlap square:
\[
B_X=\operatorname{wRect}(N,X,m,1,X-1),\qquad
D_X=\operatorname{wRect}(N,X,m,X,m).
\]
Since \(x,y\le m\) implies \(xy\le m^2\le N\), there is no product filter in either rectangle. The rectangle formulas are exactly
\[
B_X=(X-1)(m-X+1)(N+1)
-\left(\sum_{x=X}^{m}x\right)\left(\sum_{y=1}^{X-1}y\right),
\]
\[
D_X=(m-X+1)^2(N+1)
-\left(\sum_{x=X}^{m}x\right)^2.
\]
These follow from Finset.sum_mul and the first-power-sum formula already used by weightedP1.

The final high-square theorem target is
\[
\boxed{
\sum_{\substack{X\le x,y\\xy\le N}}(N+1-xy)
=2(S_{23}-B_X)-D_X.
}
\tag{18.2}
\]
Use the involution \((x,y)\mapsto(y,x)\): every high-square pair has \(x\le m\) or \(y\le m\), because \((m+1)^2>N\); the intersection is precisely \([X,m]^2\). This is a finite Finset inclusion-exclusion proof.

Finally, combining (18.2) with the analogous split of weightedS1 into the low overlap square and one strip gives
\[
\boxed{
R_1(N)
=2(S_1+S_2+S_3)-\operatorname{weightedDiagonalSquare}(N).
}
\tag{18.3}
\]
The last equality is already the content of the existing reflection theorem, but writing the two intermediate rectangle identities makes the spatial high-square interpretation explicit.

**Implementation advice.** Add a new WeightedSpatialCut.lean importing WeightedTop.lean, prove (18.1) first, then the two rectangle closed forms, then (18.2). Avoid introducing a new recursive object: this is pure finite-set algebra. This theorem package is ready for Lean formalization, but it has not been added to the Lean project or locally built in this pass.

---

## 19. Radial Bessel-tail integration by parts with explicit recurrence

This section supplies the repeated-integration-by-parts mechanism behind the conditional tail estimate in §7.1.

Let
\[
A_m(r)=G(r)r^{-1/4},\qquad
\lambda_m(r)=4\pi\sqrt{mr},\qquad
q_m(r)=\frac1{i\lambda_m'(r)}
=\frac{\sqrt r}{2\pi i\sqrt m}.
\]
Define
\[
A_{m,0}=A_m,\qquad
A_{m,j+1}=-(q_m A_{m,j})'.
\]
Then for every integer \(L\le s-4\),
\[
\boxed{
\int_T^{T+sh}A_m(r)e^{i\lambda_m(r)}\,dr
=
\int_T^{T+sh}A_{m,L}(r)e^{i\lambda_m(r)}\,dr.
}
\tag{19.1}
\]
All boundary terms vanish: \(G^{(j)}(T)=G^{(j)}(T+sh)=0\) for \(0\le j<L\), because \(G=(r^2g'')''\) and the transition kernel matches its linear/zero extensions through derivative order \(s-1\).

### 19.1 Coefficient expansion and derivative norm

Repeated use of the product rule gives
\[
A_{m,L}(r)=
\sum_{k=0}^{L}c_{L,k}(r)A_m^{(k)}(r),
\]
where
\[
|c_{L,k}(r)|
\le (CL)^{2L}m^{-L/2}N^{k-L/2},
\qquad T\le r\le T+sh.
\tag{19.2}
\]
To see the scale, each of the \(L\) recurrence steps contributes one factor \(q_m\asymp N^{1/2}m^{-1/2}\). If \(k\) derivatives land on \(A_m\), the remaining \(L-k\) derivatives land on factors \(r^{1/2}\); each such derivative costs \(N^{-1}\). The number of product-rule terms and their integer coefficients are bounded by \((CL)^{2L}\).

The spline scaling gives, uniformly for \(0\le k\le L\),
\[
\boxed{
\|A_m^{(k)}\|_{L^1([T,T+sh])}
\le C_sN^{7/4}h^{-k-2}.
}
\tag{19.3}
\]
Indeed \(G\) is dominated by \(r^2\Phi''''(T-r)\), whose \(k\)-th derivative has pointwise scale \(N^2h^{-k-3}\); multiplication by \(r^{-1/4}\) and integration over a length-\(O(sh)\) interval gives (19.3), with all polynomial-in-\(s\) factors absorbed into \(C_s\).

Combining (19.2) and (19.3), and using \(h<N\), yields
\[
\boxed{
\|A_{m,L}\|_1
\le
C_s(CL)^{2L}
N^{7/4}h^{-2}
\left(\frac{\sqrt{N/m}}{h}\right)^L.
}
\tag{19.4}
\]
This is the desired radial oscillatory gain. It is important that the terms with \(k<L\) are no larger than the \(k=L\) scale: their ratio contains \((h/N)^{L-k}\le1\).

### 19.2 Summing the product tail

The leading \(Y_0\) Bessel term, after the two cosine-Poisson denominators, has coefficient bounded by
\[
C\,D_q(m)m^{-9/4}
\]
with
\[
D_q(m)=\#\{a\mid m:m\ge qa^2+a\}\le d(m).
\]
Thus (19.4) gives
\[
\begin{aligned}
E_{\rm tail}(M)
&\ll C_s(CL)^{2L}N^{7/4}h^{-2-L}N^{L/2}
\sum_{m>M}d(m)m^{-9/4-L/2}\\
&\ll C_s(CL)^{2L}
N^{7/4+L/2}h^{-L-2}
M^{-5/4-L/2+\epsilon}.
\end{aligned}
\]
The elementary divisor bound \(d(m)\ll_\epsilon m^\epsilon\) is sufficient for the second line.

Therefore the exponent balance in (7.2) is supported by an explicit integration-by-parts recurrence. For the diagonal choice \(s(N)=\lfloor\sqrt{\log\log N}\rfloor\) and \(L=s-4\),
\[
\log\big(C_s(CL)^{2L}\big)=O(s\log s)=o(\log N),
\]
so the recurrence constants are \(N^{o(1)}\).

**Updated status after §24.** Section 24 extends the radial recurrence to every fixed Bessel asymptotic symbol and bounds the residual Bessel remainder absolutely. No derivatives of the Bessel remainder at order \(L=s-4\) are required. The high-cone radial Bessel tail is therefore covered, conditional on the finite Li-table cutoff and the common endpoint/error ledger.


## 20. Closed finite formulas for all endpoint denominator sums

The upper-endpoint symbols in Sections 9 and 15 reduce to finite sums with two shifted denominator factors. The required partial fractions can be written explicitly for arbitrary fixed orders, so no term-by-term enumeration of the inner index is necessary.

Let \(A>B\ge0\), \(\Delta=A-B\), \(D\ge1\), and \(v\ge1\) be integers (the same identities hold for real \(A,B\) with \(\Delta>0\)). Define
\[
S_v(A,B;D)=
\sum_{d=1}^{D}\frac1{(d+A)^2(d+B)^v},
\]
and
\[
H^{(j)}(z;D)=\sum_{d=1}^{D}(d+z)^{-j}.
\]
Partial fractions at the poles \(d=-A\) and \(d=-B\) give the exact identity
\[
\boxed{
\begin{aligned}
S_v(A,B;D)
={}&(-1)^v\left[
\Delta^{-v}H^{(2)}(A;D)
+v\Delta^{-v-1}H^{(1)}(A;D)
\right]\\
&+\sum_{j=1}^{v}
(-1)^{v-j}(v-j+1)\Delta^{-(v-j+2)}
H^{(j)}(B;D).
\end{aligned}
}
\tag{20.1}
\]
For example, when \(v=1\),
\[
\frac1{(d+A)^2(d+B)}
=
-\frac1{\Delta(d+A)^2}
-\frac1{\Delta^2(d+A)}
+\frac1{\Delta^2(d+B)},
\]
which agrees with (5.2) after summing.

Each shifted harmonic sum is a standard special-function difference:
\[
H^{(1)}(z;D)=\psi(z+D+1)-\psi(z+1),
\]
and, for \(j\ge2\),
\[
H^{(j)}(z;D)=
\zeta(j,z+1)-\zeta(j,z+D+1).
\]
Thus (20.1) evaluates the finite product-cutoff endpoint sum with \(O(v)\) digamma/Hurwitz-zeta terms.

For the central-strip endpoint sums, the other common shape is
\[
T_v(c;B)=\sum_{b=1}^{B}\frac1{b^2(c-b)^v},
\qquad c-B>0.
\]
Expanding at the two poles \(b=0,c\) gives
\[
\boxed{
\begin{aligned}
T_v(c;B)
={}&c^{-v}H_B^{(2)}
+v c^{-v-1}H_B\\
&+\sum_{j=1}^{v}
(v-j+1)c^{-(v-j+2)}
\sum_{b=1}^{B}(c-b)^{-j}.
\end{aligned}
}
\tag{20.2}
\]
Here
\[
\sum_{b=1}^{B}(c-b)^{-1}=\psi(c)-\psi(c-B),
\]
and, for \(j\ge2\),
\[
\sum_{b=1}^{B}(c-b)^{-j}
=\zeta(j,c-B)-\zeta(j,c).
\]
Consequently \(T_v(c;B)\) is also a finite combination of harmonic, digamma, and Hurwitz-zeta values.

If an endpoint symbol has a polynomial numerator \(P(d)\) or \(P(b)\) of degree \(D_0\), expand the numerator around one pole:
\[
P(d)=\sum_{j=0}^{D_0}p_j(d+A)^j,
\qquad
P(b)=\sum_{j=0}^{D_0}\tilde p_j(c-b)^j.
\]
Each summand reduces to the same formula with one denominator exponent shifted by an integer. Polynomial quotient terms are ordinary Faulhaber sums. For fixed endpoint truncation order \(K\), both the numerator degree and denominator exponent are \(O(K)\); the resulting number of special-function terms is \(O(K^2)\), independent of \(N,M,Q\).

### Consequence

This makes the “sum over \(d\) / sum over \(b\) before evaluating” step in Sections 9, 12, and 15 an explicit symbolic algorithm:

1. expand the endpoint numerator in powers around one pole;
2. apply (20.1) or (20.2) to each term;
3. Taylor-expand the resulting special-function coefficients only in the slowly varying transition parameter;
4. integrate the remaining polynomial-exponential moments on the \(s\) spline pieces.

The algebraic endpoint reduction is therefore closed at every fixed integration-by-parts order. The remaining implementation obligation is a certified interval evaluator for the finite list of digamma, polygamma, Hurwitz-zeta, and polynomial-exponential values, with a precision ledger uniform in the diagonal choice \(s(N)\). The existence of the closed formulas does not itself prove that bit-cost.


## 21. Certified polylogarithmic evaluation of the endpoint special functions

The finite endpoint formulas in §20 require only digamma values and Hurwitz zeta values
\[
\psi(z),\qquad \zeta(j,z),\quad j\ge2,
\]
at positive rational arguments \(z\ge1\) of \(O(\log N)\) bit length. These admit a uniform certified interval algorithm with polylogarithmic bit complexity.

Fix a desired absolute error \(N^{-B}\), where \(B>0\) is fixed. Choose
\[
L_0=\lceil C_B\log N\rceil,\qquad
p=\lceil c_B\log N\rceil,
\]
with \(C_B\) sufficiently large compared with \(c_B\), as specified below.

### 21.1 Hurwitz zeta

Use the exact shift identity
\[
\zeta(j,z)=\sum_{n=0}^{L_0-1}(z+n)^{-j}
+\zeta(j,z+L_0).
\]
For \(w=z+L_0\), Euler–Maclaurin gives
\[
\begin{aligned}
\zeta(j,w)
={}&\frac{w^{1-j}}{j-1}+\frac12w^{-j}\\
&+\sum_{\ell=1}^{p}
\frac{B_{2\ell}}{(2\ell)!}
(j)_{2\ell-1}w^{-j-2\ell+1}
+R_{p,j}(w),
\end{aligned}
\tag{21.1}
\]
where \((j)_k=j(j+1)\cdots(j+k-1)\), and the periodic-Bernoulli remainder satisfies
\[
\boxed{
|R_{p,j}(w)|
\le
\frac{2\zeta(2p)}{(2\pi)^{2p}}
\frac{(j)_{2p}}{j+2p-1}
w^{-j-2p+1}.
}
\tag{21.2}
\]
For fixed \(j\), Stirling's inequality shows that the right side is at most
\[
\left(\frac{C p}{w}\right)^{2p}
\]
for an absolute \(C\), once \(p\ge2\). Since \(w\ge L_0\), choose \(C_B/c_B\) sufficiently large so that
\[
(Cp/L_0)^{2p}\le N^{-B-3}.
\]
The finite shift sum has \(O(\log N)\) terms.

### 21.2 Digamma

The shift identity is
\[
\psi(z)=\psi(z+L_0)-\sum_{n=0}^{L_0-1}\frac1{z+n}.
\]
For \(w=z+L_0\), use
\[
\psi(w)=\log w-\frac1{2w}
-\sum_{\ell=1}^{p}
\frac{B_{2\ell}}{2\ell\,w^{2\ell}}
+\mathcal R_p(w).
\]
For positive \(w\), the Euler–Maclaurin remainder obeys
\[
|\mathcal R_p(w)|
\le
\frac{|B_{2p+2}|}{(2p+2)w^{2p+2}}
\le
\left(\frac{Cp}{w}\right)^{2p+2}.
\tag{21.3}
\]
The same choice of \(L_0,p\), with a larger absolute \(C_B/c_B\) if necessary, makes this at most \(N^{-B-3}\).

### 21.3 Bit complexity and interval certification

The shifted arguments are rational with \(O(\log N)\)-bit numerator and denominator. The finite shift sums in §21.1–21.2 have \(O(\log N)\) rational terms. The Bernoulli coefficients through order \(2p=O(\log N)\) have \(O(p\log p)\) bits, and the rational powers of \(w^{-1}\) have polynomial-in-\(\log N\) bit length.

The only transcendental in these expressions is \(\log w\). Reduce \(w=2^k u\), \(1\le u<2\), and use
\[
\log u=2\sum_{n=0}^{J-1}
\frac{v^{2n+1}}{2n+1}+\mathcal E_J,
\qquad
v=\frac{u-1}{u+1},\quad |v|\le\frac13,
\]
with
\[
|\mathcal E_J|
\le
\frac{2|v|^{2J+1}}{(2J+1)(1-v^2)}.
\]
The same series with \(u=2\) gives \(\log2\), and
\(\log w=k\log2+\log u\). Taking \(J=O(\log N)\) gives a rational interval of width \(N^{-B-2}\).

All additions, multiplications, divisions, and powers can be performed with outward-rounded dyadic intervals at \(P=O(\log N)\) bits plus \(O(\log\log N)\) guard bits per accumulated operation; if the endpoint Taylor coefficients are subsequently multiplied by a polynomial-sized prefactor, increase the working precision by the corresponding fixed multiple of \(\log N\). The total number of arithmetic operations is \(O((\log N)^2)\), and the bit lengths remain \((\log N)^{O(1)}\).

Therefore, for every fixed \(B\) and fixed maximum order \(J_0\), all values
\[
\psi(z),\qquad \zeta(j,z),\quad 2\le j\le J_0,
\]
at positive rational \(z\ge1\) of \(O(\log N)\) bits can be enclosed to absolute error \(N^{-B}\) in \((\log N)^{O(1)}\) bit operations.

### 21.4 Scope and remaining special functions

This closes the special-function subroutine needed for the *finite endpoint denominator sums* in §§9, 12, 15, and 20. It does not yet certify the incomplete Fresnel integrals in the moving-saddle band, the incomplete-gamma values arising in the radial polynomial-exponential integrals, or the interval errors in the restricted Li table. Those should be treated with separate uniform routines rather than folded into this claim.


## 22. Certified polylogarithmic incomplete-Fresnel evaluation

The moving-saddle transition in §§4 and 12 uses
\[
\mathfrak F(\eta)=2\sqrt2\,e(1/8)
\int_0^\eta e(-u^2)\,du,
\qquad e(t)=e^{2\pi it},
\qquad \eta\ge0.
\]
For every fixed \(B,C>0\), and \(0\le\eta\le N^C\), this function can be enclosed to absolute error \(N^{-B}\) with \((\log N)^{O(1)}\) bit operations.

### 22.1 Small and moderate arguments: the entire power series

Since
\[
e(-u^2)=\exp(-2\pi i u^2),
\]
termwise integration gives
\[
\boxed{
\int_0^\eta e(-u^2)\,du
=
\sum_{n=0}^{K-1}
\frac{(-2\pi i)^n\eta^{2n+1}}{n!(2n+1)}
+R_K(\eta).
}
\tag{22.1}
\]
For \(x=2\pi\eta^2\), the tail is bounded by
\[
\boxed{
|R_K(\eta)|
\le
\frac{\eta e^x x^K}{(2K+1)K!}.
}
\tag{22.2}
\]
Choose a fixed \(C_0>0\). If \(\eta^2\le C_0\log N\), take \(K=C_1\log N\), with \(C_1\) sufficiently large in terms of \(B,C_0\). Stirling's bound \(K!\ge(K/e)^K\) then makes (22.2) at most \(N^{-B-2}\).

### 22.2 Large arguments: an exact tail recurrence

Let
\[
I_k(\eta)=\int_\eta^\infty e(-u^2)u^{-2k}\,du
\]
with the standard Abel interpretation. Since
\[
\frac{d}{du}e(-u^2)=-4\pi i u\,e(-u^2),
\]
one integration by parts gives the exact recurrence
\[
\boxed{
I_k(\eta)=
-\frac{i}{4\pi}\eta^{-2k-1}e(-\eta^2)
+\frac{i(2k+1)}{4\pi}I_{k+1}(\eta).
}
\tag{22.3}
\]
For \(K\ge1\),
\[
|I_K(\eta)|
\le\int_\eta^\infty u^{-2K}\,du
=\frac{\eta^{1-2K}}{2K-1}.
\]
Iterating (22.3) \(K\) times therefore gives an explicit \(K\)-term asymptotic expansion for \(I_0\), with remainder
\[
\boxed{
|R^{\rm tail}_K(\eta)|
\le
\frac{(2K-3)!!}{(4\pi)^K}\eta^{1-2K}.
}
\tag{22.4}
\]
Use the exact Fresnel limit
\[
\int_0^\infty e(-u^2)\,du=\frac{e(-1/8)}{2\sqrt2}
\]
to recover
\[
\int_0^\eta e(-u^2)\,du
=\frac{e(-1/8)}{2\sqrt2}-I_0(\eta).
\]
If \(\eta^2\ge C_0\log N\), choose \(K=C_1\log N\). Stirling's bound for \((2K-3)!!\) shows that (22.4) is at most
\[
\eta\left(\frac{C K}{\eta^2}\right)^K.
\]
Taking \(C_0\) sufficiently large compared with \(C_1\) makes this \(O(N^{-B-2})\), uniformly for \(\eta\le N^C\).

### 22.3 Bit cost

The two regimes overlap at \(\eta^2=C_0\log N\). In the first regime, (22.1) uses \(O(\log N)\) terms. In the second, (22.3) also uses \(O(\log N)\) terms. The phase \(e(-\eta^2)\) and the powers of \(\eta\) are evaluated with outward-rounded dyadic intervals. Since \(\eta\le N^C\), \(O(\log N)\) working precision plus a fixed multiple of \(\log N\) guard bits suffices for absolute error \(N^{-B}\). The recurrence coefficients have \(O(K\log K)\) bits, so all intermediate interval widths and bit lengths are polynomial in \(\log N\).

Therefore the incomplete-Fresnel multiplier in the moving-saddle band has a certified polylogarithmic evaluator on the full polynomial range of its argument. Combined with the refined canonical-band count \(N^{12/95+o(1)}\) from §23.10 (and the (N^{8/95+o(1)}) exact moving-crossing count), this removes the Fresnel evaluation cost as a power-of-(N) obstruction.

This section only certifies the Fresnel profile itself. It does not certify the error term in the incomplete stationary-phase approximation that replaces the original finite angular integral by this profile; that uniform saddle-expansion remainder still has to be summed over the transition modes.


## 23. Uniform endpoint stationary phase from an exact quadratic coordinate

The transition integral in §§12 and 15 admits an exact Morse coordinate. This removes the need to invoke an unspecified uniform stationary-phase theorem.

For
\[
I_{a,b}(r)=\int_1^X e\!\left(\frac{ar}{y}+by\right)\frac{dy}{y},
\qquad e(t)=e^{2\pi it},
\]
put
\[
\Lambda=\sqrt{abr},\qquad
u=\sqrt{by}-\sqrt{\frac{ar}{y}}.
\]
Then
\[
u^2=\frac{ar}{y}+by-2\sqrt{abr},
\qquad
\frac{du}{d\log y}
=\frac12\left(\sqrt{by}+\sqrt{\frac{ar}{y}}\right)
=\frac12\sqrt{4\Lambda+u^2}.
\]
Consequently
\[
\boxed{
I_{a,b}(r)=
e(2\Lambda)
\int_{u_1(r)}^{u_X(r)}
\frac{2e(u^2)}{\sqrt{4\Lambda+u^2}}\,du,
}
\tag{23.1}
\]
where the endpoints are the particularly simple algebraic expressions
\[
\boxed{
u_1(r)=\sqrt b-\sqrt{ar},\qquad
u_X(r)=\sqrt{bX}-\sqrt{\frac{ar}{X}}.
}
\tag{23.2}
\]
This is an exact identity for every \(a,b,r>0\). In particular, the Fresnel profile is not guessed: it is the leading term in the exact transformed amplitude.

### 23.1 Uniform scale in the endpoint band

Let
\[
Q=\frac{N}{X^2}\asymp N^{1/5},\qquad
M=N^{7/19+o(1)},\qquad
ab\le M.
\]
Every mode for which \(u_X(r)\) is \(O(N^{1/10})\) for some
\(r\in[T,T+sh]\) has
\[
b\asymp aQ,\qquad
a\le A_*:=\sqrt{M/Q}=N^{8/95+o(1)}.
\]
Uniformly on such modes,
\[
\boxed{
\Lambda=\sqrt{abr}\asymp aN^{3/5}\ge N^{3/5}.
}
\tag{23.3}
\]
Also
\[
u_1(r)=\sqrt b-\sqrt{ar}
=-\sqrt{ar}\,(1+o(1)),
\]
so \(|u_1(r)|\gg N^{1/2}\), far beyond the local saddle scale.

Choose the canonical cutoff
\[
R=N^{1/10}.
\]
For the endpoint band \(|u_X(r)|\le 3R\),
\[
\frac{(3R)^2}{4\Lambda}\ll N^{-2/5}.
\tag{23.4}
\]
Thus the exact amplitude in (23.1) has the uniform binomial expansion
\[
\boxed{
\frac{2}{\sqrt{4\Lambda+u^2}}
=
\Lambda^{-1/2}
\sum_{j=0}^{J-1}
\binom{-1/2}{j}\left(\frac{u^2}{4\Lambda}\right)^j
+\mathcal R_J(u,\Lambda),
}
\tag{23.5}
\]
with
\[
|\mathcal R_J(u,\Lambda)|
\le C_J\Lambda^{-1/2}
\left(\frac{u^2}{\Lambda}\right)^J
\quad(|u|\le3R).
\]
Integrating over an interval of length \(O(R)\), the local angular-integral error is
\[
\boxed{
E_{\rm local}
\ll C_J\Lambda^{-1/2}R
\left(\frac{R^2}{\Lambda}\right)^J
\ll C_JN^{-1/5-2J/5}a^{-J-1/2}.
}
\tag{23.6}
\]
For any fixed target power \(N^{-B}\), a fixed \(J=J(B)\) makes the *weighted sum* of these errors negligible. Indeed, \[
\|G\|_1\ll C_sN^2h^{-2}
=N^{26/19+o(1)}.
\]
For each \(a\), the Fresnel band contains \(O(1+\sqrt a)\) values of \(b\), all with \(b\asymp aQ\). Hence
\[
\sum_{(a,b)\in\mathcal E_{\rm Fresnel}}\frac1{a^2b^2}
\ll Q^{-2}\sum_{a\ge1}\frac{1+\sqrt a}{a^4}
\ll N^{-2/5}.
\]
The total local-amplitude error in the mixed-derivative sum is therefore
\[
\ll C_{s,J}N^{26/19-2/5-1/5-2J/5+o(1)}
=N^{\,73/95-2J/5+o(1)},
\]
which is \(O(N^{-B})\) once \(J\) is chosen sufficiently large in terms of \(B\).

### 23.2 The tails outside the local Fresnel window

Write
\[
w_\Lambda(u)=\frac{2}{\sqrt{4\Lambda+u^2}},
\qquad E(u)=e(u^2),\qquad E'(u)=4\pi i uE(u).
\]
On either tail \(|u|\ge R\), define
\[
w_{\Lambda,0}=w_\Lambda,\qquad
w_{\Lambda,k+1}
=-\left(\frac{w_{\Lambda,k}}{4\pi i u}\right)'.
\]
Repeated integration by parts gives the exact finite identity
\[
\boxed{
\int_\alpha^\beta w_\Lambda(u)E(u)\,du
=
\sum_{k=0}^{K-1}
\left[
\frac{w_{\Lambda,k}(u)}{4\pi i u}E(u)
\right]_\alpha^\beta
+\int_\alpha^\beta w_{\Lambda,K}(u)E(u)\,du.
}
\tag{23.7}
\]
The bound must distinguish the two amplitude regimes. For \(R\le |u|\le\sqrt\Lambda\), differentiation gives
\[
|w_{\Lambda,k}(u)|
\le C_K\Lambda^{-1/2}|u|^{-2k}.
\]
For \(|u|\ge\sqrt\Lambda\), the correct bound is instead
\[
|w_{\Lambda,k}(u)|
\le C_K|u|^{-1-2k}.
\]
These follow inductively from the recurrence: in the first range derivatives of \(w_\Lambda\) cost \(\Lambda^{-1/2}|u|^{-j}\), while in the second they cost \(|u|^{-1-j}\); each recurrence step adds two inverse powers of \(u\). Splitting the tail at \(\sqrt\Lambda\) (the artificial boundary terms cancel between the adjacent intervals) gives
\[
\begin{aligned}
\left|\int_{\alpha}^{\beta}w_{\Lambda,K}(u)E(u)\,du\right|
&\ll_K
\Lambda^{-1/2}\int_R^{\sqrt\Lambda}u^{-2K}\,du
+\int_{\sqrt\Lambda}^{\infty}u^{-1-2K}\,du\\
&\ll_K
\boxed{\Lambda^{-1/2}R^{1-2K}+\Lambda^{-K}}.
\end{aligned}
\tag{23.8}
\]
The boundary terms at \(u=u_1,u_X,\pm R\) are explicit algebraic multiples of
\[
e(2\Lambda+u_1^2)=e(ar+b)=e(ar),
\qquad
e(2\Lambda+u_X^2)=e(ar/X+bX),
\qquad
e(2\Lambda+R^2).
\]
The \(u_1\) row is the already-isolated \(y=1\) edge; the \(u_X\) row is the square-boundary endpoint ledger from §§9, 15, and 20; the artificial \(\pm R\) terms cancel against the corresponding local-interval endpoint terms, up to the controlled amplitude-expansion error (23.6).

After multiplication by \(\|G\|_1\) and the \(a^{-2}b^{-2}\) weights, the first term in (23.8) contributes
\[
N^{26/19-2/5-3/10+(1-2K)/10+o(1)}
=N^{\,73/95-K/5+o(1)}.
\]
The second contributes
\[
N^{26/19-2/5-3K/5+o(1)}
=N^{\,92/95-3K/5+o(1)},
\]
using \(\Lambda\gg N^{3/5}\). Both are \(O(N^{-B})\) for a sufficiently large fixed \(K=K(B)\). This gives a uniform remainder estimate, not just a formal Fresnel replacement.

### 23.3 The exact number of modes requiring the local Fresnel profile

The local profile is needed only for pairs satisfying
\[
\min_{T\le r\le T+sh}|u_X(r)|\le 2R.
\tag{23.9}
\]
Since the (r)-variation is (o(1)), all such modes satisfy
(|u_X(r)|le3R) throughout the full transition interval, so the local amplitude expansion in §23.1 covers the entire signed interval from (-R) to (u_X(r)).
In this range, \(b\asymp aQ\), and
\[
\frac{\partial u_X}{\partial b}
=\frac{\sqrt X}{2\sqrt b}
\asymp \frac{\sqrt{\Lambda}}b
\asymp N^{1/10}a^{-1/2}.
\]
The variation of \(u_X\) over the product window is
\[
|u_X(T+sh)-u_X(T)|
\ll \sqrt a\,N^{-0.384+o(1)}=o(1)
\]
uniformly for \(a\le A_*\). Thus the union over \(r\) in (23.9) has \(b\)-width
\[
\Delta b\ll 1+R\,a^{1/2}N^{-1/10}
\ll 1+\sqrt a.
\]
Summing over \(a\le A_*\) gives
\[
\boxed{
\#\mathcal E_{\rm Fresnel}
\ll \sum_{a\le A_*}(1+\sqrt a)
\ll A_*^{3/2}
=N^{12/95+o(1)}.
}
\tag{23.10}
\]
This sharpens the earlier conservative \(N^{16/95+o(1)}\) rounded-band count in §12.2. The exact moving-saddle crossing set itself is even smaller: because its \(b\)-interval has width \(a sh/X^2<1\), it has \(O(A_*)=N^{8/95+o(1)}\) modes. The \(N^{12/95}\) count includes the full canonical \(O(R)\) Fresnel neighborhood on both sides of the moving endpoint.

### 23.4 Evaluating the radial integral for each Fresnel mode

For \(0\le j<J\), define the finite Fresnel moments
\[
F_j(\eta;R)=\int_{-R}^{\eta}u^{2j}e(u^2)\,du,
\qquad |\eta|\le3R.
\]
Integration by parts gives the recurrence
\[
F_j(\eta;R)
=
\left[\frac{u^{2j-1}e(u^2)}{4\pi i}\right]_{-R}^{\eta}
-\frac{2j-1}{4\pi i}F_{j-1}(\eta;R),
\quad j\ge1,
\tag{23.11}
\]
so every moment is a finite combination of the certified incomplete Fresnel function in §22 and explicit endpoint terms.

The remaining radial factor is
\[
e(2\Lambda(r))\Lambda(r)^{-j-1/2}F_j(u_X(r);R).
\]
On \(r=T+O(sh)\), the following bounds hold uniformly for the Fresnel band:
\[
\Lambda(r)\asymp aN^{3/5},\qquad
\Delta u_X\ll \sqrt a\,N^{-0.384+o(1)},
\]
\[
\Delta\big(2\Lambda(r)\big)_{\rm quadratic}
\ll aN^{-0.768+o(1)}
\le N^{-0.684+o(1)}.
\]
Keep the linear phase
\[
e\!\left(2\Lambda(T)+2\Lambda'(T)(r-T)\right)
\]
exact and Taylor-expand only the quadratic phase defect, the algebraic amplitude, and \(F_j(u_X(r);R)\). Since the endpoint-profile variation is \(N^{-0.342+o(1)}\) and \(F_j^{(k)}(\eta)\) is bounded by \(C_{j,k}(1+R)^{2j+k}\) on the real interval, a fixed Taylor order depending on \(B,J\) makes the radial approximation error \(O(N^{-B})\) after the same \(\|G\|_1\) and Poisson-weight summation.

After Taylor expansion, \(G(r)\) and all remaining amplitudes are piecewise polynomials on the \(s\) spline intervals, multiplied by one linear exponential. Their integrals are evaluated by the polynomial-exponential recurrence in §5.1. The per-mode cost is \(\operatorname{poly}(s,\log N)\), so (23.10) gives
\[
\boxed{
T_{\rm Fresnel\ band}=N^{12/95+o(1)}.
}
\tag{23.12}
\]

### 23.5 Uniformity and scope

For the complementary modes, \(|u_X|\ge2R\) uniformly throughout the product window. If the saddle is outside the strip, apply the nonstationary recurrence of §15; if it is inside, use the complete-saddle Bessel/Li bulk and apply the same tail recurrence only to the separated endpoint tail. In both cases the endpoint small parameter is
\[
\frac{P}{D^2}\ll |u_X|^{-2}\ll R^{-2}=N^{-1/5},
\]
so a fixed number \(K=K(B)\) of endpoint integrations suffices. The rational endpoint sums are exactly those in §20, and their special-function evaluations are covered by §21.

Thus the *uniform incomplete-stationary-phase remainder* is reduced to explicit local-amplitude and nonstationary-tail bounds, with a special-mode count \(N^{12/95+o(1)}\). Section 24 also closes the full Bessel-symbol remainder. The remaining global bottleneck in this analytic route is the certified finite restricted Li-table evaluator and its interaction with the combined precision/error ledger; no end-to-end \(4/15\) or \(1/5\) theorem is claimed here.


## 24. Full Bessel-symbol tail: finitely many oscillatory terms plus an absolute remainder

The remaining qualification in §19 can be removed. For real \(z>0\), NIST DLMF §10.17(iii), equations 10.17.3–10.17.4 and the real-argument error statement following them, gives separate first-omitted-term bounds for the even and odd Hankel series of \(Y_\nu(z)\). The hypotheses hold for \(\nu=0\) and every truncation order at least one. See [DLMF §10.17](https://dlmf.nist.gov/10.17), in particular equations 10.17.1–10.17.4 and the error bounds in §10.17(iii).

Let
\[
a_0(0)=1,\qquad
a_k(0)=\frac{(-1)(-9)\cdots(-(2k-1)^2)}{k!\,8^k}
\quad(k\ge1),
\qquad
\omega=z-\frac\pi4.
\]
For any fixed integer \(J_B\ge1\),
\[
Y_0(z)=\sqrt{\frac2{\pi z}}\left[
\sin\omega\sum_{k=0}^{J_B-1}
\frac{(-1)^ka_{2k}(0)}{z^{2k}}
+
\cos\omega\sum_{k=0}^{J_B-1}
\frac{(-1)^ka_{2k+1}(0)}{z^{2k+1}}
\right]+\mathcal R_{J_B}(z),
\]
with
\[
\boxed{
|\mathcal R_{J_B}(z)|
\le
\sqrt{\frac2{\pi z}}\left(
|a_{2J_B}(0)|z^{-2J_B}
+
|a_{2J_B+1}(0)|z^{-2J_B-1}
\right).
}
\tag{24.1}
\]
For fixed \(J_B\), the coefficients are rational and have \(O(J_B\log J_B)\) bits. In particular,
\[
|\mathcal R_{J_B}(4\pi\sqrt{mr})|
\le C_{J_B}(mr)^{-1/4-J_B}.
\tag{24.2}
\]

### 24.1 The Bessel remainder is absolutely negligible over the entire product spectrum

Recall that the Poisson denominators contribute \(a^{-2}b^{-2}=(ab)^{-2}=m^{-2}\), and the number of pairs with product \(m\) in any restricted cone is at most \(d(m)\). Thus the contribution of (24.2) to the complete positive-quadrant sum is bounded by
\[
\begin{aligned}
E_{\rm Bessel\ rem}
&\ll C_{J_B}\|G\|_1
N^{-1/4-J_B}
\sum_{m\ge1}d(m)m^{-9/4-J_B}\\
&\ll C_{J_B,s}
N^{26/19-1/4-J_B}.
\end{aligned}
\tag{24.3}
\]
The divisor series converges absolutely. The exponent is
\[
\frac{26}{19}-\frac14-J_B
=\frac{85}{76}-J_B.
\]
Therefore for any desired error \(N^{-B}\), choosing the *fixed* truncation order
\[
J_B>\frac{85}{76}+B
\]
makes (24.3) \(O(N^{-B})\). This is an absolute estimate over all \(m\), so it does not depend on the high-cone cutoff \(M\), the number of radial integrations, or the diagonal smoothing order \(s(N)\).

The modified Bessel term is easier. DLMF §10.40(ii), equations 10.40.2 and the real-argument remainder statement, gives for \(z>0\)
\[
K_0(z)=\sqrt{\frac{\pi}{2z}}e^{-z}
\left(1+O(z^{-1})\right),
\]
with the remainder bounded by the first omitted term. Consequently
\[
E_{K_0}
\ll C_sN^{26/19-1/4}e^{-c\sqrt N},
\tag{24.4}
\]
which is smaller than every fixed negative power of \(N\). See [DLMF §10.40](https://dlmf.nist.gov/10.40), equations 10.40.2 and the real-argument error statement in §10.40(ii).

### 24.2 The finitely many retained Bessel symbols

Each retained \(Y_0\) term is a sine or cosine of
\[
\lambda_m(r)=4\pi\sqrt{mr}
\]
times an amplitude
\[
c_j\,m^{-1/4-j/2}r^{-1/4-j/2}G(r),
\qquad 0\le j\le 2J_B-1.
\]
After including the two Poisson denominators and grouping by \(m=ab\), the coefficient is \(D_q(m)m^{-9/4-j/2}\), where \(D_q(m)\le d(m)\).

Apply the radial recurrence of §19 with
\[
A_{m,j}(r)=G(r)r^{-1/4-j/2},\qquad
q_m(r)=\frac{\sqrt r}{2\pi i\sqrt m},
\]
and \(K\) integrations by parts. For fixed \(j\),
\[
\|A_{m,j}^{(k)}\|_1
\le C_{s,j}N^{7/4-j/2}h^{-k-2},
\]
and the same product-rule argument as §19 gives
\[
\left\|\mathcal L_m^K A_{m,j}\right\|_1
\le C_{s,j,K}
N^{7/4-j/2}h^{-2}
\left(\frac{\sqrt{N/m}}h\right)^K.
\]
Thus the finite-symbol tail is
\[
\boxed{
E_j(M)
\ll C_{s,j,K}
N^{7/4-j/2+K/2}h^{-K-2}
M^{-5/4-j/2-K/2+\epsilon}.
}
\tag{24.5}
\]
For every \(j\ge0\), the exponent is no worse than the leading \(j=0\) exponent from §19. Therefore the original balance
\[
h=N^{6/19+o(1)},\qquad M=N^{7/19+o(1)}
\]
continues to control the entire finite Bessel expansion. The coefficient growth is harmless because \(J_B\) is fixed once the requested absolute error power \(B\) is fixed.

### 24.3 What this closes

The high-cone radial Bessel tail is now reduced to:

1. finitely many explicit oscillatory symbols, all covered by the radial recurrence and the balance in §19;
2. an absolutely summable Bessel remainder, covered by (24.3);
3. an exponentially small \(K_0\) term, covered by (24.4).

In particular, no derivative bounds for a Bessel remainder of order \(s(N)\) are needed. The full Bessel asymptotic remainder is no longer an independent obstruction to the \(6/19+o(1)\) high-side balance.

The remaining major global obligation is the certified finite restricted Li-table evaluator (including its precision and query-construction cost), followed by one combined error/bit-cost ledger for the strip and square. This does not yet establish the \(4/15\) or \(1/5\) end-to-end targets.


## 25. The high-kink tail B-process returns the initial-strip Bernoulli sum

This section makes the self-duality in §10.16 quantitative at the product cutoff \(M\). It explains why a finite \(M^{6/7}\) Li table plus a modewise treatment of its tail naturally stops at exponent \(6/19\).

Write the leading point-kink sum in factor coordinates as
\[
\mathcal K_{q}(N)
=
N^{3/4}
\sum_{j\ge1}\sum_{\ell\ge qj+1}
(j\ell)^{-5/4}
e\!\left(-2\sqrt{Nj\ell}-\frac18\right),
\]
with the understanding that the conjugate exponential is added when taking the real Bessel contribution. A proposed finite Li table is intended to evaluate the portion \(j\ell\le M\); its \(M^{6/7+o(1)}\) cost is still a custom-table conjecture, not a proved consequence of Hiary. Section 27 gives the direct-Hiary block-size restriction. The omitted tail has, for fixed \(j\),
\[
\ell\ge B_j:=\max\!\left(qj+1,\left\lfloor\frac Mj\right\rfloor+1\right).
\]

Apply Poisson summation in \(\ell\). For a positive dual frequency \(k\), the phase is
\[
\phi_{j,k}(\ell)=-2\sqrt{Nj\ell}+k\ell.
\]
Its unique stationary point is
\[
\ell_*=\frac{Nj}{k^2},\qquad
\phi_{j,k}(\ell_*)=-\frac{Nj}{k},\qquad
\phi_{j,k}''(\ell_*)=\frac{k^3}{2Nj}.
\]
The stationary contribution, including the original factor \(e(-1/8)\) and the factor \(e(1/8)\) from positive curvature, is
\[
\boxed{
N^{3/4}e(-1/8)(j\ell_*)^{-5/4}
\frac{e(\phi_{j,k}(\ell_*)+1/8)}
{\sqrt{\phi_{j,k}''(\ell_*)}}
=
\sqrt2\,\frac{k}{j^2}e\!\left(-\frac{Nj}{k}\right).
}
\tag{25.1}
\]
Indeed,
\[
\ell_*^{-5/4}j^{-5/4}
\left(\phi_{j,k}''(\ell_*)\right)^{-1/2}
=\sqrt2\,N^{-3/4}j^{-2}k,
\]
and the two eighth-phase factors cancel.
\]

The saddle lies beyond both lower cutoffs precisely when
\[
\frac{Nj}{k^2}>qj,\qquad
\frac{Nj}{k^2}>\frac Mj,
\]
or
\[
k<K_q:=\sqrt{\frac Nq},
\qquad
k<jK_0,\qquad
K_0:=\sqrt{\frac NM}.
\tag{25.2}
\]
Assume \(M\ge q\), as at the scales of interest. Then \(K_0\le K_q\). For a fixed constant (0<c<1), every integer (1le kle cK_0) has its saddle uniformly separated from both lower endpoints, for every (jge1). Indeed,
\[
\frac{\ell_*}{M/j}=\left(\frac{jK_0}{k}\right)^2\ge c^{-2},
\qquad
\frac{\ell_*}{qj}=\left(\frac{K_q}{k}\right)^2\gg1.
\]
Thus the interior stationary contributions in this block form a *complete* (j)-sum:
\[
\boxed{
\sqrt2\sum_{k\le cK_0}k
\sum_{j\ge1}\frac{e(-Nj/k)}{j^2}
=
\sqrt2\sum_{k\le cK_0}k\,\operatorname{Li}_2(e(-N/k)).
}
\tag{25.3}
\]
The boundary layer (cK_0<k<K_0) has the same (O(K_0)) frequency scale and must be treated with the incomplete stationary profile / lower-endpoint terms; it is not included in the complete-saddle identity (25.3).
When the conjugate Bessel branch is included, this contributes the real part. The exact Fourier identity
\[
\operatorname{Re}\operatorname{Li}_2(e(-x))
=\sum_{j\ge1}\frac{\cos(2\pi jx)}{j^2}
=\pi^2B_2(\{x\})
\]
then gives
\[
\boxed{
\operatorname{Re}\mathcal K_{\rm dual,low}
=
\sqrt2\,\pi^2
\sum_{k\le cK_0}k\,B_2\!\left(\left\{\frac Nk\right\}\right),
}
\tag{25.4}
\]
up to the fixed global normalization of the chosen Bessel branch. This is exactly the same reciprocal-Bernoulli sum that occurs in the initial-strip formula (1.2)–(1.3), now with cutoff \(K_0\). Section 26 fixes the global coefficient: after pairing conjugates, the returned block is exactly \(-\tfrac12\sum_{k\le cK_0}kB_2(\{N/k\})\), whose position-side form is an elementary term plus \(\operatorname{weightedS1}(N-1,\lfloor cK_0\rfloor+1)\). The high-product point-kink tail has returned the initial-strip obstruction rather than eliminating it.

### 25.1 The \(6/19\) balance is forced inside this two-stage architecture

Suppose the finite restricted Li table is charged at the claimed cost
\[
T_{\rm table}(M)=M^{6/7+o(1)},
\]
and suppose the complete low-dual block (25.3) is processed mode-by-mode at cost \(K_0=N^{1/2}M^{-1/2}\). Writing \(M=N^\rho\), the two costs have exponents
\[
\frac67\rho,\qquad \frac{1-\rho}{2}.
\]
Balancing gives
\[
\frac67\rho=\frac{1-\rho}{2}
\quad\Longleftrightarrow\quad
\rho=\frac7{19},
\]
and the common exponent is
\[
\boxed{\beta=\frac6{19}.}
\tag{25.5}
\]
More generally, a target exponent \(\beta\) would require simultaneously
\[
\rho\le\frac{7\beta}{6}
\quad\text{and}\quad
\rho\ge1-2\beta.
\]
These are compatible only if
\[
\boxed{\beta\ge\frac6{19}.}
\tag{25.6}
\]
In particular, this finite-table-plus-modewise-low-dual strategy cannot reach \(4/15\) or \(1/5\), even before charging its remaining dual tail.

This is **not** a lower bound for all algorithms. It is a barrier for this specific architecture: improve the table exponent below \(6/7\), or evaluate the reciprocal-Bernoulli block (25.4) faster than direct mode processing, or couple the two stages so their costs are not additive.

### 25.2 What remains after the returned Bernoulli block

For \(k>K_0\), the stationary condition \(k<jK_0\) imposes
\[
j>\frac{k}{K_0}.
\]
The rest of the dual tail is therefore the genuinely two-dimensional region
\[
K_0<k<K_q,\qquad j>k/K_0,
\]
with phase \(e(-Nj/k)\) and weight \(k/j^2\). Its boundary is another reciprocal cone. The stationary calculation alone does not evaluate this region; its near-resonant values \(k\mid N\) and the nearby fractions \(N/k\) must be aggregated, and the nonstationary Poisson endpoints at \(\ell=B_j\) must be retained. The transition strip \(cK_0<k<K_0\) is also a boundary/Fresnel family, but it has only (O(K_0)) frequencies.

Thus the \(6/19\) balance is now explained structurally, but the full tail has not been evaluated. The next genuinely new target is an aggregate algorithm for
\[
\sum_{K_0<k<K_q} k
\sum_{j>k/K_0}\frac{e(-Nj/k)}{j^2}
\]
together with its finite-endpoint corrections, at cost \(N^{4/15+o(1)}\) or below. Merely applying the same B-process again returns the reciprocal sum and does not meet that target.


## 26. Exact normalization: the returned Bernoulli block is the Lean partial Riesz primitive

The self-dual return in §25 can be matched to the actual point-mass coefficient in proof-ledger §10.4. There the leading kink term for one positive-frequency pair \((j,\ell)\), \(R=j\ell\), is
\[
-\frac{N^{3/4}}{4\sqrt2\,\pi^2R^{5/4}}
e\!\left(-2\sqrt{RN}-\frac18\right).
\tag{26.1}
\]
Poisson in \(\ell\) contributes the stationary amplitude
\[
\frac{(j\ell_*)^{-5/4}}{\sqrt{\phi''(\ell_*)}}
=\sqrt2\,N^{-3/4}j^{-2}k,
\qquad \ell_*=\frac{Nj}{k^2}.
\]
The positive-curvature Gaussian phase \(e(1/8)\) cancels the \(\,e(-1/8)\,\) in (26.1). Therefore the transformed *single complex branch* has coefficient
\[
-\frac1{4\pi^2}\frac{k}{j^2}e(-Nj/k).
\]
The conjugate frequency branch contributes its complex conjugate. Their sum is
\[
-\frac1{2\pi^2}\frac{k}{j^2}
\cos(2\pi Nj/k).
\]
Summing over \(j\ge1\) gives
\[
-\frac{k}{2\pi^2}
\operatorname{Re}\operatorname{Li}_2(e(-N/k))
=-\frac{k}{2}B_2(\{N/k\}).
\]
Thus, after the positive/negative frequency pairing, the safe complete-saddle block \(k\le cK_0\) in §25 is exactly
\[
\boxed{
-\frac12\sum_{k\le cK_0}kB_2(\{N/k\}),
}
\tag{26.2}
\]
with no undetermined factor of \(2\) or \(\pi\). The opposite-sign Fourier quadrant is exponentially decaying and belongs to the \(K_0\)-type remainder; (26.2) is the oscillatory same-sign pair.

### 26.1 Exact conversion to a partial first Riesz mean

For any integer \(A\ge1\), set
\[
q_k=\left\lfloor\frac Nk\right\rfloor,\qquad
r_k=N-kq_k,
\qquad
\mathcal R_A(N)=
\sum_{k=1}^{A}\sum_{y=1}^{q_k}(N-ky).
\]
Termwise expansion gives
\[
kB_2(r_k/k)
=\frac{N^2}{k}-N(2q_k+1)
+k\left(q_k^2+q_k+\frac16\right).
\]
On the other hand,
\[
2\sum_{y=1}^{q_k}(N-ky)
=2Nq_k-kq_k(q_k+1).
\]
Subtracting the latter from the former and summing \(k\le A\) yields the exact identity
\[
\boxed{
\sum_{k=1}^{A}kB_2(\{N/k\})
=N^2H_A-NA+\frac{A(A+1)}{12}
-2\mathcal R_A(N).
}
\tag{26.3}
\]
The zero-weight boundary \(ky=N\) can be included or omitted, so
\[
\boxed{
\mathcal R_A(N)
=\operatorname{weightedS1}(N-1,A+1),
}
\tag{26.4}
\]
where weightedS1 is the exact Lean definition in WeightedTop.lean (its weight is \((N-1)+1-ky=N-ky\)). The initial strip with weight \(N+1-ky\) is
\[
\operatorname{weightedS1}(N,A+1)
=\mathcal R_A(N)+D_A(N),
\qquad
D_A(N)=\sum_{k\le A}\left\lfloor\frac Nk\right\rfloor.
\tag{26.5}
\]

Combining (26.2) and (26.3), the complete-saddle return is
\[
\boxed{
-\frac12\sum_{k\le A}kB_2(\{N/k\})
=
-\frac{N^2}{2}H_A+\frac{NA}{2}
-\frac{A(A+1)}{24}
+\operatorname{weightedS1}(N-1,A+1),
}
\tag{26.6}
\]
for \(A=\lfloor cK_0\rfloor\).

This identifies the returned dual block with the existing Lean initial-column primitive *exactly*. It is not a faster new object: evaluating it by the existing direct weightedS1 definition still costs \(A\) columns, while the desired gain requires a new fast evaluator for this partial Riesz primitive together with its floor-sum companion when the weight is \(N+1-ky\).

### 26.2 Cancellation question: what is and is not established

Equation (26.6) fixes the sign and normalization of the returned same-sign Bessel branch. It does **not** prove that this partial Riesz term cancels another term in the full compact-bump smoothing identity. The exact smoothing identity is
\[
R(\bar x)=S_{\rm smooth}+\mathcal C,
\]
so any cancellation must be exhibited between (26.6) and an independently derived term in \(S_{\rm smooth}\) or in the finite-cone edge/axis ledger, with matching cutoff \(A\), not inferred from both containing \(B_2\).

At present, the established formulas show that the high-kink tail returns the same partial Riesz computation with the same sign as its Bernoulli representation. No opposite copy with matching finite cutoff has been identified. The correct conclusion is therefore *self-reproduction, not cancellation*. A useful next test is to derive the corresponding algebraic Bernoulli term in the smooth Voronoï component with the same cutoff and compare it before any further B-process.


## 27. Compatibility audit: the \(X^{6/7}\) table is not justified by Hiary's cubic theorem alone

The finite-shell estimate in proof-ledger §10.27 uses the fourth Taylor coefficient
\[
|\alpha_4|
\ll \sqrt N\,X^{-3/2}q_0^{-2}K^4
\]
to control the error of replacing the square-root phase by a cubic polynomial on a block of length \(K\). This is a valid quartic-remainder check. It is **not** by itself a fast evaluator for the resulting cubic exponential sum.

The relevant Hiary theorem is Theorem 2.2 of *Fast methods to compute the Riemann zeta function*, arXiv:0711.5005, [HTML text, §2](https://arxiv.org/abs/0711.5005). In its notation
\[
H(K,j;a,b,c)=K^{-j}\sum_{t=0}^{K}t^j
e(at+bt^2+ct^3),
\]
and the hypothesis is
\[
0\le c\le K^{\mu-3},\qquad \mu\le1.
\]
The least restrictive allowed case is \(\mu=1\), so the raw cubic coefficient must satisfy
\[
\boxed{|c|\le K^{-2}.}
\tag{27.1}
\]
The precomputation is \(K^{4\mu}\) up to polylogarithms, and a query is polylogarithmic only *after* that precomputation. Hiary explicitly notes that the cubic-coefficient restriction is essential to the first phase of the algorithm; see the theorem statement and discussion at arXiv:0711.5005, lines 136–140 and 302–313.

For the actual Li row block
\[
\phi(t)=2\sqrt{Na(B+Kt)},
\qquad aB\asymp X,\quad B\ge q_0a,
\]
the cubic Taylor coefficient is
\[
\beta_3=\frac{K^3}{8B^2}\sqrt{\frac{Na}{B}}
\ll \frac{\sqrt N}{q_0^{3/2}X}\,K^3.
\tag{27.2}
\]
Thus direct invocation of Hiary requires
\[
\frac{\sqrt N}{q_0^{3/2}X}K^3\le K^{-2},
\qquad\text{i.e.}\qquad
\boxed{
K\le
\left(\frac{Xq_0^{3/2}}{\sqrt N}\right)^{1/5}.
}
\tag{27.3}
\]

At the proposed top cutoff
\[
q_0=N^{1/5+o(1)},\qquad X=M=N^{7/19+o(1)},
\]
this gives
\[
K\le N^{16/475+o(1)},
\qquad
\frac XK\ge N^{159/475+o(1)}.
\tag{27.4}
\]
At the critical shell \(X=N^{1/3}\), it gives
\[
K\le N^{2/75+o(1)},\qquad
\frac XK\ge N^{23/75+o(1)}.
\tag{27.5}
\]
These query counts are larger than \(N^{6/19}\) at the top scale and larger than \(N^{4/15}\) at the critical shell. Therefore the claimed \(O(X^{6/7+o(1)})\) finite restricted evaluator in proof-ledger §10.27 is **not yet derived from Hiary Theorem 2.2**.

The distinction is important:

- The bound on \(\alpha_4\) certifies the cubic Taylor approximation.
- The bound on \(\beta_3\) determines whether the resulting cubic sum can be answered by Hiary's precomputed evaluator.
- One cannot use the first inequality as a substitute for the second.

A specialized precomputation exploiting the restricted query family may still do better. The actual coefficients obey
\[
\beta_3=\frac{2\beta_2^2}{\beta_1},
\]
so queries lie on a two-dimensional algebraic surface in the three-dimensional coefficient space. But this is not yet a complexity saving: \(\beta_1,\beta_2,\beta_3\) wrap modulo one, and the surface can wind through many interpolation cells. A valid improvement must count the occupied cells at the anisotropic resolutions \(K^{-1},K^{-2},K^{-3}\), include all higher Taylor coefficients/derivatives, and prove a query algorithm on that restricted grid.

**Status correction:** the \(X^{6/7+o(1)}\) table should be treated as a conjectural custom-table target, not as an established consequence of Hiary. A direct Hiary implementation obeys (27.3) and does not break the \(6/19\) architecture barrier. This makes the restricted Li-table precomputation/query construction an even more concrete open problem.


## 28. The complementary reciprocal cone is sent back to the high-product kink tail

The unresolved part of §25.2 is
\[
\mathcal T_{\rm comp}
=
\sum_{K_0<k<K_q}
\sum_{j>k/K_0}
\frac{k}{j^2}e(-Nj/k),
\qquad
K_0=\sqrt{N/M},\quad K_q=\sqrt{N/q}.
\]
For fixed \(j\), its \(k\)-interval is
\[
K_0<k<k_+(j):=\min(K_q,K_0j).
\]
The interval is empty for \(j\le1\). Its endpoints switch at
\[
j_*=\frac{K_q}{K_0}=\sqrt{M/q}.
\]

Apply Poisson in \(k\). With positive dual frequency \(h\), the phase is
\[
\varphi_{j,h}(k)=-\frac{Nj}{k}-hk.
\]
It has a unique stationary point
\[
k_*=\sqrt{\frac{Nj}{h}},
\qquad
\varphi_{j,h}(k_*)=-2\sqrt{Njh},
\qquad
\varphi_{j,h}''(k_*)=-\frac{2Nj}{k_*^3}<0.
\]
The negative-curvature Gaussian factor is \(e(-1/8)\). Hence the stationary contribution of the amplitude \(k/j^2\) is
\[
\boxed{
\frac{k_*}{j^2}\frac{e(\varphi_{j,h}(k_*)-1/8)}
{\sqrt{|\varphi_{j,h}''(k_*)|}}
=
\frac{N^{3/4}}{\sqrt2\,(jh)^{5/4}}
e\!\left(-2\sqrt{Njh}-\frac18\right).
}
\tag{28.1}
\]
This is exactly the original point-kink Bessel amplitude, up to the same fixed global Fourier normalization. Thus a second B-process reproduces the high-product kink kernel rather than creating a new, simpler dual object.

The dual saddle must lie inside the \(k\)-interval. Since \(h=Nj/k_*^2\), the endpoints give
\[
h_{\max}(j)=\frac{Nj}{K_0^2}=Mj,
\]
and
\[
h_{\min}(j)=\frac{Nj}{k_+(j)^2}
=
\begin{cases}
M/j,&1<j<\sqrt{M/q},\\
qj,&j\ge\sqrt{M/q}.
\end{cases}
\]
Equivalently,
\[
\boxed{
\max(qj,M/j)<h<Mj.
}
\tag{28.2}
\]
In particular,
\[
jh>\max(qj^2,M)\ge M.
\tag{28.3}
\]
Every interior stationary mode after this second transform lies *above* the product cutoff \(M\). The transformed region is therefore another high-product kink tail.

The three endpoint curves have exact meanings:

- \(k=K_0\) maps to \(h=Mj\), the upper dual boundary;
- \(k=K_0j\), when \(j<\sqrt{M/q}\), maps to \(h=M/j\), the product-cutoff boundary \(jh=M\);
- \(k=K_q\), when \(j>\sqrt{M/q}\), maps to \(h=qj\), the high-cone ratio boundary.

The nonstationary Poisson remainders and these endpoint terms must still be retained; the stationary map alone is not an identity of the original discrete sums. But it does show that the second B-process has the same geometry as an involution: the unresolved reciprocal cone maps back to the point-kink high-product tail, with the product and ratio boundary curves exchanged.

### Consequence

A repeated one-dimensional B-process cannot by itself resolve the complementary cone. After two transforms the interior stationary phase is back to the original square-root phase, and all new information is in the finite endpoints / near-resonant modes. Any improvement below the \(6/19\) finite-table architecture must therefore use a genuinely different ingredient: a coupled two-variable transform, an aggregate arithmetic evaluation of the reciprocal cone, or cancellation among its endpoint terms. This is not a lower bound for arbitrary algorithms.


### 23.4 Fresnel sign convention

The exact Morse-coordinate identity (23.1) contains \(e(+u^2)\), whereas §22 defined the evaluator using \(e(-u^2)\). They are complex conjugates:
\[
\int_0^\eta e(+u^2)\,du
=\overline{\int_0^\eta e(-u^2)\,du}.
\]
Thus the §22 routine applies without change to absolute-error bounds; for complex interval output, conjugate its enclosure. This is a convention alignment, not an additional analytic cost.


## 29. Rational endpoint symbols in the original angular coordinate

The algebraic endpoint terms in §23.2 look radical when written as
\(w_{\Lambda,k}(u_X)/(4\pi i u_X)\). They become rational immediately in the
original \(y\)-coordinate. This gives an all-order exact reduction to the
finite denominator sums of §20.

For
\[
I_{a,b}(r)=\int_1^X e\!\left(\frac{ar}{y}+by\right)\frac{dy}{y},
\qquad A=ar,\qquad \phi(y)=\frac Ay+by,
\]
we have
\[
\phi'(y)=b-\frac A{y^2}
=\frac{A}{y^2}(z-1),\qquad z=\frac{by^2}{A}.
\]
On every nonstationary piece of the integral, set
\[
F_0(y)=\frac1y,\qquad
F_{k+1}(y)=-\left(\frac{F_k(y)}{\phi'(y)}\right)',
\qquad H_k(y)=\frac{F_k(y)}{\phi'(y)}.
\]
Repeated integration by parts is the exact identity
\[
\boxed{
I_{a,b}(r)=
\sum_{k=0}^{K-1}\frac1{(2\pi i)^{k+1}}
\left[H_k(y)e(\phi(y))\right]_{\partial}
+\frac1{(2\pi i)^K}\int F_K(y)e(\phi(y))\,dy,
}
\tag{29.1}
\]
where \([\cdot]_{\partial}\) denotes the endpoints of the chosen nonstationary
piece. If the saddle lies inside \([1,X]\), split at the two Fresnel-window
boundaries. The artificial-boundary terms are the same terms already paired
with the local Fresnel expansion in §23.2; the physical endpoints remain
\(y=1,X\).

The recurrence has a closed rational form. Put
\[
F_k(y)=y^{k-1}A^{-k}P_k(z).
\]
Then
\[
P_0(z)=1,\qquad
P_{k+1}(z)=-(k+1)\frac{P_k(z)}{z-1}
-2z\left(\frac{P_k(z)}{z-1}\right)'.
\]
Writing \(P_k(z)=Q_k(z)/(z-1)^{2k}\) gives the polynomial recurrence
\[
\boxed{
Q_0(z)=1,\qquad
Q_{k+1}(z)=
\bigl((3k+1)z+k+1\bigr)Q_k(z)
-2z(z-1)Q_k'(z).
}
\tag{29.2}
\]
Thus \(Q_k\in\mathbb Z[z]\), \(\deg Q_k=k\), and every fixed-order endpoint
symbol is rational in \(a,b,r,y\). The first three are
\[
Q_0=1,\qquad Q_1=z+1,\qquad
Q_2=2(z^2+4z+1).
\]
In particular,
\[
\begin{aligned}
H_0(y)&=\frac{y}{by^2-A},\\
H_1(y)&=\frac{y^2(by^2+A)}{(by^2-A)^3},\\
H_2(y)&=
\frac{2y^3\bigl((by^2)^2+4Aby^2+A^2\bigr)}
{(by^2-A)^5}.
\end{aligned}
\tag{29.3}
\]
The first identity also checks the coordinate conversion directly:
\[
\frac{w_\Lambda(u)}{4\pi i u}
=\frac{1}{2\pi i(by-A/y)}
=\frac{F_0(y)}{2\pi i\phi'(y)}.
\]
The higher identities agree by induction because the integration-by-parts
recurrence is invariant under the exact change of variable in §23.1.

Now evaluate at the upper square endpoint \(y=X\). Since \(X\) is an integer,
\[
e(\phi(X))=e(A/X+bX)=e(A/X),
\]
which is independent of \(b\). At the lower endpoint,
\[
e(\phi(1))=e(A+b)=e(A),
\]
also independent of \(b\). Therefore the \(b\)-sum can be performed before the
remaining \(a,r\) aggregation.

For an explicit finite expansion, write
\[
Q_k(1+w)=\sum_{t=0}^{k}q_{k,t}w^t,
\qquad q_{k,t}\in\mathbb Z,\qquad
\alpha=\frac{A}{X^2}.
\]
Substitution into \(H_k(X)\) gives
\[
\boxed{
H_k(X)=
\sum_{t=0}^{k}
q_{k,t}\,
X^{\,2t-3k-1}A^{\,k-t}
(b-\alpha)^{-(2k+1-t)}.
}
\tag{29.4}
\]
Consequently, with the actual Poisson weight \(b^{-2}\), every fixed-order
endpoint sum is a linear combination of
\[
\boxed{
\sum_{b=B_0}^{B_1}
\frac1{b^2(b-\alpha)^v},
\qquad k+1\le v\le2k+1.
}
\tag{29.5}
\]
The local Fresnel band is excluded from this formula, so \(|b-\alpha|\) is
bounded away from zero. For the upper side \(b>\alpha\), (29.5) is exactly
\(S_v(A_0,B_0';D)\) from §20.1 after shifting the index, with
\[
A_0=B_0-1,\quad B_0'=B_0-1-\alpha,\quad D=B_1-B_0+1.
\]
For the lower side \(b<\alpha\), it is the difference of two \(T_v\) sums
from §20.2, with \(c=\alpha\). Thus the endpoint symbols require no new
special functions: they reduce to the same finite lists of digamma and
Hurwitz-zeta values already treated in §21. Any product or ratio cutoff that
gives a bounded number of contiguous \(b\)-intervals for fixed \(a,r\) is
handled by applying these formulas to each interval.

At the square endpoint, the separation from the pole follows quantitatively
from
\[
X(b-\alpha)=u_X\sqrt{4\Lambda+u_X^2}.
\]
Outside the Fresnel band, \(|u_X|\ge2R\), while
\(\Lambda\gg N^{3/5}\), \(X\asymp N^{2/5}\), and \(R=N^{1/10}\). Hence
\[
|b-\alpha|
\gg R\frac{\sqrt\Lambda}{X}\gg1.
\]
At \(y=1\), the analogous endpoint is far from the saddle by §23.1, and
\(\alpha=A\) is an integer. There is therefore no near-pole denominator in
the nonstationary endpoint ledger.

**What this closes.** The apparent radicals in the Morse-coordinate
endpoint coefficients are a coordinate artifact. At every fixed
integration-by-parts order, the physical square/axis endpoint symbols are
exact rational functions of the integer mode \(b\), and their complete
finite \(b\)-sums are precisely the \(S_v/T_v\) families already evaluated
in §§20–21. The number of special-function terms is \(O(K^2)\) for fixed
order \(K\), independent of the product cutoff.

**What remains.** This is the exact inner \(b\)-aggregation, not by itself the
full global endpoint theorem. The remaining \(a,r\)-sum must still be
combined with the slowly varying transition parameter and the
polynomial-exponential spline integrals described in §§5 and 20, with one
uniform precision ledger. The complementary reciprocal cone and the
restricted Li-table construction also remain open.


### 29.1 Outer aggregation for the only retained upper-endpoint orders

For the far high cone of §9, write
\[
Q=\left\lceil\frac{T+sh}{X^2}\right\rceil,\qquad
b=Qa+d,\qquad
\theta(r)=Q-\frac r{X^2}\ge0,\qquad
D_a=\left\lfloor\frac Ma\right\rfloor-Qa.
\]
Then \(1\le d\le D_a\), \(a\le A_*=\sqrt{M/Q}\), and
\[
b-\frac{ar}{X^2}=d+a\theta(r).
\]
The \(n\)-th upper endpoint symbol from (29.4), with \(j=n-t\), is therefore
\[
C_{n,j}\,
a^j r^j X^{-n-2j-1}
(d+a\theta(r))^{-n-j-1},
\qquad 0\le j\le n,
\]
for a rational constant \(C_{n,j}\). After including the actual Fourier weights
\(a^{-2}(Qa+d)^{-2}\), the finite \(d\)-sum is exactly
\[
\Sigma_v(a,\theta;D_a)
=S_v(Qa,a\theta;D_a),
\qquad v=n+j+1,
\]
with \(S_v\) from §20.1.

Use the scaled transition variable
\[
\tau=a\theta,\qquad
\tau_0=a\left(Q-\frac{r_0}{X^2}\right),
\qquad r_0=T+\frac{sh}{2}.
\]
The exact derivative identity is
\[
\boxed{
\frac{d^\ell}{d\tau^\ell}S_v(Qa,\tau;D_a)
=(-1)^\ell(v)_\ell S_{v+\ell}(Qa,\tau;D_a).
}
\tag{29.6}
\]
For \(v+\ell\ge2\) and \(\tau\ge0\),
\[
S_{v+\ell}(Qa,\tau;D_a)
\le (Qa)^{-2}\zeta(v+\ell)
\ll_v \frac1{Q^2a^2}.
\tag{29.7}
\]
For the unique \(v=1\) case, the undifferentiated sum has the logarithmic bound
\(S_1(Qa,\tau;D_a)\ll \log(2Qa)/(Q^2a^2)\), while every positive derivative
satisfies (29.7). Thus a degree-three Taylor expansion in \(\tau-\tau_0\)
has a uniform fourth-order remainder bounded by
\[
C_{n,j}\frac{\eta_*^4}{Q^2a^2},
\qquad
\eta_*:=\sup_{a\le A_*}a|\theta(r)-\theta(r_0)|
\le \frac{A_*sh}{X^2}
=N^{-2/5+o(1)}.
\tag{29.8}
\]

For the explicitly retained orders from §9.2,
\[
(n,j)\in\{(0,0),(1,0),(1,1),(2,0),(2,1),(2,2)\},
\]
the \(a\)-sum in the Taylor remainder is bounded by
\[
\sum_{a\le A_*}a^{-2}\,a^j\,(Q^2a^2)^{-1}
\le Q^{-2}\sum_{a\ge1}a^{j-4}
\ll Q^{-2},
\]
because \(j\le2\). Multiplying by \(\|G\|_1\ll N^{26/19+o(1)}\), by
\(r^j\ll N^j\), by \(X^{-n-2j-1}\), and by \(\eta_*^4\), gives
\[
\boxed{
E_{n,j}^{\rm Taylor}
\ll
N^{(-98-38n+19j)/95+o(1)}.
}
\tag{29.9}
\]
The worst case is \((n,j)=(0,0)\), giving \(N^{-98/95+o(1)}\);
all five higher symbols are smaller.

The Taylor coefficients at \(\tau_0\) are finite combinations of
\(S_{v+\ell}(Qa,\tau_0;D_a)\), hence are evaluated by §20.1–§21 with
\(O(\operatorname{polylog}N)\) bit operations per \(a\). Since there are
\(A_*=N^{8/95+o(1)}\) values of \(a\), and the remaining \(r\)-dependence is
a polynomial times \(e(ar/X)\), the spline-piece integrals are exactly the
polynomial-exponential moments already used in §5.1. This yields the
candidate bound
\[
\boxed{T_{\rm upper\ endpoint}=N^{8/95+o(1)}}
\tag{29.10}
\]
for the complete finite list of upper endpoint symbols, conditional on the
certified interval implementations and the already-stated uniform
precision/rounding ledger.

This sharpens the status of the endpoint calculation: the algebraic
\(b\)-sum and the outer \(a,r\) aggregation for \(n\le2\) now have explicit
finite formulas and a power-saving Taylor remainder. The \(n\ge3\) symbols,
the lower endpoint, and the interior remainder retain the absolute bounds
of §9.2–§9.4.


## 30. The coupled two-dimensional stationary transform is also an involution

The remaining complementary reciprocal cone from §28 is
\[
\mathcal C(K_0,K_q)
=
\sum_{K_0<k<K_q}
\sum_{j>k/K_0}
\frac{k}{j^2}e\!\left(-\frac{Nj}{k}\right).
\tag{30.1}
\]
A natural alternative to repeating one-dimensional B-processes is to Poisson
summate in \(k\) and \(j\) simultaneously. The interior stationary map can
be computed exactly, and it returns the same cone geometry.

For a smooth cutoff supported strictly inside
\(K_0<k<K_q,\ j>k/K_0\), a dual frequency pair \((u,v)\) gives the phase
\[
\Phi_{u,v}(k,j)=-\frac{Nj}{k}+uk+vj.
\]
Its critical equations are
\[
-\frac Nk+v=0,\qquad \frac{Nj}{k^2}+u=0.
\]
Thus a critical point exists only for \(u<0<v\), and is
\[
k_*=\frac Nv,\qquad j_*=-\frac{uN}{v^2}.
\]
The Hessian is
\[
\nabla^2\Phi=
\begin{pmatrix}
-2Nj/k^3&N/k^2\\
N/k^2&0
\end{pmatrix},
\qquad
\det\nabla^2\Phi=-\frac{N^2}{k^4}<0.
\]
Its signature is zero, so the leading two-dimensional stationary-phase
factor has no eighth-root phase. Since
\[
\frac{k_*}{j_*^2}
\frac1{\sqrt{|\det\nabla^2\Phi(k_*,j_*)|}}
=
\frac{v}{u^2},
\qquad
\Phi(k_*,j_*)=\frac{uN}{v},
\]
the stationary main term is
\[
\frac{v}{u^2}e\!\left(\frac{uN}{v}\right).
\]
Writing \(h=-u>0\), this is exactly
\[
\boxed{
\frac{v}{h^2}e\!\left(-\frac{Nh}{v}\right),
}
\tag{30.2}
\]
the same reciprocal kernel as in (30.1).

The stationary point lies in the original cone precisely when
\[
K_0<\frac Nv<K_q,\qquad
-\frac{uN}{v^2}>\frac{N}{vK_0}.
\]
Equivalently, the dual variables satisfy
\[
\boxed{
\frac N{K_q}<v<\frac N{K_0},
\qquad h>\frac v{K_0}.
}
\tag{30.3}
\]
Therefore the interior stationary transform maps
\[
\boxed{
\mathcal C(K_0,K_q)
\longmapsto
\mathcal C\!\left(\frac N{K_q},\frac N{K_0}\right),
}
\tag{30.4}
\]
with the same slope parameter \(K_0\). Applying the map again restores the
original interval:
\[
\frac{N}{N/K_0}=K_0,\qquad
\frac{N}{N/K_q}=K_q.
\]
The ratio of the two denominator endpoints is unchanged:
\[
\frac{N/K_0}{N/K_q}=\frac{K_q}{K_0}.
\]
At the current scales
\[
K_0=\sqrt{\frac NM},\qquad K_q=\sqrt{\frac Nq},
\]
the dual interval is
\[
\sqrt{Nq}<v<\sqrt{NM},
\]
which is not shorter; it is the same multiplicative width at a higher
frequency scale.

This is a stationary-main-term identity, not an exact equality of the
original lattice sum and its Poisson transform. A full formula must retain
the dual nonstationary frequencies, the axes \(u=0\) or \(v=0\), and the
endpoint terms from all three cone boundaries. But it establishes that a
coupled two-dimensional B-process, just like the sequential one-dimensional
B-processes in §§25 and 28, does not shrink the interior reciprocal cone.
Any improvement must use a new arithmetic mechanism in the boundary terms,
or cancellation between the cone and another component of the original
smoothing identity.


## 31. GCD/Möbius reindexing of the reciprocal cone reconstructs it exactly

There is a tempting arithmetic compression of (30.1): group the original
lattice points by \(g=\gcd(j,k)\), then use Möbius inversion to remove the
coprimality condition. The resulting dilation sum can be evaluated exactly,
but it reconstructs the same reciprocal cone rather than shortening it.

Write
\[
j=ga,\qquad k=gb,\qquad (a,b)=1.
\]
Then
\[
\frac{k}{j^2}=\frac{b}{g a^2},\qquad
\frac{Nj}{k}=\frac{Na}{b},\qquad
a>\frac b{K_0}.
\]
Define the finite harmonic dilation weight
\[
H_b=\sum_{\substack{g\ge1\\K_0<gb<K_q}}\frac1g.
\]
The reciprocal cone becomes
\[
\mathcal C(K_0,K_q)
=
\sum_b bH_b
\sum_{\substack{a>b/K_0\\(a,b)=1}}
\frac{e(-Na/b)}{a^2}.
\tag{31.1}
\]
Insert
\[
1_{(a,b)=1}=\sum_{d\mid a,\ d\mid b}\mu(d),
\qquad a=dm,\quad b=dc.
\]
The lower bound becomes \(m>c/K_0\), independent of \(d\), and the phase
becomes \(e(-Nm/c)\). Hence
\[
\mathcal C(K_0,K_q)
=
\sum_c c
\left(\sum_{m>c/K_0}\frac{e(-Nm/c)}{m^2}\right)
W_c,
\]
where
\[
W_c=\sum_{d\ge1}\frac{\mu(d)}d H_{dc}.
\]
Now expand the harmonic weight and put \(n=dg\):
\[
\begin{aligned}
W_c
&=\sum_{d,g\ge1}
\frac{\mu(d)}{dg}\,
1_{\{K_0<cdg<K_q\}}\\
&=\sum_{\substack{n\ge1\\K_0<cn<K_q}}
\frac1n\sum_{d\mid n}\mu(d)\\
&=\boxed{1_{\{K_0<c<K_q\}}}.
\end{aligned}
\tag{31.2}
\]
The last equality is the elementary divisor identity
\(\sum_{d\mid n}\mu(d)=1\) for \(n=1\) and \(0\) for \(n>1\).
Substitution of (31.2) gives
\[
\mathcal C(K_0,K_q)
=
\sum_{K_0<c<K_q}c
\sum_{m>c/K_0}\frac{e(-Nm/c)}{m^2},
\]
which is exactly (30.1) after renaming \(c\) as \(k\) and \(m\) as \(j\).

All rearrangements are justified by absolute convergence of the \(j^{-2}\)
tail and the finiteness of the denominator interval. Thus this is an exact
identity, not merely a stationary-phase heuristic.

**Conclusion.** GCD grouping followed by Möbius inversion is an arithmetic
involution on this cone: the harmonic dilation weights \(H_b\) are precisely
the weights needed for the Möbius divisor sum to collapse back to the
original denominator interval. This rules out a speedup from this
reindexing alone. As in §30, the remaining possibilities are a nontrivial
endpoint contribution or cancellation with another term in the original
smoothing identity.



## 32. Exact dilogarithm split of the reciprocal cone

For each integer denominator \(k\), put
\[
J_k=\left\lfloor\frac{k}{K_0}\right\rfloor+1.
\]
The inner reciprocal tail in (30.1) is exactly
\[
\sum_{j\ge J_k}\frac{e(-Nj/k)}{j^2}
=
\operatorname{Li}_2(e(-N/k))
-\sum_{1\le j\le k/K_0}\frac{e(-Nj/k)}{j^2},
\]
where the dilogarithm is defined by its absolutely convergent Fourier
series on the unit circle. Therefore
\[
\boxed{
\mathcal C(K_0,K_q)
=
\sum_{K_0<k<K_q}k\,\operatorname{Li}_2(e(-N/k))
-
\sum_{\substack{K_0<k<K_q\\1\le j\le k/K_0}}
\frac{k}{j^2}e(-Nj/k).
}
\tag{32.1}
\]
The finite correction can be reordered without approximation:
\[
\boxed{
\sum_{1\le j\le (K_q-1)/K_0}\frac1{j^2}
\sum_{\substack{K_0<k<K_q\\k\ge jK_0}}
k\,e(-Nj/k).
}
\tag{32.2}
\]
Integer bounds in these formulas are interpreted using the corresponding
ceilings and floors.

This is an exact complement decomposition, not a complexity improvement:
(32.2) is the complementary triangular cone, and expanding the dilogarithm
term into its Fourier series recreates the original \(j\)-sum. A saving would
have to come from a genuinely faster evaluator for the one-dimensional
dilogarithm sum, or from cancellation between that sum and the complementary
finite cone.


## 33. The unrestricted Farey stationary multiplicity is exactly the divisor function

There is a second useful aggregation of the Farey labels, complementary to
the reciprocal-cone involution in §30. It concerns the *unrestricted*
stationary labels before the finite angular factor \(\omega_A(t_F)\) is
restored.

For a mediant \(c/b\) in lowest terms, write
\[
D=bc,\qquad (b,c)=1.
\]
Every ordered coprime factorization \(D=bc\) gives exactly one reduced
positive rational \(c/b\), hence one Farey node, except that \(b=1\) or
\(c=1\) gives one of the two zero-product boundary spines. The number of
ordered coprime factorizations is
\[
\#\{(b,c):bc=D,\ (b,c)=1\}=2^{\nu(D)},
\]
where \(\nu(D)\) is the number of distinct prime divisors of \(D\): each
prime power of \(D\) is assigned wholly to one of the two factors.

The two boundary factorizations are \((1,D)\) and \((D,1)\) when \(D>1\);
for \(D=1\) they coincide. Thus
\[
B(D)=2-\mathbf 1_{D=1},
\qquad
I(D)=2^{\nu(D)}-2+\mathbf 1_{D=1},
\]
where \(I(D)\) counts precisely the positive-\(m(F)\) interior nodes.

Now include the square dilation from the stationary reduction,
\[
r=g^2D.
\]
The exact divisor identity
\[
\boxed{\sum_{g^2\mid r}2^{\nu(r/g^2)}=\tau(r)}
\tag{33.1}
\]
follows from
\[
\sum_{D\ge1}\frac{2^{\nu(D)}}{D^s}
=\prod_p\left(1+\frac{2p^{-s}}{1-p^{-s}}\right)
=\frac{\zeta(s)^2}{\zeta(2s)}
\]
and multiplication by \(\zeta(2s)=\sum_{g\ge1}g^{-2s}\).
Equivalently, for each prime power \(p^e\), the local sum
\[
\sum_{0\le j\le e/2}2^{\mathbf 1_{e-2j>0}}=e+1
\]
is exactly the local factor of \(\tau(p^e)\).

Define the square-divisor counting function
\[
q_2(r)=\#\{g\ge1:g^2\mid r\}.
\]
The boundary-spine multiplicity after dilation is
\[
\boxed{
B_\square(r)
=\sum_{g^2\mid r}B(r/g^2)
=2q_2(r)-\mathbf 1_{r\ {\rm square}}.
}
\tag{33.2}
\]
Consequently the unrestricted positive-\(m(F)\) interior multiplicity is
\[
\boxed{
I_\square(r)
=\tau(r)-2q_2(r)+\mathbf 1_{r\ {\rm square}},
}
\tag{33.3}
\]
whose Dirichlet series is
\[
\boxed{
\sum_{r\ge1}\frac{I_\square(r)}{r^s}
=\zeta(s)^2-2\zeta(s)\zeta(2s)+\zeta(2s).
}
\tag{33.4}
\]
This explicitly separates the two root-boundary spines from the positive
Farey forest. The square-divisor term is the same arithmetic family that
appears in the integer-boundary stationary calculation in
notes/4-15_polynomial_weight_extension.md, §10.25.

For a positive-integer cutoff \(P\), let
\[
L_P(D)=
\#\{(b,c):bc=D,\ (b,c)=1,\ b,c>1,\ m(F_{b,c})\le P\}.
\]
Then the unrestricted high-\(m\) coefficient is exactly
\[
\boxed{
I_{>P,\square}(r)
=\tau(r)-2q_2(r)+\mathbf 1_{r\ {\rm square}}
-\sum_{g^2\mid r}L_P(r/g^2).
}
\tag{33.5}
\]
So the potential hybrid has a precise arithmetic form:
\[
\text{all divisor modes}
-\text{two zero-product spines}
-\text{positive-}m\text{ low Farey modes}.
\]
The first term has coefficient \(\tau\), the second has coefficient
\(2q_2-\mathbf 1_{\square}\), and the last is the exact low-frontier
coefficient that must be matched to the Sladkey traversal.

**Scope warning.** This is an exact multiplicity identity for the
unrestricted Farey/dilation labels, not yet an identity for the complete
Poisson integral. The latter still has the angular window
\(\omega_A(\sqrt{Nb/c})\), its endpoint transition, and nonstationary
terms. The condition \(m(F)>P\) also cannot be replaced by \(D>4P\):
\(D>4P\) is necessary, but low-\(m\) nodes can have arbitrarily large
mediant height. Thus (33.5) identifies the arithmetic coefficient that a
cellwise stationary-to-Sladkey theorem must produce; it does not prove
that theorem or an algorithmic saving by itself.


## 34. Farey nodes are CRT roots of \(u(u-1)\), with \(D=u(u-1)/m\)

The low-parent-product condition has a useful exact parametrization that
does not require reconstructing the Farey pair by a continued-fraction
search.

Let
\[
F=((a_1,b_1),(a_2,b_2)),\qquad
a_1b_2-a_2b_1=1,
\]
with all four entries positive. Write
\[
b=b_1+b_2,\qquad c=a_1+a_2,\qquad D=bc.
\]
After swapping the two parents if necessary, assume
\[
m=a_1b_1<a_2b_2.
\]
Define
\[
u=a_1b.
\]
The determinant identity gives
\[
u=a_1(b_1+b_2)=cb_1+1,
\]
so
\[
u\equiv0\pmod b,\qquad u\equiv1\pmod c.
\]
In particular \(D=bc\mid u(u-1)\), and
\[
\boxed{
m=a_1b_1=\frac{u(u-1)}{D}.
}
\tag{34.1}
\]
The other parent product is
\[
a_2b_2=\frac{(D-u)(D-u+1)}D,
\]
so their difference is
\[
a_2b_2-a_1b_1=D+1-2u.
\]
Since \(m\) is the strictly smaller parent product, \(u\le D/2\).
Combining this with (34.1) gives
\[
\boxed{u\ge2m+1,\qquad m\mid u(u-1),\qquad D=\frac{u(u-1)}m.}
\tag{34.2}
\]

Conversely, suppose \(m\ge1\), \(u\ge2m+1\), and \(m\mid u(u-1)\).
Put \(D=u(u-1)/m\). Since \(\gcd(u,u-1)=1\), every prime power dividing
\(D\) divides exactly one of \(u,u-1\). There is therefore a unique
factorization
\[
D=bc,\qquad \gcd(b,c)=1,\qquad b\mid u,\quad c\mid u-1.
\]
The four positive integers
\[
a_1=\frac ub,\quad b_1=\frac{u-1}{c},\quad
a_2=\frac{D-u}{b},\quad b_2=\frac{D-u+1}{c}
\]
are well-defined because \(D\ge2u\). Direct calculation gives
\[
a_1b_2-a_2b_1=1,\qquad
a_1+a_2=c,\qquad b_1+b_2=b,
\]
and
\[
a_1b_1=m,\qquad
a_2b_2=m+D+1-2u>m.
\]
Thus these are the unique positive Farey parents with smaller parent
product \(m\) and mediant height \(D\).

We have proved the bijection
\[
\boxed{
\left\{\begin{array}{c}
\text{positive Farey nodes }F\\
\text{with }m(F)=m
\end{array}\right\}
\longleftrightarrow
\left\{u\ge2m+1:\ u(u-1)\equiv0\pmod m\right\},
}
\tag{34.3}
\]
with \(D(F)=u(u-1)/m\). The congruence has exactly
\(2^{\nu(m)}\) residue classes modulo \(m\), since each prime power
\(p^e\Vert m\) must divide either \(u\) or \(u-1\). Hence the entire
fixed-\(m\) Farey layer is a union of exactly \(2^{\nu(m)}\) arithmetic
progressions in \(u\).

There is also a fixed-\(D\) form. The roots \(u\pmod D\) of
\[
u(u-1)\equiv0\pmod D
\]
are in bijection with ordered coprime factorizations \(D=bc\), via
\(u\equiv0\pmod b,\ u\equiv1\pmod c\). The positive-\(m\) nodes correspond
to the representatives
\[
2\le u\le D/2,
\qquad
m(F)=\frac{u(u-1)}D.
\]
Thus the exact low-frontier multiplicity from §33 can equivalently be
written
\[
\boxed{
L_P(D)=
\#\left\{u\in\mathbb Z:
2\le u\le D/2,\ 
D\mid u(u-1),\
u(u-1)\le PD
\right\}.
}
\tag{34.4}
\]
This is a short-interval count of the CRT roots of \(u(u-1)\) modulo \(D\).

### 34.1 Exact quadratic progression for the stationary kernel

Fix \(m\), and choose one residue class \(r\pmod m\) satisfying
\(r(r-1)\equiv0\pmod m\). Write
\[
u=r+km.
\]
Then the mediant height is exactly the quadratic polynomial
\[
\boxed{
D_{m,r}(k)
=mk^2+(2r-1)k+\frac{r(r-1)}m.
}
\tag{34.5}
\]
Equivalently,
\[
\boxed{
4mD_{m,r}(k)=(2mk+2r-1)^2-1.
}
\tag{34.6}
\]
The stationary phase and amplitude in this progression are therefore
\[
2g\sqrt{N D_{m,r}(k)},\qquad
g^{-5/2}D_{m,r}(k)^{-5/4},
\]
up to the common prefactor and the smooth angular cutoff. The derivative
of the positive phase is explicit:
\[
\frac{d}{dk}\left(2\sqrt{N D_{m,r}(k)}\right)
=
2\sqrt{Nm}\,
\frac{2mk+2r-1}
{\sqrt{(2mk+2r-1)^2-1}},
\]
which decreases monotonically to \(2\sqrt{Nm}\) from above.

This gives a concrete alternative to enumerating low-\(m\) Farey nodes:
one would evaluate a family of quadratic-root exponential sums, one for
each of the \(2^{\nu(m)}\) residue classes, rather than traverse the tree
node by node. The number of progressions over \(m\le P\) is
\[
\sum_{m\le P}2^{\nu(m)}=\frac{P\log P}{\zeta(2)}+O(P)
\]
(up to the standard summatory error), which is at the \(N^{1/5+o(1)}\)
scale when \(P=N^{1/5+o(1)}\).

**Important limitation.** This is a parametrization and a mode-count
observation, not yet an evaluator. Each progression is infinite, and the
quadratic-root phase is not linear near its initial terms. Absolute
truncation of \(k\) is too expensive at the desired error. The next analytic
lemma would need a uniform polylogarithmic or sub-\(N^{4/15}\) evaluator for
(34.5), including its near-resonant case when \(2\sqrt{Nm}\) is close to an
integer. No such bound is claimed here.


## 35. Resonance partition of the dilogarithm sum: no compression at the current scales

The real part of the one-dimensional sum in (32.1) is the relevant quantity
after pairing the conjugate Poisson branches. The exact Fourier identity is
\[
\operatorname{Re}\operatorname{Li}_2(e(-x))
=\sum_{j\ge1}\frac{\cos(2\pi jx)}{j^2}
=\pi^2B_2(\{x\}),
\qquad B_2(t)=t^2-t+\frac16.
\]
Thus, for an integer prefix \(A\),
\[
\operatorname{Re}\sum_{k\le A}k\operatorname{Li}_2(e(-N/k))
=
\pi^2\sum_{k\le A}kB_2(\{N/k\}).
\]
With \(q_k=\lfloor N/k\rfloor\), the exact identity from §26 is
\[
\boxed{
\sum_{k\le A}kB_2(\{N/k\})
=N^2H_A-NA+\frac{A(A+1)}{12}-2\mathcal R_A(N),
}
\tag{35.1}
\]
where
\[
\mathcal R_A(N)=
\sum_{k\le A}\sum_{1\le y\le N/k}(N-ky)
=\operatorname{weightedS1}(N-1,A+1).
\]
Consequently the real part of the band in (32.1) is the difference of two
partial first Riesz primitives, with cutoffs
\[
A_0=\lfloor K_0\rfloor,\qquad A_q=\lceil K_q\rceil-1.
\]
It is not a new smooth sum independent of the initial-strip primitive.

There is also a direct obstruction to partitioning this band into
Euler--Maclaurin pieces at the integer resonances. The continuous function
\[
g(u)=uB_2(\{N/u\})
\]
is continuous, but is only piecewise differentiable. If
\(m=\lfloor N/u\rfloor\) and \(t=N/u-m\), then away from a resonance
\[
g'(u)=B_2(t)-(m+t)(2t-1).
\]
At \(u=N/m\), the one-sided derivatives are \(1/6+m\) and \(1/6-m\);
the derivative jump has magnitude \(2m\).

The resonance intervals on which \(\lfloor N/u\rfloor=m\) are
\[
I_m=\left(\frac{N}{m+1},\frac Nm\right],
\qquad
|I_m|=\frac{N}{m(m+1)}.
\]
At the current cone scales
\[
K_0=N^{6/19+o(1)},\qquad K_q=N^{2/5+o(1)},
\]
the resonance index runs through
\[
m\asymp \frac N{K_q}\ \text{to}\ \frac N{K_0},
\quad\text{that is,}\quad
N^{3/5+o(1)}\ \text{to}\ N^{13/19+o(1)}.
\]
Moreover
\[
|I_m|\ll \frac{K_q^2}{N}=N^{-1/5+o(1)}<1.
\]
Each resonance interval contains at most one integer \(u=k\). Conversely,
\[
\frac Nk-\frac N{k+1}
=\frac{N}{k(k+1)}
\ge N^{1/5+o(1)}
\qquad(k\le K_q),
\]
so \(\lfloor N/k\rfloor\) takes distinct values at consecutive integer
\(k\)'s, with gaps much larger than one. The map
\[
k\longmapsto \left\lfloor\frac Nk\right\rfloor
\]
is therefore injective on the whole band. Splitting at every resonance
creates about \(N/K_0=N^{13/19+o(1)}\) continuous pieces, while the original
integer sum has only \(O(K_q)=N^{2/5+o(1)}\) terms. It is a finer partition,
not a compressed one.

In particular, a continuous Euler--Maclaurin argument would have to account
for many derivative jumps between consecutive integer sample points. The
fact that the real dilogarithm part is piecewise quadratic removes the
logarithmic singularity of the unpaired complex derivative, but does not
remove this rapid resonance structure.

### 35.1 Relation to the current Chowla--Walum literature

Bordellès and Daval, *On a Smoothed Dirichlet Divisor Problem*,
arXiv:2601.01905v3 (26 June 2026), prove in Corollary 2 that
\[
\left|\sum_{n\le\sqrt x}nB_2(\{x/n\})\right|
<9x^{3/4}\log x\qquad(x\ge170).
\]
Their proof expands \(B_2\) into its absolutely convergent Fourier series
and applies a second-derivative estimate to sums \(e(mx/n)\); see
Proposition 1 and its proof in §§2.3.1--2.3.3. This is a useful analytic
bound, but it is not an evaluation algorithm.

For our lower cutoff \(A=N^{6/19+o(1)}\), the notation of their
\(G_{\alpha,\beta,j}\) estimate has
\[
\alpha=\frac{19}{6}>3,\qquad \beta=1,\qquad j=2.
\]
Their Remark 1 explicitly says the trivial pointwise estimate is better
when \(\alpha\ge3\). Here that trivial estimate is
\[
\left|\sum_{k\le A}kB_2(\{N/k\})\right|
\ll A^2=N^{12/19+o(1)}.
\]
Neither estimate supplies the absolute \(O(1)\) precision needed to replace
the partial Riesz primitive in (35.1). The paper therefore confirms the
analytic nature of the obstruction, but does not give the required
sublinear evaluator.

**Conclusion.** The resonance partition does not reduce the operation
count. The real one-dimensional dilogarithm component is exactly the
partial first Riesz primitive already identified in §26, and the resonance
intervals are shorter than one integer spacing. Any improvement must
evaluate that primitive collectively (or cancel it against a matching term
elsewhere in the full smoothing identity), rather than sum its continuous
resonance pieces.

Primary source: https://arxiv.org/abs/2601.01905


## 36. CRT root aggregation after the progression B-process

Section 34 gives one quadratic progression for each root
\(r(r-1)\equiv0\pmod m\). There is more arithmetic structure in that root
index: it is exactly a *unitary divisor split* of \(m\), and the stationary
dual phases of the progression have an explicit CRT product formula.

### 36.1 Replace the root residue by a coprime factor pair

Fix \(m\ge2\), a root \(r\bmod m\), and a representative
\(u=r+km\ge2m+1\). Define
\[
\alpha=\gcd(u,m)=\gcd(r,m),\qquad \beta=\frac m\alpha.
\]
Because \(m\mid u(u-1)\) and \(\gcd(u,u-1)=1\), each prime power
\(p^e\Vert m\) divides exactly one of \(u,u-1\). Thus
\[
\alpha\beta=m,\qquad \gcd(\alpha,\beta)=1,
\qquad
u\equiv0\pmod\alpha,\quad u\equiv1\pmod\beta.
\]
Conversely every *unitary divisor* \(\alpha\parallel m\), meaning
\(\alpha\mid m\) and \(\gcd(\alpha,m/\alpha)=1\), gives exactly one root
\(r\bmod m\) through these two congruences. Hence the roots and unitary
divisor splits are in bijection.

Put
\[
U=\frac u\alpha,\qquad V=\frac{u-1}{\beta}.
\]
Then \(U,V\) are positive coprime integers, and
\[
\boxed{
D_{m,r}(k)=UV,\qquad
\frac cb=\frac VU
=\frac{\alpha(u-1)}{\beta u},\qquad
t_F^2=N\frac bc
=\frac{N\beta u}{\alpha(u-1)}.
}
\tag{36.1}
\]
Here \(b=U,c=V\) are precisely the coprime mediant factors of §34.
This is useful for the angular cutoff: its saddle parameter depends on the
root split \(\alpha/\beta\), up to the explicit factor \(u/(u-1)\), rather
than on an unrelated CRT residue. Since \(u\ge2m+1\),
\[
1<\frac u{u-1}\le1+\frac1{2m}.
\]
Thus for \(m>P_*=N^{1/5+o(1)}\), the slope and saddle ratio differ from
their limiting split values by a relative \(O(N^{-1/5+o(1)})\).

The progression can equivalently be written
\[
U=U_0+\beta k,\qquad V=V_0+\alpha k,
\qquad \beta V_0=\alpha U_0-1.
\]
This displays its two coprime coordinates directly.

### 36.2 Exact stationary transform in the progression variable

Write
\[
z=2mk+2r-1,\qquad
\lambda=2g\sqrt{Nm}.
\]
Then the point-kink phase is exactly
\[
\phi_{m,r,g}(k)
=2g\sqrt{N D_{m,r}(k)}
=\sqrt{\frac{g^2N}{m}}\sqrt{z^2-1},
\]
and
\[
\phi'(k)=\lambda\frac{z}{\sqrt{z^2-1}},
\qquad
\phi''(k)=-\frac{2m\lambda}{(z^2-1)^{3/2}}.
\]
For the Poisson integral with phase \(\phi(k)-hk\), a stationary point
exists precisely when \(h>\lambda\). Set
\[
\Delta=h^2-\lambda^2=h^2-4g^2Nm.
\]
The saddle is
\[
z_h=\frac h{\sqrt\Delta},\qquad
k_h=\frac1{2m}\left(\frac h{\sqrt\Delta}-(2r-1)\right),
\qquad
D_{m,r}(k_h)=\frac{g^2N}{\Delta}.
\]
The Legendre phase and curvature are exactly
\[
\boxed{
\phi(k_h)-hk_h
=\frac{(2r-1)h-\sqrt\Delta}{2m},
\qquad
|\phi''(k_h)|=\frac{\Delta^{3/2}}{2g^2N}.
}
\tag{36.2}
\]

The leading B-process amplitude of the original kink coefficient
\[
N^{3/4}g^{-5/2}D^{-5/4}
\]
therefore simplifies to
\[
\boxed{
\frac{N^{3/4}g^{-5/2}D(k_h)^{-5/4}}
{\sqrt{|\phi''(k_h)|}}
=\sqrt2\,g^{-4}\sqrt\Delta.
}
\tag{36.3}
\]
The fixed global Bessel coefficient is not included in (36.3). The Gaussian
eighth-phase cancels the original \(\mp1/8\) in the conjugate Bessel
branches, as in §26. Formulae (36.2)--(36.3) are stationary-main-term
identities; the Poisson endpoint, nonstationary integrals, and uniform
stationary remainder must still be included in a full algorithm.

### 36.3 The complete root sum is an explicit CRT product

Define
\[
S_m(h)=
\sum_{\substack{r\bmod m\\r(r-1)\equiv0\pmod m}}
e\!\left(\frac{hr}{m}\right).
\]
Let \(p^e\Vert m\), and let
\(\overline{m/p^e}\) denote the inverse of \(m/p^e\) modulo \(p^e\).
The CRT idempotent for the choice \(r\equiv1\pmod{p^e}\) contributes
\[
e\!\left(\frac{h\,\overline{m/p^e}}{p^e}\right);
\]
the choice \(r\equiv0\pmod{p^e}\) contributes \(1\). Choices are independent
over the prime powers. Therefore the exact factorization is
\[
\boxed{
S_m(h)=
\prod_{p^e\Vert m}
\left(1+
e\!\left(\frac{h\,\overline{m/p^e}}{p^e}\right)\right).
}
\tag{36.4}
\]
In particular,
\[
\sum_{r(r-1)\equiv0\ (m)}
e\!\left(\frac{(2r-1)h}{2m}\right)
=e\!\left(-\frac h{2m}\right)S_m(h).
\]
The expression on the left is real: roots pair under \(r\mapsto1-r\),
which conjugates the corresponding summands. Thus, **when the stationary
amplitude is independent of the root split**, the entire exponential-size
root family can be aggregated using \(O(\omega(m))\) local factors rather
than enumerating \(2^{\omega(m)}\) roots. For example, for \(m=12\) the
roots are \(0,1,4,9\), and
\[
S_{12}(h)=
\left(1+e(3h/4)\right)\left(1+e(h/3)\right).
\]

This is a genuine exact arithmetic compression of the *root sum*. It is not
yet a compression of the complete high-side algorithm: the factor
\(S_m(h)\) can itself have size \(2^{\omega(m)}\), and evaluating all
relevant \(m,h\) pairs remains a separate problem.

### 36.4 The near-square resonance condition is now explicit

For a progression beginning at \(k_0=2\), except the single root \(r=0\)
which begins at \(k_0=3\), the stationary frequency must satisfy
\[
\lambda<h<
\lambda\frac{z_0}{\sqrt{z_0^2-1}},
\qquad z_0=2mk_0+2r-1.
\]
Since \(z_0\gg m\), this gives
\[
\boxed{
0<h-\lambda\ll\frac{g\sqrt N}{m^{3/2}},
\qquad
1\le\Delta=h^2-4g^2Nm\ll\frac{g^2N}{m}.
}
\tag{36.5}
\]
Thus the dual stationary modes are exactly near-square solutions
\[
h^2\equiv\Delta\pmod{4g^2N},
\qquad
1\le\Delta\ll\frac{g^2N}{m},
\qquad m>P_*.
\]
There is at most one integer \(h\) per \(m\) once the interval in (36.5)
has length below one.

There is also a useful rigorous cutoff. Since \(\lambda^2\) is an integer,
every integer \(h>\lambda\) satisfies
\[
h-\lambda\ge\frac1{2\lambda+1};
\]
if \(\lambda\) is itself an integer, the next admissible \(h\) is even
farther away. Comparing this with the upper width in (36.5) shows that,
for an absolute sufficiently large \(C\),
\[
\boxed{m>Cg^2N\quad\Longrightarrow\quad
\text{there is no finite stationary Poisson frequency }h.}
\tag{36.6}
\]
The remaining \(m>Cg^2N\) progression tails are nonstationary, but their
aggregate endpoint-at-infinity contribution still needs a uniform bound.
For \(P_*<m\le Cg^2N\), the unresolved arithmetic task is to count or
evaluate the near-square pairs in (36.5) with the CRT weight (36.4).

Finally, the exact angular multiplier in (36.1) depends on
\(\alpha/\beta\). It is constant on safely interior saddle ranges but not
near the lower \(t_F\asymp1\) transition or the root-half ratio transition
near \(c/b=1\). Those edge families must be retained separately; replacing
them by the unweighted product (36.4) without an edge estimate would be
incorrect.

**Net result.** We have an exact CRT product for the root sum and an exact
near-square congruence for every dual stationary mode. This removes the
\(2^{\omega(m)}\) root enumeration from the unweighted interior transform.
It does **not** yet give an \(N^{4/15+o(1)}\) evaluator: the decisive remaining
problem is a weighted count/evaluation of the near-square pairs
\((m,h)\) in (36.5), plus the angular transition, nonstationary tails, and
the dilation-\(g\) ledger.



## 37. The CRT product does not by itself average the near-square set

There is a useful reformulation of the stationary condition in §36.4 that
shows why simply applying a complete-period average in the unitary divisor
\(\alpha\) will not finish the calculation.

Put \(Q=4g^2N\). For fixed \(g,h,\beta\), the stationary condition for
\(m=\alpha\beta\) is
\[
0<\Delta=h^2-Q\alpha\beta
\ll \frac{Q}{\alpha\beta}.
\]
Writing \(\alpha_0=h^2/(Q\beta)\), this forces
\[
\boxed{
0<\alpha_0-\alpha
\ll\frac1{\alpha\beta^2}
\le\frac1{\alpha\beta}
=\frac1m.
}
\tag{37.1}
\]
On the high side \(m>P_*=N^{1/5+o(1)}\), the admissible interval in
\(\alpha\) has width \(O(N^{-1/5+o(1)})\). Thus for fixed \(h,\beta\) it
contains at most one integer \(\alpha\) for sufficiently large \(N\).
There is no complete block of \(\alpha\bmod\beta\) over which to replace
the inverse phase by a Ramanujan sum. The CRT product (36.4) aggregates all
roots at fixed \(m,h\), but it does not smooth the coupled near-square
constraint when \(m\) itself is being summed.

The condition can also be written as a small-residue problem. Since
\(\Delta\ll Q/m<Q\) for \(m>P_*\), we have
\[
m=\left\lfloor\frac{h^2}{Q}\right\rfloor,\qquad
\Delta=h^2\bmod Q,
\]
and hence
\[
\boxed{
1\le h^2\bmod Q
\ll \frac{Q^2}{h^2},
\qquad
\sqrt{QP_*}\ll h\ll Q
}
\tag{37.2}
\]
in the finite-stationary range \(m\ll Q\). This is a very thin set of
integers whose square has a small *positive* least residue modulo \(Q\).
For a dyadic interval \(h\asymp H\), the allowed residue interval has
length \(O(Q^2/H^2)\). Uniform distribution would predict
\[
\#\{h\asymp H:\ 1\le h^2\bmod Q\ll Q^2/H^2\}
\asymp \frac QH.
\]
At the lower endpoint \(H\asymp\sqrt{QP_*}\), this heuristic count is
\[
\frac QH\asymp\sqrt{\frac Q{P_*}}
=g\,N^{2/5+o(1)}.
\]
This is a heuristic, not a proved upper bound. A usable algorithm needs a
deterministic way to enumerate or sum this small-residue set with a cost
below the target exponent; scanning all \(h\) costs \(O(Q)\), while the
standard complete quadratic Gauss-sum discrepancy error is too large at
the \(Q/H\) scale in the first dyadic block.

There is a second practical qualification: evaluating (36.4) by its local
product requires the prime-power factorization of each resonant \(m\).
A straightforward smallest-prime-factor sieve through \(m\asymp Q\) costs
\(Q^{1+o(1)}\), so the product formula alone does not give a sublinear
batch algorithm. One would need either a factorization-free evaluation of
the weighted root sum or a way to generate only the resonant \(m\)'s and
factor that sparse set.

**Conclusion.** The progression transform has reduced the root-index
problem to two explicit arithmetic tasks: (i) enumerate/evaluate small
positive square residues \(h^2\bmod 4g^2N\) in the moving range (37.2);
(ii) evaluate the associated CRT root products without paying for a full
factorization table. Neither task is solved here. This explains precisely
why the promising CRT identity is a structural reduction, not yet a
complexity improvement.


## 38. The initial stationary cutoff is root-dependent

The complete CRT product in §36.3 aggregates the *unrestricted* root sum at
a fixed pair ((m,h)). The stationary B-process has an additional
root-dependent admissibility condition: the stationary point must lie
after the first integer in its progression. This creates a partial-root
fringe that is not represented by the complete product.

Use representatives (r\in\{1,\ldots,m\}), with (r=m) representing
the zero residue. Then every progression can be written
(u=r+km) with initial index (k_0=2), including the zero root. Put
[
z_0(r)=2mk_0+2r-1=4m+2r-1,qquad
\lambda=2g\sqrt{Nm},qquad
\Delta=h^2-\lambda^2.
]
The stationary point is
[
k_h=\frac1{2m}\left(\frac h{\sqrt\Delta}-(2r-1)\right).
]
Thus (k_h\ge2) is equivalent to
[
\frac h{\sqrt{h^2-\lambda^2}}\ge4m+2r-1,
]
or, exactly,
[
\boxed{
\lambda<h\le h_+(r):=
\lambda\frac{4m+2r-1}
{\sqrt{(4m+2r-1)^2-1}}.
}
\tag{38.1}
]
The function (z\mapsto z/\sqrt{z^2-1}) is decreasing. Hence
(h_+(r)) decreases with (r).

Define the common and full stationary endpoints
[
h_{\rm all}=\lambda\frac{6m-1}{\sqrt{(6m-1)^2-1}},
\qquad
h_{\rm any}=\lambda\frac{4m+1}{\sqrt{(4m+1)^2-1}}.
]
For (\lambda<h\le h_{\rm all}), every root contributes, so the
complete CRT product (S_m(h)) is available. For
(h_{\rm all}<h\le h_{\rm any}), only the initial segment
[
\boxed{
r\le R_m(h):=
\left\lfloor
\frac12\left(
\frac h{\sqrt{h^2-\lambda^2}}-4m+1
\right)
\right\rfloor
}
\tag{38.2}
]
of the CRT roots contributes. The exact root factor in this fringe is
[
e\!\left(-\frac h{2m}\right)
\sum_{\substack{1\le r\le R_m(h)\\r(r-1)\equiv0\pmod m}}
e\!\left(\frac{hr}{m}\right),
]
a partial idempotent exponential sum. It is not the full product (36.4).

The fringe is a positive proportion of the stationary interval, not a
lower-order endpoint correction. Using
(z/\sqrt{z^2-1}=1+(2z^2)^{-1}+O(z^{-4})), we get
[
h_{\rm all}-\lambda
=\frac{\lambda}{72m^2}(1+O(m^{-1})),
\qquad
h_{\rm any}-\lambda
=\frac{\lambda}{32m^2}(1+O(m^{-1})).
]
Consequently the common band occupies asymptotically (4/9) of the full
stationary interval and the partial-root fringe occupies (5/9).

This is a qualification, not a fatal loss of subpolynomial root complexity:
there are (2^{\nu(m)}=m^{o(1)}) roots, so a partial sum can still be
formed by explicit root enumeration at (m^{o(1)}) cost per ((m,h)).
But the (O(\nu(m))) product formula alone does not evaluate the fringe.
The angular factor (\omega_A(t_F)), already identified in §36 as
root-split dependent, is an additional weight and also prevents using the
unweighted complete product without an interior/edge decomposition.

For a dyadic block (m\asymp X), each root has a stationary interval of
length
[
h_+(r)-\lambda\asymp g\sqrt N\,X^{-3/2}.
]
Thus modewise enumeration over (m\in(P,M]), for a fixed dilation (g),
has the deterministic incidence upper bound
[
\boxed{
\sum_{P<m\le M}2^{\nu(m)}
\left(1+g\sqrt N\,m^{-3/2}\right)
\ll_\epsilon
M^{1+\epsilon}+g\sqrt N\,P^{-1/2+\epsilon}.
}
\tag{38.3}
]
At (P=N^{1/5}), the near-bottom term is
(gN^{2/5+o(1)}). This count is an enumeration bound, not a lower bound
on the number of modes; exploiting cancellation or aggregating the
partial-root sums across (m,h) remains the actual algorithmic target.

The result audits only the lower progression endpoint (k_0=2). Any
additional finite upper cutoff in (k) would impose another
root-dependent condition and must be handled separately.


## 39. The finite first-Poisson saddle germ groups exactly by the divisor function

The root-dependent cutoff in §38 belongs to the *second* B-process in the
quadratic progression variable. There is an alternative way to treat the
same finite high-side contribution: stay with the exact first-Poisson
representation (10.18), isolate a small neighborhood of its saddle
(z=1), and only then group the Farey labels. On that localized component,
the root dependence disappears exactly.

### 39.1 The saddle is uniformly inside the cutoff plateau

In (10.16), the cutoff (omega_A) may be chosen to satisfy
[
omega_A(t)=1quad(1le tle A),qquad
operatorname{supp}omega_Asubset[1/2,A+1/2].
]
The target parameters have (x_+=N+O(H)), (H=N^{2/5+o(1)}), and
(A=lfloorsqrt{x_+}floor), so
[
A=sqrt N+O(1).
]
Let
[
R=g^2D=g^2bcle M,qquad M=N^{7/19+o(1)},
]
and (t_F=sqrt{Nb/c}). If (c>b), then
(blesqrt{D}lesqrt M), and
[
t_F=bsqrt{N/D}gesqrt{N/M},
]
while
[
sqrt N-t_F
=sqrt Nleft(1-sqrt{b/c}ight)
ge sqrt Nleft(1-sqrt{b/(b+1)}ight)
ggrac{sqrt N}{b+1}
ggsqrt{N/M}.
]
Thus
[
oxed{
sqrt{N/M}ll t_Flesqrt N-csqrt{N/M}.
}
	ag{39.1}
]
If (c<b), then (clesqrt Dlesqrt M), and
[
t_F=sqrt Nsqrt{b/c}
gesqrt Nsqrt{1+1/c}
gesqrt N+c'sqrt{N/M}.
]
Consequently (t_F>A+1/2) for all sufficiently large (N): these
slopes have no stationary point on the support of (omega_A).
The diagonal case (b=c=1), (D=1), is exceptional and is kept separate.

Since
[
sqrt{N/M}=N^{6/19+o(1)},qquad
rac{sqrt{N/M}}{sqrt N}=M^{-1/2}=N^{-7/38+o(1)},
]
choose (eta=N^{-1/5}). The exponent gap
(1/5-7/38=3/190>0) gives, uniformly for (c>b),
[
t_F[1-2eta,1+2eta]subset[1,A].
]
For (c<b), the same window lies entirely above (A+1/2). Thus a smooth
localizer (chi_eta(z)=chi((z-1)/eta)), with
(chiin C_c^infty((-2,2))) and (chi=1) on ([-1,1]), satisfies
[
omega_A(t_Fz)=
egin{cases}
1,&c>b,\
0,&c<b,
end{cases}
qquad zinoperatorname{supp}chi_eta,
]
for (Rle M), apart from (D=1).

The phase parameter is (lambda=sqrt{NR}). For (Rge2),
[
lambdaeta^2gesqrt{2N},N^{-2/5}
asymp N^{1/10}longrightarrowinfty,
]
so this window contains the full Gaussian saddle scale, with a
power-separated nonstationary edge.

### 39.2 Exact one-dimensional divisor regrouping

Define the *localized saddle kernel*
[
oxed{
mathcal K_R(N)=
rac{N}{pi^2R}operatorname{Re}
int_0^infty z,chi_eta(z)
left(
widehatho!left(rac{sqrt{R/P}}{z}ight)-1
ight)
e!left(-sqrt{NR},(z+z^{-1})ight),dz,
}
	ag{39.2}
]
where (P=N/H^2), as in (10.18). This is an exact finite-precision
integral definition; no stationary-phase approximation has been used.

On the support of (chi_eta), the cutoff is identically one for every
coprime factorization (D=bc>1) with (c>b), and identically zero for
(c<b). All remaining factors in (10.18) depend on ((g,D)) only through
(R=g^2D). Therefore the complete localized contribution from
(R=g^2Dle M), excluding (D=1), is exactly
[
sum_{R=2}^{lfloor Mfloor}
mathcal K_R(N)
sum_{substack{g^2D=R\D>1}}
#{(b,c):bc=D, (b,c)=1, c>b}.
]
For every (D>1), swapping (b,c) pairs the (2^{
u(D)}) coprime
factorizations with no fixed point, so exactly (2^{
u(D)-1}) have
(c>b). Using the divisor identity from (33.1),
[
sum_{g^2mid R}2^{
u(R/g^2)}=	au(R),
]
and removing the (D=1) term when (R) is a square gives
[
oxed{
mathcal C_{mathrm{loc}}(N;M)
=
rac12sum_{2le Rle M}
igl(	au(R)-mathbf1_{R	ext{ square}}igr)
mathcal K_R(N).
}
	ag{39.3}
]
This is an exact regrouping of the *localized saddle component* of the
finite positive-(ell) sum. It includes the integer-slope boundary
labels (b=1,c=D>1) in the (c>b) count. The one exceptional diagonal
slope (b=c=1) is omitted.

The leading stationary-phase term of (39.2) is
[
-rac{N^{3/4}}{pi^2sqrt2,R^{5/4}}
left(widehatho!left(sqrt{R/P}ight)-1ight)
e!left(-2sqrt{NR}-rac18ight).
	ag{39.4}
]
In particular, the arithmetic coefficient is now the ordinary divisor
function, with an easily enumerable square correction. The square term
requires only (O(sqrt M)=N^{7/38+o(1)}) kernel evaluations.

### 39.3 What this does—and does not—remove

Equation (39.3) bypasses the partial-idempotent fringe of §38 for the
*central first-Poisson saddle germ*: no root cutoff needs to be evaluated
there, because the localized integrand is already independent of the
Farey split. It also avoids the factorization cost in evaluating the
complete CRT product (36.4).

It does **not** replace the whole finite positive-(ell) sum. The exact
complement (1-chi_eta) still contains the upper cutoff-transition
contribution and the other nonstationary portions; there
(omega_A(t_Fz)) depends on the individual ratio (b/c). The
(ellle0) terms, the diagonal (D=1), and the tail (R>M) remain
separate. No bound of the required size for these remainders is claimed.

Nor does (39.3) by itself give an (N^{4/15+o(1)}) algorithm: it leaves a
one-dimensional oscillatory divisor-weighted sum. The phase in (39.4) is
(2sqrt{NR}), so the existing polynomial-weighted Riesz evaluator
cannot be applied without a new weighted-exponential-sum theorem or a
certified fast transform. The concrete next target is now narrower:
evaluate (39.3) in sub-(N^{4/15}) time, and independently prove that the
cutoff-edge complement is within the same budget.


## 40. Hyperbola B-process: the divisor weight collapses to the reciprocal cone

Section 39 reduced the finite central saddle to a one-dimensional divisor
sum. There is a useful second representation of its leading stationary
symbol. Apply Dirichlet's hyperbola identity to the divisor coefficient,
then Poisson/B-process in the larger factor. The gcd sum and the resulting
harmonic factor cancel exactly under Möbius inversion. What remains is the
unrestricted rational reciprocal cone already encountered in §32.

This is a structural identity for the *stationary main term*. It is not an
error-free replacement for the original sum: the nonstationary Poisson
integrals, finite endpoints, and uniform B-process remainder must still be
charged separately.

### 40.1 One-dimensional divisor sum and its hyperbola split

Let (P_0<M_0<N), put
[
kappa_-:=\sqrt{N/M_0},\qquad
kappa_+:=\sqrt{N/P_0},
]
and let (Win C_c^\infty((0,\infty))) be supported in
([P_0,M_0]). Consider the leading stationary model
[
S_W(N)=N^{3/4}
\sum_{P_0<R<M_0}
\tau(R)R^{-5/4}W(R)
e\!\left(-2\sqrt{NR}-\frac18\right).
\tag{40.1}
]
The exact divisor identity
[
\tau(R)=2\sum_{d\mid R,\ d<\sqrt R}1+
\mathbf1_{R\text{ square}}
]
gives
[
S_W=2N^{3/4}
\sum_{d\le\sqrt{M_0}}d^{-5/4}
\sum_{\substack{m>d\\P_0<dm<M_0}}
m^{-5/4}W(dm)
e\!\left(-2\sqrt{Ndm}-\frac18\right)
+S_{\rm sq}.
\tag{40.2}
]
The square diagonal (S_{\rm sq}) contains only (O(\sqrt{M_0}))
terms and can be evaluated directly.

Poisson summation in (m) is exact. For a positive dual frequency
(q), the relevant integral has phase
[
\varphi_{d,q}(x)=-2\sqrt{Ndx}+qx.
]
It has a stationary point precisely at
[
x_*={Nd\over q^2},\qquad
\varphi_{d,q}(x_*)=-{Nd\over q},\qquad
\varphi''_{d,q}(x_*)={q^3\over2Nd}>0.
\tag{40.3}
]
The Gaussian factor (e(1/8)) cancels the (e(-1/8)) in (40.2).
The stationary amplitude is
[
N^{3/4}d^{-5/4}x_*^{-5/4}
\left(\varphi''_{d,q}(x_*)\right)^{-1/2}
=\sqrt2\,{q\over d^2}.
\tag{40.4}
]
Including the factor (2) from the hyperbola identity, the stationary
main term is therefore
[
2\sqrt2
\sum_{d,q}
{q\over d^2}
W\!\left({Nd^2\over q^2}\right)
e\!\left(-{Nd\over q}\right),
\tag{40.5}
]
where the stationary point must lie in the original (m)-interval and
satisfy (m_*>d).

Those conditions are exactly
[
\kappa_-\le {q\over d}\le\kappa_+,
\qquad q<\sqrt N.
\tag{40.6}
]
The second inequality is the smaller-factor condition (m_*>d);
it must not be dropped.

### 40.2 Reduce the gcd and sum its dilations

Write
[
g=(d,q),\qquad d=gv,\qquad q=gu,qquad (u,v)=1.
]
Then
[
{q\over d^2}={u\over gv^2},\qquad
{Nd^2\over q^2}={Nv^2\over u^2},\qquad
{Nd\over q}={Nv\over u}.
]
The constraints (40.6) become
[
\kappa_-\le {u\over v}\le\kappa_+,
\qquad g u<\sqrt N.
]
Thus the sum over (g) is a harmonic number:
[
\sum_{g\le\lfloor\sqrt{N-1}/u\rfloor}{1\over g}
=H_{\lfloor A_N/u\rfloor},\qquad
A_N:=\lfloor\sqrt{N-1}\rfloor.
]
The stationary main term becomes
[
2\sqrt2
\sum_{\substack{u,v\ge1\\(u,v)=1\\
\kappa_-\le u/v\le\kappa_+}}
{u\over v^2}
H_{\lfloor A_N/u\rfloor}
W\!\left({Nv^2\over u^2}\right)
e\!\left(-{Nv\over u}\right).
\tag{40.7}
]

Now remove coprimality by Möbius inversion. Set
(u=\delta a, v=\delta b) in the term indexed by
(delta\mid(u,v)). The ratio, phase, and (W)-argument are unchanged,
while
[
{u\over v^2}={a\over\delta b^2}.
]
For each fixed ((a,b)), the entire (delta)-sum is
[
\sum_{\delta\le\lfloor A_N/a\rfloor}
{\mu(\delta)\over\delta}
H_{\lfloor A_N/(a\delta)\rfloor}.
]
This has the exact value (1). Indeed, with
(B=\lfloor A_N/a\rfloor),
[
\begin{aligned}
\sum_{\delta\le B}{\mu(\delta)\over\delta}
H_{\lfloor B/\delta\rfloor}
&=\sum_{\delta\le B}{\mu(\delta)\over\delta}
  \sum_{j\le B/\delta}{1\over j}\\
&=\sum_{n\le B}{1\over n}\sum_{\delta\mid n}\mu(\delta)
=1.
\end{aligned}
\tag{40.8}
]
The last equality is simply
(sum_{d\mid n}\mu(d)=\mathbf1_{n=1}).

Substituting (40.8) into (40.7) gives the clean formula
[
\boxed{
S_W^{\rm stat}(N)=
2\sqrt2
\sum_{1\le a\le A_N}
a\!
\sum_{\lceil a/\kappa_+\rceil\le b\le
       \lfloor a/\kappa_-\rfloor}
{W(Nb^2/a^2)\over b^2}
e\!\left(-{Nb\over a}\right).
}
\tag{40.9}
]
Here (S_W^{\rm stat}) denotes the stationary main term of (40.1),
not the complete Poisson transform.

### 40.3 Connection to the incomplete dilogarithm cone

The phase in (40.9) depends only on the rational slope (a/b).
If the inner (b)-range were unrestricted, it would give
[
a\sum_{b\ge1}{e(-Nb/a)\over b^2}
=a\operatorname{Li}_2(e(-N/a)).
]
The actual range is the complementary triangular restriction
[
a/\kappa_+\le b\le a/\kappa_-,
]
with the smooth factor (W(Nb^2/a^2)). Thus (40.9) is the same
incomplete reciprocal cone as §32, now obtained directly from the
(	au(R))-weighted local saddle.

The Möbius-harmonic identity (40.8) is the new point: it eliminates both
the gcd dilation and its harmonic weight *exactly*. Consequently, factoring
the resonant (R)'s or evaluating the complete CRT product is not needed
for this stationary main term. The unresolved operation is now solely the
aggregate evaluation of the rational cone (40.9), together with its
Poisson endpoint/remainder ledger.

A raw scan of (40.9) is not a complexity improvement. Its number of
lattice pairs is generally much larger than (M_0), and summing in (b)
returns truncated dilogarithms while summing in (a) returns reciprocal
Weyl sums. Applying the same B-process again reproduces (40.1). This
confirms that the remaining obstacle is not the divisor multiplicity:
it is a genuinely faster evaluation of the *incomplete reciprocal cone*.

For the classical divisor Voronoï normalization used in the alternative
route, one may take
[
\alpha(x)=4K_0(4\pi\sqrt{x})-2\pi Y_0(4\pi\sqrt{x}),
]
as in Ivić, *The Riemann Zeta-Function*, Chapter 3, §1, formulae
(3.2)–(3.3). The hyperbola/B-process calculation above does not require
applying that full Voronoï formula; it works directly on the stationary
model (40.1).


## 41. A second B-process of the Möbius cone returns the original divisor shell

The cone (40.9) is not merely reminiscent of the original \\(\\tau\\)-sum.
A second one-dimensional Poisson transform in its numerator variable
recovers the original stationary divisor shell, with exactly the correct
off-diagonal multiplicity. The square diagonal from the first hyperbola
split supplies the missing square terms. Thus two consecutive stationary
B-processes form an explicit self-duality.

Let (W\in C_c^\infty((0,\infty))) be supported in
([P_0,M_0]), where
[
1<P_0<M_0=o(N),\qquad M_0=N^{7/19+o(1)}.
]
Write
[
A=\lfloor\sqrt{N-1}\rfloor,quad
\kappa_-=\sqrt{N/M_0},quad
\kappa_+=\sqrt{N/P_0}.
]
The cone obtained in (40.9), with its exact prefactor, is
[
\mathcal C_W=
2\sqrt2
\sum_{a=1}^{A}a
\sum_{\substack{b\ge1\\
a/\kappa_+\le b\le a/\kappa_-}}
\frac{W(Nb^2/a^2)}{b^2}
e\!\left(-\frac{Nb}{a}\right).
\tag{41.1}
]
Since (a\le A) and (Nb^2/a^2\ge P_0), necessarily
(b\le A/\kappa_-=O(\sqrt{M_0})).

For each (b), isolate the last row (a=A), which costs
(O(\sqrt{M_0})) direct terms. Apply Poisson summation to the remaining
(1\le a\le A-1), using a smooth cutoff equal to one at those integers
and supported in ([1/2,A-1/2]). For a positive dual frequency (n),
the phase is
[
\phi_{b,n}(x)=-\frac{Nb}{x}-nx.
]
It has a unique stationary point if (n\ge1):
[
x_* =\sqrt{\frac{Nb}{n}},\qquad
\phi(x_*)=-2\sqrt{Nbn},\qquad
\phi''(x_*)=-\frac{2Nb}{x_*^3}<0.
\tag{41.2}
]
The stationary point lies in the product window precisely when
[
P_0\le bn\le M_0.
\tag{41.3}
]
It lies on the constant plateau of the (a)-cutoff precisely when
(b<n), apart from the diagonal (b=n). To verify that this is a
uniform separation rather than just a sign test, use (bn\le M_0):
[
b<n\quad\Longrightarrow\quad
1-\sqrt{b/n}\gg M_0^{-1/2},
]
and
[
b>n\quad\Longrightarrow\quad
\sqrt{b/n}-1\gg M_0^{-1/2}.
]
Indeed, if (n\le\sqrt{M_0}+1), use (n-b\ge1); if
(n>\sqrt{M_0}+1), use (b\le M_0/n). Thus every off-diagonal
stationary point is at distance
[
\boxed{
|x_*-\sqrt N|\gg\sqrt{N/M_0}
=N^{6/19+o(1)}
}
\tag{41.4}
]
from the upper cutoff transition. The stationary width is
[
|\phi''(x_*)|^{-1/2}
\asymp N^{1/4}(bn)^{-1/4}
\le N^{1/4}P_0^{-1/4}
=N^{1/5+o(1)},
]
so the off-diagonal saddles are many stationary widths inside or outside
the cutoff. Frequencies (n\le0) have no stationary point. The case
(b=n) has its saddle at (x=\sqrt N) on the cutoff boundary and is
kept with the square/endpoint family rather than included in the interior
saddle formula.

The stationary amplitude is
[
\frac{x_*}{b^2}\,
\frac1{\sqrt{|\phi''(x_*)|}}
=
\frac{x_*^{5/2}}{\sqrt{2N}\,b^{5/2}}
=
\frac{N^{3/4}}{\sqrt2\,(bn)^{5/4}}.
\tag{41.5}
]
The negative curvature contributes (e(-1/8)). Multiplying by
(2\sqrt2) from (41.1), the interior stationary contribution is
[
2N^{3/4}
\sum_{\substack{b<n\\P_0\le bn\le M_0}}
(bn)^{-5/4}W(bn)
e\!\left(-2\sqrt{Nbn}-\frac18\right).
\tag{41.6}
]
For each integer (R), the number of ordered factor pairs (bn=R)
with (b<n) is exactly
[
\frac{\tau(R)-\mathbf1_{R\text{ square}}}{2}.
]
Therefore (41.6) is
[
N^{3/4}
\sum_{P_0\le R\le M_0}
\bigl(\tau(R)-\mathbf1_{R\text{ square}}\bigr)
R^{-5/4}W(R)
e\!\left(-2\sqrt{NR}-\frac18\right).
\tag{41.7}
]
The omitted square term from the original hyperbola identity is
[
S_{\rm sq}=
N^{3/4}
\sum_{d\ge1}
d^{-5/2}W(d^2)
e\!\left(-2d\sqrt N-\frac18\right),
]
which adds exactly the missing
(mathbf1_{R\text{ square}}) coefficient. Thus the two interior
stationary transforms recover the original complete stationary model
(40.1), with the correct normalization and divisor multiplicity.

**Interpretation.** This is a self-duality theorem for the stationary
main terms, not an equality of the full Poisson formulas. The last
(a=A) row costs (O(\sqrt{M_0})=N^{7/38+o(1)}), but the (b=n)
cutoff-boundary family, the nonstationary frequencies, and both
stationary-phase remainders still need their own estimates. The result
does establish that a second B-process of the Möbius-reduced cone does
not shorten its interior: it reproduces the original (	au(R))-weighted
square-root phase sum. A speedup must therefore come from a genuinely
different treatment of the first- or second-transform boundary/remainder,
or from cancellation with another term in the smoothing identity.


## 42. Primitive-slope form: a short numerator Farey cone

The unrestricted rational cone (40.9) has a useful complementary
description after reducing each fraction (b/a) to lowest terms. This
shows that the large two-dimensional lattice region has only
(O(\sqrt{M_0})) possible reduced numerators.

Start from
[
\mathcal C_W=
2\sqrt2
\sum_{a\le A}
a\!
\sum_{\substack{b\ge1\\
\kappa_-\le a/b\le\kappa_+}}
\frac{W(Nb^2/a^2)}{b^2}
e\!\left(-\frac{Nb}{a}\right).
]
Write
[
g=(a,b),\qquad a=gq,\quad b=gp,\quad (p,q)=1.
]
Then
[
\frac a{b^2}=\frac q{gp^2},\qquad
\frac{Nb^2}{a^2}=\frac{Np^2}{q^2},\qquad
e\!\left(-\frac{Nb}{a}\right)=e\!\left(-\frac{Np}{q}\right).
]
Summing the dilation (g\le\lfloor A/q\rfloor) gives the exact
primitive-fraction formula
[
\boxed{
\begin{aligned}
\mathcal C_W=2\sqrt2
\sum_{q\le A}qH_{\lfloor A/q\rfloor}
\sum_{\substack{p\ge1, (p,q)=1\\
q/\kappa_+\le p\le q/\kappa_-}}
\frac{W(Np^2/q^2)}{p^2}
e\!\left(-\frac{Np}{q}\right).
\end{aligned}
}
\tag{42.1}
]
Thus it is a weighted exponential sum over reduced Farey fractions
(p/q\in[1/\kappa_+,1/\kappa_-]), with denominator (q\le A).
Since (p\le q/\kappa_-\le A/\kappa_-),
[
\boxed{
p\le O(A/\kappa_-)=O(\sqrt{M_0})
=N^{7/38+o(1)}.
}
\tag{42.2}
]
The small coordinate is therefore the reduced numerator, not the
denominator. The (p=1) boundary is the one-dimensional sum
[
\boxed{
\mathcal C_{W,p=1}
=
2\sqrt2
\sum_{\kappa_-\le q\le\kappa_+}
qH_{\lfloor A/q\rfloor}
W(N/q^2)e\!\left(-\frac Nq\right).
}
\tag{42.3}
]
It is a weighted reciprocal Weyl sum of length
(\asymp\kappa_+=N^{2/5+o(1)}). The remaining (p\ge2) part consists
of at most (O(\sqrt{M_0})) numerator layers, with (q) ranging over
([p\kappa_-,p\kappa_+]\cap[1,A]).

This is not yet a fast algorithm: a separate reciprocal Weyl sum for
each (p) still costs too much, and the (p=1) layer is itself a
substantial oscillatory sum. But it identifies a sharper possible
compression mechanism than a generic two-dimensional transform: a
*batched* evaluator for the family
[
\sum_{q\in I_p}
qH_{\lfloor A/q\rfloor}
W(Np^2/q^2)e\!\left(-\frac{Np}{q}\right),
\qquad 1\le p\ll\sqrt{M_0},
]
with shared precomputation across the small numerator (p).

There is also an exact obstruction to applying classical Dedekind-sum
reciprocity directly. Those reciprocity formulae sum a periodic
Bernoulli weight over a complete residue system modulo (q); (42.1)
uses only the short initial interval
(q/\kappa_+\le p\le q/\kappa_-), generally of length
(q/\kappa_-=o(q)). The required object is an incomplete
Farey/Ramanujan transform, not a complete Dedekind sum. A usable
reciprocity theorem would have to preserve this interval and the
(p^{-2}W(Np^2/q^2)) weight.


## 43. Higher Riesz order does not damp the primitive numerator

One possible way to improve the cone is to compute a higher Riesz mean
and take finite differences. Define
[
\mathcal R_\ell(N)=
\sum_{n\le N}\binom{N-n+\ell}{\ell}\tau(n),
\qquad \ell\ge1.
]
Then
[
\mathcal R_\ell(N)-\mathcal R_\ell(N-1)
=\mathcal R_{\ell-1}(N),
]
so (\ell-1) finite differences recover the target first Riesz mean
(\mathcal R_1(N)).

The endpoint (z=N) of the product-variable Bessel transform now has
vanishing order (\ell). Since the leading Bessel amplitude is
((Rz)^{-1/4}), the endpoint Fourier integral gives the stationary
coefficient shape
[
\boxed{
\mathcal R_\ell:\qquad
C_\ell N^{\ell/2+1/4}
R^{-(2\ell+3)/4}
e\!\left(-2\sqrt{NR}+\vartheta_\ell\right),
}
\tag{43.1}
]
with a constant (C_\ell) and phase shift (\vartheta_\ell)
depending only on the order. This is the higher-order analogue of the
(N^{3/4}R^{-5/4}e(-2\sqrt{NR}-1/8)) coefficient in §39.

Put (\beta=(2\ell+3)/4) and split (R=dm), (d<m), as before.
For the phase
[
\phi(x)=-2\sqrt{Ndx}+qx,
]
the saddle is still (x_*=Nd/q^2), with
[
\phi(x_*)=-Nd/q,qquad
\phi''(x_*)=q^3/(2Nd).
]
Its amplitude transforms as
[
N^{\ell/2+1/4}d^{-\beta}x_*^{-\beta}
(\phi''(x_*))^{-1/2}
\asymp
N^{\ell/2+3/4-\beta}
q^{2\beta-3/2}d^{-2\beta+1/2}.
]
The (N)-power vanishes, while
[
2\beta-\frac32=\ell,qquad
-2\beta+\frac12=-(\ell+1).
]
Thus the stationary kernel is
[
\boxed{\frac{q^\ell}{d^{\ell+1}}.}
\tag{43.2}
]

Now write (d=gv, q=gu), ((u,v)=1). The dilation weight is
[
\frac{q^\ell}{d^{\ell+1}}
=\frac{u^\ell}{g v^{\ell+1}},
]
so summing (g) again supplies (H_{\lfloor A/u\rfloor}).
Removing coprimality by (u=\delta a,v=\delta b) again gives the
factor (1/\delta), not (1/\delta^\ell):
[
\frac{u^\ell}{v^{\ell+1}}
=\frac{a^\ell}{\delta b^{\ell+1}}.
]
Consequently the same exact Möbius-harmonic identity (40.8) applies.
The resulting unrestricted cone has kernel
[
\boxed{
\sum_{a\le A}a^\ell
\sum_b b^{-\ell-1}
W\!\left(\frac{Nb^2}{a^2}\right)
e\!\left(-\frac{Nb}{a}\right).
}
\tag{43.3}
]

Finally reduce (a/b=q/p) to lowest terms. The primitive-fraction
weight becomes
[
\boxed{
\frac{q^\ell}{p^{\ell+1}}
=\frac1p\left(\frac qp\right)^\ell.
}
\tag{43.4}
]
The ratio (q/p) lies in the fixed window
([\kappa_-,\kappa_+]). Thus raising the Riesz order changes the
smooth ratio weight but leaves only (1/p) decay in the reduced
numerator. The (p\ge2) layers are not exponentially or
(p^{-\ell})-suppressed; their aggregate still has a harmonic
numerator profile.

**Conclusion.** Taking a higher Riesz mean and differencing it back is
not, by itself, a way to discard the primitive-numerator layers. It may
still help through a different cancellation or a better evaluator for
the one-dimensional ratio phase, but the naive absolute-truncation
argument fails for every fixed order (\ell). This is a stationary
main-term calculation; finite-difference conditioning and the full
higher-order Bessel remainder must also be charged in any algorithm.


## 44. Falsification audit: §43 higher-Riesz endpoint claim is invalid

**Status correction (2026-12-07).** The proposed higher-Riesz shortcut in
§43 is not established and its displayed endpoint-order argument is
incorrect.

The definition there is
[
\mathcal R_\ell(N)=
\sum_{n\le N}\binom{N-n+\ell}{\ell}\tau(n).
]
At the endpoint (n=N), its weight is
[
\binom{0+\ell}{\ell}=1,
]
not zero. As a polynomial in (j=N-n), the weight
[
\binom{j+\ell}{\ell}
=1+\frac{\ell(\ell+1)}{2}j+O(j^2)
]
has a nonzero constant term. It therefore does not have vanishing order
(ell) at (j=0).

The finite-difference identity
[
\mathcal R_\ell(N)-\mathcal R_\ell(N-1)
=\mathcal R_{\ell-1}(N)
]
is algebraically correct with the corresponding definition at lower
orders, but it does not imply endpoint vanishing. In particular, the
Bessel endpoint expansion cannot be assigned the factor (j^\ell)
claimed in §43.1. The coefficient shape (43.1), the transformed kernel
(43.2), the primitive-numerator weight (43.4), and the conclusion that
higher Riesz order leaves only (1/p) decay are therefore **withdrawn**.
They must not be used in the complexity ledger.

A modified weight that actually vanishes at (n=N), such as
(inom{N-n}{\ell}), would define a different summatory transform;
its finite differences and its relation to the target first Riesz mean
must be derived afresh. One cannot repair §43 merely by changing the
binomial coefficient in the displayed definition.

This audit illustrates the required standard for future entries:
(i) verify the exact endpoint order from the actual discrete weight;
(ii) derive the Bessel coefficient from that weight before any exponent
balance; and (iii) keep stationary-main-term identities separate from
the full Poisson formula and its boundary/remainder terms.


## 45. Falsification audit: the (b=n) endpoint in §41 is not negligible

Section 41 correctly excludes the diagonal (b=n) from its *interior*
stationary formula, but its endpoint is not an ordinary nonstationary
remainder. It is a half-saddle boundary layer, and it is at exactly the
scale of the square diagonal that the hyperbola identity separately adds.

For (b=n), the second Poisson phase is
[
\phi_b(x)=-\frac{Nb}{x}-bx.
]
Its stationary point and curvature are
[
x_* =\sqrt N,qquad
\phi_b(x_*)=-2b\sqrt N,qquad
\phi_b''(x_*)=-\frac{2b}{\sqrt N}.
]
The cutoff in §41 is supported up to (A-1/2), where
(A=\lfloor\sqrt{N-1}\rfloor). Uniformly in integral (N),
[
0<\sqrt N-(A-1/2)<2.
]
Thus the saddle is only (O(1)) beyond the cutoff edge.

On the stationary support, (b^2\in[P_0,M_0]), so
(b\le\sqrt{M_0}). The Gaussian width is
[
\sigma_b=|\phi_b''(x_*)|^{-1/2}
\asymp N^{1/4}b^{-1/2}
\ge N^{1/4}M_0^{-1/4}
=N^{3/19+o(1)}
\longrightarrow\infty
]
at (M_0=N^{7/19+o(1)}). The distance from the saddle to the cutoff
is therefore (o(\sigma_b)). Provided the cutoff transition has bounded
width and bounded derivatives as in §41, its leading contribution is
the half-Gaussian saddle, not a power-saving nonstationary term.

The full stationary amplitude of the cone integrand, including the
external (2\sqrt2), is
[
2N^{3/4}b^{-5/2}
W(b^2)e\!\left(-2b\sqrt N-\frac18\right).
]
The half-saddle leading term is consequently
[
oxed{
N^{3/4}b^{-5/2}
W(b^2)e\!\left(-2b\sqrt N-\frac18\right),
}
\tag{45.1}
]
which is exactly the size and phase of the explicit square-diagonal term
(S_{\rm sq}) in §40.1, at (R=b^2).

This observation does **not** yet determine whether (45.1) adds to,
cancels against, or is already represented by the first-transform
endpoint correction. The first B-process also has a stationary point at
its lower boundary (m=d) when its dual frequency is (q=\sqrt N).
The exact Poisson formula for the strict hyperbola range (m>d) has an
endpoint correction there. The two endpoint conventions must be matched
before one can add the explicit hyperbola diagonal or claim the full
square coefficient has been recovered.

**Required lemma.** Write the first Poisson transform with the actual
half-line indicator (m>d), including its Euler/Poisson endpoint term,
and write the second transform with the actual (a\le A) cutoff,
including the (b=n) transition. Prove that their combined coefficient
at each square (R=b^2) is exactly one copy of
[
N^{3/4}b^{-5/2}W(b^2)e\!\left(-2b\sqrt N-\frac18\right),
]
not zero copies or two copies. This is an (O(\sqrt{M_0}))-term
boundary family, so even direct evaluation costs only
(N^{7/38+o(1)}) operations; the main issue is correct normalization
and avoiding double counting, not its raw count.

Until this lemma is supplied, §41 should be read as an interior
stationary self-duality calculation only. Its claim that adding the
original hyperbola square diagonal restores the full (	au(R))
coefficient is conditional on this boundary match. This is a genuine
gap in the stationary ledger, not a proof that the formula is false.


## 46. Exact first-Poisson endpoint correction cancels the hyperbola square diagonal

The square-diagonal ledger in §§40–41 must be interpreted together with
the half-line Poisson endpoint. This gives an exact cancellation before
any stationary-phase approximation.

For a fixed divisor (d), define
[
f_d(x)=x^{-5/4}W(dx)
e\!\left(-2\sqrt{Ndx}-\frac18\right).
]
The strict hyperbola part is
[
S_{\rm off}=
2N^{3/4}\sum_d d^{-5/4}
\sum_{m=d+1}^{\infty}f_d(m).
]
For a compactly supported smooth (f_d) on ([d,\infty)), the
half-line Poisson formula, with the endpoint excluded from the integer
sum, is
[
\boxed{
\sum_{m=d+1}^{\infty}f_d(m)
=
\sum_{q\in\mathbb Z}
\int_d^{\infty}f_d(x)e\!\left(q(x-d)\right)dx
-\frac12 f_d(d).
}
\tag{46.1}
]
The integer shift (d) contributes no phase because (q,d\in\mathbb Z).

The endpoint term in (S_{\rm off}) is therefore
[
\begin{aligned}
-2N^{3/4}\sum_d d^{-5/4}\frac12 f_d(d)
&=-N^{3/4}\sum_d d^{-5/2}
W(d^2)e\!\left(-2d\sqrt N-\frac18\right)\\
&=-S_{\rm sq},
end{aligned}
\tag{46.2}
]
where (S_{\rm sq}) is exactly the explicit square diagonal in the
hyperbola identity
[
S_W=S_{\rm off}+S_{\rm sq}.
]
Consequently
[
\boxed{
S_W=
2N^{3/4}\sum_d d^{-5/4}
\sum_{q\in\mathbb Z}
\int_d^{\infty}
f_d(x)e\!\left(q(x-d)\right)dx,
}
\tag{46.3}
]
with no separate square-diagonal term left after the exact first
Poisson formula is used.

This is independent of whether (N) is a square. It is simply the
endpoint convention for the strict inequality (m>d). The positive
dual frequency whose phase is (-2\sqrt{Ndx}+qx) has saddle
(x_*=Nd/q^2); it lies strictly inside the half-line when
(q<\sqrt N), at the endpoint when (q=\sqrt N), and outside when
(q>\sqrt N). Even for (q<\sqrt N), a uniform full-saddle
approximation requires a separation from (x=d); the near-boundary
range must be treated by an incomplete stationary profile.

### Consequence for §41

Section 41's off-diagonal count (b<n) gives the coefficient
(	au(R)-\mathbf1_{R\text{ square}}). It then adds the original
hyperbola square diagonal (S_{\rm sq}) to restore (	au(R)).
But §46.2 shows that this explicit square diagonal has already been
canceled by the (-f_d(d)/2) endpoint term when the first Poisson
transform is written exactly.

Meanwhile the second-transform diagonal (b=n) has saddle at
(x=\sqrt N), within (O(1)) of its cutoff and with Gaussian width
(\gg1), as shown in §45. Its half-saddle is at exactly the scale of
(S_{\rm sq}). Thus the consistent candidate bookkeeping is that the
second-transform (b=n) boundary may supply the missing square
multiplicity after the first-transform (S_{\rm sq}) cancellation.
This is a candidate interpretation, not yet a proved equality: the
first-transform near-(q=\sqrt N) Fresnel family and the second-transform
(b=n) cutoff profile must be compared with the same smooth cutoff and
Fourier convention.

**Corrected status.** The stationary interior of §41 is still a valid
self-duality calculation for (b<n). The statement that the separate
(S_{\rm sq}) term restores the full divisor coefficient is withdrawn
unless the endpoint convention is changed consistently throughout.
The exact next lemma is a two-stage boundary matching theorem:
[
\text{first half-line endpoint/Fresnel profile}
\quad\longleftrightarrow\quad
\text{second-transform }b=n\text{ cutoff profile}.
]
This is a finite, structured family, with (O(\sqrt{M_0})) square
indices. It is a much more sharply posed task than a generic new
reciprocal-cone transform.


## 47. Direct comparison with Darren Li's reusable moment tables

Li's preprint, *Computing the divisor summatory function in
(N^{9/28+o(1)})* (arXiv:2609.29949, 24 September 2026), is directly
relevant to the finite high-product point-kink sum. The relevant machinery
is Sections 4–6 of that paper: its own quartic moment tables, constructed
by FFT, not Hiary's cubic exponential-sum algorithm.

### 47.1 The part that transfers essentially verbatim

Li reduces his finite dual sum to rows
[
sum_{a\le\sqrt M}
\sum_{a\le b\le M/a}
W(ab)e\!\left(2\sqrt{Nab}\right),
]
with a smooth weight (W) that is holomorphic and controlled on the
Bernstein ellipse used for block interpolation. On a block
(b=B+Kt), the phase is Taylor-expanded through degree four. The
integer polynomial coefficients are reduced modulo (K^j), and a
single moment table indexed by those residues serves every block of
that length. Li's Theorem 8 gives polylogarithmic query cost once the
tables are available; Section 5 constructs the tables by FFT.

In Section 6, for a dyadic product shell (X\le ab<2X), Li's fourth
Taylor coefficient is
[
\alpha_4
=-\frac5{64}\sqrt N(aB)^{-3/2}
\left(\frac aB\right)^2K^4.
]
The unrestricted shell has (a/B\le1), so its fourth-coordinate
range is (O(1+\sqrt N X^{-3/2}K^4)), and the corresponding table costs
[
\widetilde O(K^6+\sqrt N X^{-3/2}K^{10}).
]
That is the source of his shell improvement, not a call to Hiary.

For our high cone, the extra condition is
[
B\ge q_0a,qquad q_0=N^{1/5+o(1)}.
]
Therefore
[
\boxed{
|\alpha_4|
\ll \sqrt N X^{-3/2}q_0^{-2}K^4.
}
\tag{47.1}
]
The number of possible fourth residues is only
(O(1+C_{X,q_0}K^4)), with
[
C_{X,q_0}=\sqrt N X^{-3/2}q_0^{-2}.
]
Li's FFT construction can build just this restricted set of
fourth-coordinate transforms. Thus the table size is
[
\boxed{
\widetilde O(K^6+C_{X,q_0}K^{10}).
}
\tag{47.2}
]

Take
[
q_0=N^{1/5},\qquad q_0\le X\le M=N^{7/19},
\qquad K=\lfloor X^{1/7}\rfloor.
]
Then
[
C_{X,q_0}K^4
\ll \sqrt N q_0^{-2}X^{-13/14}
\le N^{-3/35},
]
so the second table term in (47.2) is no larger than the first.
The number of block queries in a shell is
[
\widetilde O(X/K)=\widetilde O(X^{6/7}).
]

The Li admissibility constraints also hold throughout this range.
Indeed (B\ge q_0a), (K\le M^{1/7}=N^{1/19+o(1)}\ll q_0),
and the quartic-curvature condition
[
2^{20}NaK^{10}\le B^9
]
follows from the sufficient inequality
[
2^{20}NK^{10}\le q_0^9,
]
which holds since
[
NK^{10}\le NM^{10/7}
=N^{29/19+o(1)}
\ll N^{9/5}=q_0^9.
]
The analytic amplitude (R^{-5/4}) is holomorphic on every such
block's Bernstein ellipse ((B\ge8K)); the sharp shell and cone
boundaries are handled by ending blocks at the corresponding row
endpoints, as in Li's partition.

Summing geometrically over the shells proves the finite high-cone
operation-count bound
[
\boxed{
T_{\rm high,finite}(M)
=\widetilde O(M^{6/7}).
}
\tag{47.3}
]
At (M=N^{7/19}), this is (N^{6/19+o(1)}). This is a genuine
specialization of Li's moment-table method. It does not rely on the
unproved Hiary-based shortcut discussed in §27. The qualification is
that (47.3) is for the finite, analytically weighted shells; it is not
an evaluator for the infinite point-kink tail.

### 47.2 Why Li's tail cutoff does not transfer to our (-1) component

The distinction is the weight. Li first smooths (D(N)), applies
Voronoï, and obtains a finite dual sum
[
\sum_{m\ge1}d(m)W_{\rm Li}(m)e(2\sqrt{Nm}),
]
where (W_{\rm Li}) is a Fourier transform of the smoothing density.
Its Gevrey estimate gives stretched-exponential decay in
(L\sqrt m). In particular, Li proves a bound of the shape
[
|W_{\rm Li}(m)|\ll
\exp\!\left(-c(L\sqrt m)^{1/2}\right),
\qquad L\asymp H/\sqrt N,
]
and may truncate at
[
M=\frac N{H^2}(\log N)^{O(1)}.
]
The (K_1) Bessel term is exponentially small and the Hankel remainder
is absolutely summable. This decay is essential to his finite cutoff.

Our high point-kink term instead has weight
[
-\,N^{3/4}R^{-5/4}
e\!\left(-2\sqrt{NR}-\frac18\right)
]
on the high side, because
(widehat\rho(\sqrt{R/P})-1=-1+O(N^{-B})) there.
The (-1) does not decay with (R). Its absolute tail satisfies only
[
\sum_{R>M}\tau(R)N^{3/4}R^{-5/4}
\ll_\epsilon N^{3/4}M^{-1/4+\epsilon}.
]
Absolute truncation to error (O(1)) would require
(M\ge N^{3-o(1)}), not (M=N^{7/19+o(1)}).
The missing cancellation is precisely the reciprocal cone of §§25–32.
Li's smooth Fourier weight has no analogue of this non-decaying
algebraic kink.

One can avoid creating the (-1) tail by following Li's *other* step:
evaluate the local smoothing correction directly from the (O(H))
divisor values near (N), using factorization. That is the natural
baseline adaptation of Li to a first Riesz mean, but its correction
cost is (H\,N^{o(1)}); deriving the integrated first-Riesz Voronoï
formula and balancing its table cost gives a (9/28)-type baseline,
not the (4/15) target. The present low-Farey method is trying to beat
that correction cost by handling the low part recursively. It cannot
then simply discard the residual high-kink tail.

### 47.3 The precise exponent bottleneck

If we use the restricted Li table (47.3) below product (M=N^\rho)
and process the returned complete reciprocal block modewise, the two
costs are
[
M^{6/7}=N^{6\rho/7},
\qquad
K_0=\sqrt{N/M}=N^{(1-\rho)/2}.
]
Balancing gives
[
\rho=\frac7{19},\qquad
\beta=\frac6{19}.
]
This is the (6/19) barrier already identified in §25, now with the
finite-table side justified by Li's actual construction. To make the
finite table cost at most (N^{4/15}), one needs
[
\rho\le\frac{14}{45};
]
then the returned reciprocal block has length at least
[
K_0\ge N^{31/90},
]
which is larger than (N^{4/15}). Thus Li's table alone cannot close
the target: the returned block must be evaluated collectively or
cancelled/matched to the low-side recursion.

**Conclusion.** We can handle the finite high cone *exactly in the
spirit of Li*, and its restricted slope actually improves the table
count. What we cannot import from Li is his global spectral truncation:
that depends on a Gevrey-decaying weight, whereas our algebraic kink
leaves a non-decaying (-1). The remaining research target is the
reciprocal tail, not the finite Li-table evaluation.


## 48. Independent sanity audit of the Li-table / reciprocal-cone proposal

This section records a useful external critique and separates what it
validates from what the current argument has not proved.

### 48.1 The exponent (6/19) is a subroutine balance, not a first-Riesz theorem

Numerically,
[
\frac6{19}=0.315789\ldots
<\frac9{28}=0.321428\ldots,
\qquad
\frac4{15}=0.266666\ldots.
]
There is no contradiction with Li's (N^{9/28+o(1)}) divisor-summatory
algorithm: the (6/19) calculation in §47 includes only the finite
restricted high-cone table and a modewise cost for the returned reciprocal
block. It does not include a proved partition of the *entire* first-Riesz
correction into (i) the low Sladkey forest, (ii) the finite high cone,
and (iii) every reciprocal-cone tail and boundary term.

In particular, the low-side theorem 7.2 of the proof ledger is stated in
terms of the Farey parent minimum (m(F)le P_H), while §47's finite
high-cone table uses a slope inequality (bge q_0a). The known
stationary correspondence gives
[
a\ell=g^2D(F),\qquad D(F)>4m(F),
]
but does not identify the slope complement (b<q_0a) with the
low-(m(F)) forest. A cellwise identity and multiplicity allocation
between these two descriptions are still required. Therefore the
complementary cone cannot yet be charged at (N^{4/15+o(1)}) merely by
citing Theorem 7.2.

### 48.2 The returned block and the local correction have the same scale, but are not yet the same formula

For product cutoff (M=N^\rho), the returned reciprocal cutoff is
[
K_0=\sqrt{N/M}=N^{(1-\rho)/2}.
]
At (ho=7/19), this is (N^{6/19}). The complete low-dual block
does have the exact partial-Riesz representation (26.4):
[
\mathcal R_{K_0}(N)
=\sum_{k\le K_0}\sum_{y\le N/k}(N-ky)
=\operatorname{weightedS1}(N-1,K_0+1).
]
The inner (y)-sum is an explicit quadratic polynomial in
(lfloor N/kfloor), so this block is evaluable in (O(K_0))
arithmetic operations. This is why its cost naturally matches the
length of a short local correction.

However, the actual compact-bump identity (7.2) currently uses a
different named smoothing width (H). Its local correction contains
(H+O(1)) divisor values and its low-side cutoff is
[
P_H=N/H^2.
]
The established (4/15) choice is (H=N^{2/5}), hence
(P_H=N^{1/5}). If one simply retunes this same smoothing parameter to
(H=K_0=N^{6/19}), then (P_H=N^{7/19}), and the present low-fallback
envelope becomes
[
N^{1/6}\sqrt{P_H}
=N^{1/6+7/38}=N^{20/57},
]
which is worse than (N^{6/19}). Thus the slogan “the reciprocal tail
is the local correction” is a plausible structural interpretation and
a correct scale comparison, but it is not yet an exact identity for the
current compact-bump correction. To use it, one must either prove a
second smoothing stage that changes the high-side width without
worsening the existing low-side frontier, or derive a direct identity
between the local correction (7.13) and the returned partial Riesz
primitive plus explicitly bounded terms.

### 48.3 The restricted fourth-coordinate FFT saving is still a lemma to prove

The operation count in §47 assumes that, for fixed block length (K),
the moment-table FFT can construct only the required fourth-coordinate
slices, at cost
[
\widetilde O(K^6\,|mathcal Q_4|),
]
where (mathcal Q_4) is the set of fourth-coordinate keys actually
occupied by the high-slope blocks. The estimate
[
|mathcal Q_4|\ll 1+C_{X,q_0}K^4
]
then gives (\widetilde O(K^6+C_{X,q_0}K^{10})).
This selected-slice complexity does not follow solely from the smallness
of the fourth Taylor coefficient: it must be derived from the actual
FFT construction, with the coefficient normalization, rounding to
residues, modular wrapping, and all other moment indices specified.

The public abstract confirms Li's (N^{9/28+o(1)}) algorithm and its
Voronoï/exponential-sum approach. A secondary literature summary reports
quartic moment tables, a full-table (K^9) cost, and the curvature
condition (NaK^{10}\lesssim B^9). Neither source alone verifies the
restricted-slice adaptation in §47. Until that selected-slice FFT lemma
is written out against Li's exact table definitions, §47's
(\widetilde O(X^{6/7})) should be labeled a conditional
specialization, not a completed evaluator.

### 48.4 Precision is an independent obligation

The inequality
[
C_{X,q_0}K^4\le N^{-3/35}
]
in §47 controls the range of the fourth Taylor coordinate. It is not
an approximation-error bound and does not provide the final rounding
margin.

The target (R_1(N)) is integer-valued, so the total error after
combining the smoothed Riesz term, local correction, low-tree part,
finite high-cone table, reciprocal tail, boundary/Fresnel terms, and
all analytic remainders must be strictly less than (1/2). In
particular, the table's normalized block errors must be multiplied by
the actual (N^{3/4}) amplitude and summed over every block. FFT
rounding, moment-table construction, Taylor truncation, analytic-weight
approximation, and any final finite difference need an explicit common
absolute-error allocation. Li's rounding result for (D(N)) does not
automatically provide this ledger for the first Riesz mean.

### 48.5 The reciprocal phase is smooth; the arithmetic sampling is the issue

The phase in the primitive-fraction form (42.1) is
[
e\!\left(-\frac{Np}{q}\right).
]
It is **not** a classical Kloosterman phase: there is no modular inverse
(p^{-1}\bmod q). For fixed (p), it is the smooth analytic phase
[
\phi_p(q)=-Np/q,
]
and in the slope variable (t=p/q) it is simply the linear phase
(e(-Nt)). On a block (q=B+Kt), its Taylor coefficients are
[
\alpha_r=(-1)^{r+1}\frac{NpK^r}{B^{r+1}},
qquad r\ge1.
]
Thus Li-style polynomial/moment tables are not ruled out by a
nonsmooth modular phase. The actual difficulty is counting the
occupied joint moment keys across (p,B,K), while retaining
((p,q)=1), the harmonic factor (H_{\lfloor A/q\rfloor}), the
product-window weight, and the sharp denominator limits. In particular,
the already-proved gcd/Möbius identity (40.8) shows that removing
coprimality and the harmonic dilation naively simply reconstructs the
unrestricted reciprocal cone; that reindexing alone is not a speedup.

A meaningful next experiment is therefore:
1. fix dyadic blocks (p\asymp P_1), (q\asymp B), respecting
   (q/\kappa_+\le p\le q/\kappa_-);
2. compute the exact Li-style residue keys for
   (alpha_1,ldots,alpha_4), including the normalization by
   (K^r) used by the moment table;
3. count distinct tuples, not merely the range of (alpha_4);
4. prove the selected-key FFT cost and query cost;
5. sum those costs over all (p,B) blocks and compare with
   (N^{6/19}) and (N^{4/15}).

**Revised status of §47.** The restricted high-cone table is a
promising candidate with a plausible quartic-coefficient advantage.
Its selected-slice FFT cost, final precision, and exact interface with
the low Farey forest are not closed. The (6/19) figure remains a
finite-component balance, not a complexity theorem for (R_1(N)).


## 49. High-cone-only Li audit: finite table verified, reciprocal-tail table bottleneck quantified

This section audits only the high-cone transforms. It does not revisit
the low-side recursion or its complexity.

### 49.1 The finite product cone really does fit Li's table construction

Li's paper explicitly proves the selected-fourth-coordinate statement
needed in §47. In Lemma 10 (Section 5), for each fixed
((q_2,q_3,q_4,r)), the (q_1)-moments are one length-(K) DFT.
Consequently, if only a set
(mathcal Q_4\subseteq\{0,\ldots,K^4-1\}) of fourth residues is
needed, the construction costs
[
\widetilde O(K^6|\mathcal Q_4|),
]
rather than (\widetilde O(K^{10})). This is stated explicitly at
arXiv:2609.29949, Section 5, immediately after Lemma 10. Section 6
then uses exactly this selected-slice construction for the dyadic
product shells. Thus §48.3's earlier warning that this particular
FFT saving still needed to be supplied is superseded.

For our high cone (b\ge q_0a), on a shell (X\le aB<2X),
[
|\alpha_4|
=\frac5{64}\sqrt N(aB)^{-3/2}
\left(\frac aB\right)^2K^4
\ll \sqrt N X^{-3/2}q_0^{-2}K^4.
]
Hence only
[
|\mathcal Q_4|
\ll1+\sqrt N X^{-3/2}q_0^{-2}K^4
]
fourth-coordinate slices occur. With (q_0=N^{1/5}),
(X\ge q_0), and (K=X^{1/7}),
[
\sqrt N X^{-3/2}q_0^{-2}K^4
\le \sqrt Nq_0^{-2}X^{-13/14}
\le N^{-3/35}.
]
Therefore the selected table costs (\widetilde O(K^6)), matching
the (\widetilde O(X/K)) block-query count.

The remaining Li hypotheses are also compatible on these blocks:
(B\ge q_0a), (K\le M^{1/7}=N^{1/19+o(1)}\ll q_0\le B), and
[
2^{20}NaK^{10}\le B^9
]
follows from
(2^{20}NK^{10}\le q_0^9), since
(NK^{10}\le N M^{10/7}=N^{29/19+o(1)}\ll N^{9/5}=q_0^9).
The number of rows is at most (O(\sqrt{X/q_0})); summing
(X/(aK)) over the rows gives
(\widetilde O(X/K)=\widetilde O(X^{6/7})) blocks.

There is also no hidden analyticity problem from the smoothing multiplier.
For the actual weight
[
V(R)=R^{-5/4}\left(\widehat\rho(\sqrt{R/P})-1\right),
\qquad P=N/H^2\asymp N^{1/5},
]
let (R=a(B+Kt)), with (t) on Li's Bernstein ellipse (E_2).
As in Li's Lemma 7,
(Re R\gg aB) and (|\Im R|\ll aK). Thus
[
\left|\Im\sqrt{R/P}\right|
\ll \frac{K}{\sqrt P}\sqrt{\frac aB}
\le \frac{K}{\sqrt{Pq_0}}
\ll N^{1/19-1/5+o(1)}=o(1).
]
Since (widehat\rho) is the Fourier transform of a compactly
supported density,
[
|\widehat\rho(z)|\le e^{2\pi|\Im z|}.
]
So (V(a(B+Kt))) is holomorphic and polynomially bounded on (E_2).
The global factor (N^{3/4}) is absorbed into the coefficient/precision
budget by increasing the requested block precision by (O(\log N))
bits. Li's Theorem 8 then gives polylogarithmic cost per block.

**Conclusion for the finite cone.** The (\widetilde O(M^{6/7}))
finite high-cone evaluator in §47 is a valid specialization of Li's
actual Section 5–6 construction, once the dyadic row endpoints are
stopped at the high-cone boundary. This conclusion concerns only
(R\le M); it says nothing about the undamped tail (R>M).

### 49.2 The reciprocal phase is smooth, but the naive Li key set does not reuse well

In the primitive-fraction form (42.1), the phase is
[
\phi_p(q)=-\frac{Np}{q}.
]
This is a smooth analytic phase in (q), not a Kloosterman phase.
On a block (q=B+Kt),
[
\phi_p(B+Kt)
=-\frac{Np}{B}
+\sum_{j\ge1}(-1)^{j+1}
\frac{NpK^j}{B^{j+1}}t^j.
]
A quartic Li table would use the keys
[
q_j\equiv
\operatorname{nint}\!\left(
(-1)^{j+1}\frac{NpK^j}{B^{j+1}}
\right)\pmod{K^j},
\qquad 1\le j\le4,
]
and the curvature restriction is
[
\frac{NpK^5}{B^6}\ll1.
\tag{49.1}
]

There is a quantitative key-count obstruction to the *straightforward
one-dimensional Li table in the denominator variable*. Consider the
top denominator band (B\asymp\sqrt N), where
(q\in[A/2,3A/4]), (A\asymp\sqrt N). On this band
(H_{\lfloor A/q\rfloor}=1), so the harmonic multiplier in (42.1)
is constant. There are
[
P_*\asymp\frac{B}{\kappa_-}
\asymp N^{7/38}
]
admissible numerator values (p), with
(kappa_-=N^{6/19}); one can choose a fixed block start (B)
for all these (p).

For that family the quadratic coefficient is
[
\alpha_2(p)=-\frac{NpK^2}{B^3}.
]
As (p) increases by one, its step is
[
\Delta_p\alpha_2\asymp \frac{NK^2}{B^3}
\asymp K^2N^{-1/2}.
]
Across the (P_*\) numerator values, its total variation is
[
\Delta\alpha_2\asymp
\frac{NK^2}{B^2\kappa_-}
\asymp K^2N^{-6/19}.
]
This is strictly smaller than the modulus (K^2), so there is no
modular wrap in this coordinate. The number of distinct rounded
(q_2)-keys is therefore
[
\boxed{
Q_2\asymp
\min\left(N^{7/38},\ K^2N^{-6/19}\right),
}
\tag{49.2}
]
up to constant factors (with (Q_2=O(1)) below the point where the
second quantity reaches one).

Li's Section 5 constructs a length-(K) Fourier transform for each
fixed ((q_2,q_3,q_4,r)). Thus distinct (q_2)-values alone force
at least (KQ_2) table work for this block family; variation in
(q_3,q_4) can only increase the number of distinct tuples. Computing
only the single (q_1) moment actually queried by a block directly
costs (K) as well, so it does not evade this count.

The full primitive cone contains
[
\asymp \frac{A^2}{\kappa_-}
\asymp N^{13/19}
]
lattice pairs in this top-scale region, and hence
(\asymp N^{13/19}/K) length-(K) block queries. The resulting
cost lower envelope for this *standard q-block table architecture* is
[
T(K)\gtrsim
\max\left{
K\min(N^{7/38},K^2N^{-6/19}),
\frac{N^{13/19}}K
\right}.
]
Its optimum occurs at (K\asymp N^{1/4}), where both terms have
exponent
[
\boxed{
\frac14+\frac7{38}
=\frac{13}{19}-\frac14
=\frac{33}{76}
=0.43421\ldots.
}
\tag{49.3}
]
For smaller (K), the number of block queries is larger; for larger
(K), the distinct-(q_2) table cost is larger. Thus a direct
one-dimensional Li quartic table in (q) does not reach (4/15),
or even (1/3), on this high-denominator subregion.

This is **not** a lower bound for arbitrary algorithms or for every
possible use of Li's ideas. It diagnoses why the naive proposal
“precompute a Li table indexed by the short numerator (p)” is
insufficient: the quadratic Taylor key changes across the (p)-rows
fast enough that the length-(K) transforms are not reused enough.
The primitive form also carries ((p,q)=1); the harmonic factor is
constant on the chosen top band, but coprimality must still be
handled, for example by Möbius inversion. Removing that coprimality
and its dilation weights by the exact identity in §40 returns the
unreduced cone, where the phase is linear in one variable but the
number of rows is (\asymp\sqrt N). Neither representation, with a
one-dimensional block table alone, closes the tail.

### 49.3 What a genuinely new high-tail table would need

A viable improvement must couple different numerator rows, rather than
building a separate (q_2,q_3,q_4) slice for almost every block.
There are two plausible routes:

1. A genuinely two-dimensional table in ((p,q)), exploiting the
   relation
   [
   \phi(p,q)=-Np/q
   ]
   and the fact that the Taylor coefficient vector is generated by
   the ratio (p/q). The table must share work across both (p) and
   (q), while handling the coprimality condition and the sharp
   product-ratio boundaries.

2. A reciprocal/Farey transform that batches the rational slopes
   (p/q) before local Taylor expansion. Any proposed transform must
   give an explicit count of occupied moment-key tuples and a
   preprocessing cost; merely noting that (p\le N^{7/38}) is not
   enough.

The immediate falsifiable target is to exhibit a family of distinct
blocks of total size (N^{13/19+o(1)}) whose joint key tuples can be
covered by (o(N^{33/76})) FFT slices of polylogarithmic cost per
query. If that cannot be done, the ordinary Li moment-table mechanism
has reached its limit on this tail and we should switch to a genuinely
two-dimensional or arithmetic summation method.


## 50. Degree-three Li tables improve the finite high-cone exponent

Section 49 used Li's quartic table and restricted its fourth-coordinate
slices. On the high-slope cone one can do better: retain only a *cubic*
integer phase and absorb the quartic-and-higher Taylor tail into the
analytic weight. The high-cone restriction makes both the cubic key
range and the quartic remainder small.

Work on a dyadic product shell (X\le aB<2X), with
[
B\ge q_0a,qquad q_0=N^{1/5},qquad q_0\le X\le M.
]
Then (a\ll\sqrt{X/q_0}) and (B\gg X/a). The phase in Li's
block (b=B+Kt) is
[
phi(t)=2\sqrt{NaB}\left(1+\frac KBt\right)^{1/2}.
]
Its Taylor coefficients are
[
\alpha_j=2\sqrt{NaB}\binom{1/2}{j}\left(\frac KB\right)^j.
]
In particular,
[
|\alpha_3|
\ll\sqrt N\,a^{1/2}B^{-5/2}K^3
\ll\frac{\sqrt N}{Xq_0^{3/2}}K^3
=:C_3(X)K^3,
\qquad
C_3(X)=\frac{\sqrt N}{Xq_0^{3/2}}.
\tag{50.1}
]
Since (X\ge q_0=N^{1/5}), we have (C_3(X)\le1).
Thus the nearest-integer cubic coordinate (q_3), reduced modulo
(K^3), occupies only
[
|\mathcal Q_3|\ll1+C_3(X)K^3
\tag{50.2}
]
values, with no modular wrap.

The quartic coefficient satisfies
[
|\alpha_4|
\ll\frac{\sqrt N}{X^{3/2}q_0^2}K^4
=:C_4(X)K^4.
\tag{50.3}
]
Choose
[
\boxed{
K\asymp\left(\frac{X}{C_3(X)}\right)^{1/7}
=\left(\frac{X^2q_0^{3/2}}{\sqrt N}\right)^{1/7}.
}
\tag{50.4}
]
Then
[
C_4(X)K^4
\ll
\left(\frac{N^3}{X^5q_0^{16}}\right)^{1/14}
\le N^{-3/35}.
\tag{50.5}
]
The entire Taylor tail from degree four onwards is therefore
(O(N^{-3/35})) on the fixed complex disk used in Li's analytic
interpolation argument. It can be absorbed into the weight with
uniformly bounded exponential growth; no fourth coordinate is required.

The required cubic curvature condition is the (R=3) version of Li's
condition:
[
N aK^8\ll B^7.
\tag{50.6}
]
Using (a\ll\sqrt{X/q_0}) and (B\gg X/a), its left-to-right ratio
is bounded by
[
\frac{NaK^8}{B^7}
\ll\frac{NK^8}{X^3q_0^4}
\ll
\left(\frac{N^3}{X^5q_0^{16}}\right)^{1/7}
\le N^{-6/35}.
\tag{50.7}
]
Also (K\ll\sqrt{Xq_0}\ll B), so the block geometry condition
(8K\le B) holds for sufficiently large (N).

For a cubic moment table, fixing (q_2,q_3,r) leaves the (K)
moments indexed by (q_1\bmod K), computed by one length-(K)
Bluestein FFT. There are (K^2) choices of (q_2), only
(O(1+C_3K^3)) choices of (q_3), and polylogarithmically many
polynomial moments (r). Hence the table construction costs
[
\boxed{
\widetilde O\left(K^3(1+C_3K^3)\right)
=\widetilde O(K^3+C_3K^6).
}
\tag{50.8}
]
This is the direct cubic analogue of Li's Lemma 10; its proof is the
same FFT-in-(q_1) construction, with (q_4) omitted. Li's Theorem 8
interpolation argument also applies with the Taylor polynomial stopped
at degree three, using (50.5) as the absorbed analytic remainder.

The number of high-cone block queries in the shell is
[
\widetilde O(X/K);
]
the (O(\sqrt{X/q_0})) row-end fragments are smaller. With (50.4),
[
C_3K^7\asymp X,
]
so (C_3K^6\asymp X/K). Also (K^3\le X/K) throughout
(q_0\le X\le N^{7/19}). The table plus query cost is therefore
[
\boxed{
T_X\ll\widetilde O\left(C_3(X)^{1/7}X^{6/7}\right)
=\widetilde O\left(N^{1/14}q_0^{-3/14}X^{5/7}\right).
}
\tag{50.9}
]
This increases with (X), so summing dyadically through
(M=N^{7/19}) gives
[
\boxed{
T_{\rm high,finite}(M)
=\widetilde O\left(N^{194/665}\right),
\qquad
\frac{194}{665}=0.291729\ldots.
}
\tag{50.10}
]
This improves the quartic specialization (M^{6/7}=N^{6/19})
from §47/§49.1. It is still above (4/15), so it does not finish the
first-Riesz target. It is a finite-shell evaluator only; the
undamped reciprocal tail (R>M) remains untouched.

The only Li-paper facts used here are its general Taylor/moment
construction and the FFT-in-(q_1) lemma. Li remarks that degree three
does not improve the *unrestricted* divisor-sum problem because its
curvature forces too many blocks; (50.1)–(50.7) show why that conclusion
does not carry over to this strongly restricted high-slope cone.


## 51. Two-scale Gevrey smoothing gives a conditional \(26/85\) first-Riesz target

The undamped \(-1\) in §§39–40 is attached to the *difference*
between an unsmoothed kink and its smoothed version. It is not forced
on the original first-Riesz problem. The exact compact-bump identity
in proof-ledger §7.1 allows us to smooth the first Riesz mean itself
and pay for the local correction. This replaces the infinite
point-kink tail by a Gevrey-decaying dual weight.

This is the most promising current route to a complete exponent below
Li's \(9/28\). It remains conditional on the high/low cone identity
and on the cubic-table proof being carried through for the actual
order-two Riesz Voronoï weight.

### 51.1 Exact smoothing and the high-frequency cutoff

Use the existing exact identity
\[
R_1(\bar x)=
\int_{-1}^1\eta(u)R_1((s+Lu)^2)\,du
+\sum_{(s-L)^2<k<(s+L)^2}d(k)c_{s,L}(k),
\]
where \(\eta\) is the compact Gevrey-2 bump from proof-ledger §7.1.
The correction has \(H+O(1)\) terms when \(L=H/(4\sqrt N)\).
Factoring these integers costs
\[
T_{\rm corr}=H N^{o(1)}
\]
expected bit operations by the same Lenstra--Pomerance subroutine used
by Li. The weights \(c_{s,L}(k)\) are evaluated to the required
precision using the existing quadrature interface.

The averaged first Riesz mean has an order-two Voronoï expansion.
Its oscillatory dual weight is an entire Gevrey transform evaluated
at
\[
\xi_m\asymp H\sqrt{m/N}.
\]
The bound in proof-ledger §7.2 gives stretched-exponential decay
\[
|W_H(m)|\ll N^{O(1)}m^{O(1)}
\exp\left(-c(H^2m/N)^{1/4}\right).
\]
Consequently, for any fixed sufficiently large \(C\), the dual sum
can be truncated at
\[
\boxed{M=\frac{N}{H^2}(\log N)^4}
\tag{51.1}
\]
with total tail \(O(N^{-A})\) for any prescribed fixed \(A\), by
increasing \(C\). Unlike the correction-difference multiplier
\(\widehat\rho-1\), the averaged term carries \(\widehat\rho\)
itself; there is no non-decaying \(-1\) tail.

### 51.2 Keep the spatial cone cut independent of the smoothing width

Fix the spatial square side
\[
X=N^{2/5}.
\]
The exterior/high frequency cone has slope boundary
\[
q_0=\frac{N}{X^2}=N^{1/5}.
\]
This is determined by the spatial partition, not by the Gevrey
smoothing width \(H\). Moving the smoothing width changes the product
cutoff \(M\), but it changes the moving slope boundary by only
\[
\Delta q\asymp\frac{H}{X^2}
=N^{26/85-4/5+o(1)}
=N^{-42/85+o(1)}=o(1).
\]
Thus the high-cone table may retain the fixed ratio restriction
\(b\ge q_0a\) while \(H\) is optimized separately. The low cone is
taken as the already-handled component; no new low-cone estimate is
claimed in this section.

### 51.3 Cubic Li table for the smoothed order-two Riesz weight

On a high-cone product shell \(Y\le aB<2Y\), \(B\ge q_0a\), the
phase is still
\[
2\sqrt{Na(B+Kt)}.
\]
The cubic coefficient and quartic remainder are exactly those in
§50:
\[
C_3(Y)=\frac{\sqrt N}{Yq_0^{3/2}},
\qquad
K\asymp(Y/C_3(Y))^{1/7}.
\]
For \(q_0=N^{1/5}\) and \(Y\ge q_0\), the quartic remainder is
\[
C_4(Y)K^4
\ll\left(\frac{N^3}{Y^5q_0^{16}}\right)^{1/14}
\le N^{-3/35}.
\]
The cubic curvature ratio is at most
\[
\frac{NaK^8}{B^7}
\ll\left(\frac{N^3}{Y^5q_0^{16}}\right)^{1/7}
\le N^{-6/35}.
\]
So the integer phase may again be truncated at degree three.

The actual analytic weight is now the smoothed Riesz weight
\[
W_H(m)=m^{-3/4}\widehat\eta\left(cH\sqrt{m/N}\right)
\]
up to fixed powers of \(N\), smooth prefactors, and harmless
normalization constants. It satisfies the Bernstein-ellipse condition
in Li's Theorem 8. On \(m=a(B+Kt)\), the imaginary part of its Gevrey
argument is bounded by
\[
O\left(H\sqrt{Y/N}\,\frac KB\right).
\]
Since \(Y\le M=N H^{-2}(\log N)^4\), this is
\[
O((\log N)^2K/B),
\]
which is \(N^{-c+o(1)}\) on the high-cone blocks. The polynomial
factor \(m^{-3/4}\) is analytic on the same ellipse because
\(\Re(B+Kt)>0\). Thus the same cubic moment tables apply to this
weight; the global \(N^{O(1)}\) amplitude costs only \(O(\log N)\)
extra precision bits.

From §50, the total finite high-cone table/query cost through \(M\)
is
\[
\boxed{
T_{\rm high,finite}
=\widetilde O\left(N^{1/35}M^{5/7}\right).
}
\tag{51.2}
\]

### 51.4 Optimize the two high-side costs

Write \(H=N^h\). Then \(M=N^{1-2h+o(1)}\), so
\[
T_{\rm high,finite}
=N^{1/35+(5/7)(1-2h)+o(1)}.
\]
The local correction costs \(N^{h+o(1)}\). Balance:
\[
h=\frac1{35}+\frac57(1-2h)
\quad\Longleftrightarrow\quad
\boxed{h=\frac{26}{85}.
}
\]
Therefore
\[
H=N^{26/85},\qquad
M=N^{33/85+o(1)},
\]
and both high-side costs are
\[
\boxed{N^{26/85+o(1)}.}
\tag{51.3}
\]
The existing low-cone target \(N^{4/15+o(1)}\) is smaller:
\[
\frac4{15}<\frac{26}{85}<\frac9{28}.
\]
More precisely,
\[
\frac{26}{85}-\frac4{15}=\frac2{51},
\qquad
\frac9{28}-\frac{26}{85}=\frac{37}{2380}.
\]
Thus, **conditional on the stated exact cone partition and the
cubic-table implementation**, the first Riesz mean has a candidate
expected bit complexity
\[
\boxed{T_{R_1}(N)=N^{26/85+o(1)},}
\]
strictly below Li's \(N^{9/28+o(1)}\) expected-time algorithm for
\(D(N)\).

This is not yet a theorem. The remaining high-side obligations are:
1. prove that the fixed \(q_0=N^{1/5}\) spatial cone split is the exact
   partition of the *smoothed order-two Voronoï dual sum*, including
   the moving boundary, axes, and all endpoint terms;
2. write out the degree-three selected-key FFT table for the actual
   \(W_H\), with its bit-precision and coefficient-norm bounds;
3. sum the cubic-table Taylor error and Gevrey tail with the global
   \(N^{O(1)}\) amplitude, leaving total absolute error below \(1/2\);
4. retain the local correction's \(H N^{o(1)}\) factorization cost and
   its precision budget in the final exact-rounding statement.

The key structural point is that this route does **not** evaluate the
undamped reciprocal cone by another B-process. It changes the exact
representation first: smooth the kink, pay a short local correction,
and evaluate only a finite, decaying high cone. If the cone interface
and cubic-table ledger close, the reciprocal-cone obstruction is
bypassed rather than solved term by term.




## 52. Direct two-dimensional Li tables do not share enough keys

This section tests the proposed tensor-product moment table for the
primitive reciprocal phase. It rejects the most straightforward
two-dimensional extension, not all possible joint algorithms.

On the top denominator band \(q\asymp\sqrt N\), the reduced numerator
satisfies \(p\ll P_*:=N^{7/38}\), and the lattice region contains
\[
V\asymp\frac{N}{q_0}=N^{13/19}
\]
pairs. Take a rectangular block
\[
p=P+Lu,\qquad q=B+Kv,\qquad 0\le u<L,\quad0\le v<K.
\]
The phase expansion begins
\[
\begin{aligned}
-\frac{N(P+Lu)}{B+Kv}
={}&-\frac{NP}{B}-\frac{NL}{B}u
+\frac{NPK}{B^2}v
+\frac{NLK}{B^2}uv\\
&-\frac{NPK^2}{B^3}v^2
-\frac{NLK^2}{B^3}uv^2+\cdots.
\end{aligned}
\tag{52.1}
\]
For normalized lattice coordinates \(u/L,v/K\), the bilinear
coefficient has key modulus \(LK\):
\[
q_{11}\equiv\operatorname{nint}\left(\frac{NLK}{B^2}\right)
\pmod{LK}.
\]
As \(B\) traverses a fixed proportional subinterval of
\([\sqrt N/2,3\sqrt N/4]\), \(N/B^2\) traverses an interval of
constant length. If \(LK\ll\sqrt N/K\), the block starts sample
\(\asymp LK\) distinct \(q_{11}\)-keys. At the balanced block lengths
below, the quadratic coefficients \(NPK^2/B^3\) and \(NLK^2/B^3\)
are \(o(1)\), so the bilinear key is already the first nontrivial
nonlinear table coordinate.

For each fixed \(q_{11}\), a tensor Li table must provide the
\(LK\) moments indexed by the two linear keys
\[
q_{10}\pmod L,\qquad q_{01}\pmod K.
\]
A direct two-dimensional FFT therefore costs \(\widetilde O(LK)\)
per bilinear slice. Since there are \(\asymp LK\) such slices, the
table cost is
\[
\widetilde O((LK)^2).
\]
The number of block queries is
\[
\widetilde O\left(\frac{V}{LK}\right).
\]
Balancing these gives
\[
LK\asymp V^{1/3}=N^{13/57},
\qquad
T\asymp V^{2/3}=N^{26/57}
=N^{0.45614\ldots}.
\tag{52.2}
\]
This is much worse than \(4/15\), and even worse than the one-dimensional
\(N^{33/76+o(1)}\) key-count barrier in §49. It shows that simply
tensoring Li's table over numerator and denominator does not create
useful reuse.

A faster joint method would need to exploit the bilinear Fourier
kernel \(e(q_{11}uv/(LK))\) *without* tabulating all \(LK\) linear
frequencies for each of \(LK\) mixed keys. This is a genuinely
different algorithmic primitive (for example, a structured partial
Fourier transform), not a routine tensor product of Li's construction.


## 53. The second and higher discrete Riesz means: exact lift, but no automatic exponent gain

The incorrect endpoint argument in §43 is withdrawn in §44. The
correct higher Riesz family is the *binomial* family
\[
S_k(N)=\sum_{n\le N}\binom{N-n}{k}d(n),
\qquad S_0(N)=D(N).
\]
It has the exact forward-difference relation
\[
S_k(N+1)-S_k(N)=S_{k-1}(N).
\tag{53.1}
\]
Since \(S_1(N+1)=R_1(N)\), iteration gives
\[
\boxed{
R_1(N)=\Delta^{k-1}S_k(N+1),
\qquad
\Delta F(N)=F(N+1)-F(N).
}
\tag{53.2}
\]
In particular, the *next* Riesz mean already gives the especially
simple identity
\[
\boxed{
R_1(N)=S_2(N+2)-S_2(N+1).
}
\tag{53.3}
\]
No separate \(D(N)\) computation is required.

### 53.1 Exact compact correction for the second Riesz mean

The positive bump in proof-ledger §7.1 works exceptionally well for
\(R_1\) because its kernel is affine below the transition. For a
quadratic kernel, ordinary averaging leaves a variance term extending
over every \(n\) below the window. This can be fixed with a *signed
moment-corrected Gevrey bump*.

Let \(\rho\) be the even normalized Gevrey-2 bump already used in
§7.1, and write
\[
\mu_2=\int u^2\rho(u)\,du,\qquad
\mu_4=\int u^4\rho(u)\,du.
\]
Define
\[
\boxed{
\eta_2(u)=
\rho(u)-\frac{\mu_2}{2}\rho''(u)
+\frac{6\mu_2^2-\mu_4}{24}\rho^{(4)}(u).
}
\tag{53.4}
\]
Integration by parts gives
\[
\int\eta_2=1,\qquad
\int u^j\eta_2(u)\,du=0\quad(1\le j\le4).
\tag{53.5}
\]
It is compactly supported and Gevrey-2, but it is signed. Its Fourier
transform is
\[
\boxed{
\widehat{\eta_2}(\xi)=
\left[
1+\frac{\mu_2}{2}(2\pi\xi)^2
+\frac{6\mu_2^2-\mu_4}{24}(2\pi\xi)^4
\right]\widehat\rho(\xi),
}
\tag{53.6}
\]
so it retains the same stretched-exponential decay, up to a fixed
polynomial factor.

For real \(x\), use the continuous interpolation
\[
G_2(x,n)=\frac12\left((x-n)_+^2-(x-n)_+\right).
\]
At integral \(N\),
\[
\sum_n d(n)G_2(N,n)=S_2(N),
\]
because \(G_2(N,n)=\binom{N-n}{2}\) for \(n\le N\).

Put \(s=\sqrt N\), \(x(u)=(s+Lu)^2\), and
\(x_\pm=(s\pm L)^2\). Since \(x(u)-N\) is quadratic in \(u\),
(53.5) implies
\[
\int\eta_2(u)(x(u)-N)\,du=0,\qquad
\int\eta_2(u)(x(u)-N)^2\,du=0.
\]
Thus every polynomial of degree at most two in \(x(u)\) is reproduced
at \(N\). In particular, for each \(n\le x_-\),
\[
G_2(N,n)=\int\eta_2(u)G_2(x(u),n)\,du.
\]
For \(n\ge x_+\), both sides vanish. Therefore the exact correction
\[
c_2(n)=G_2(N,n)-\int\eta_2(u)G_2(x(u),n)\,du
\]
is supported only on \(x_-<n<x_+\). We obtain the exact identity
\[
\boxed{
S_2(N)=
\int_{-1}^1\eta_2(u)S_2((\sqrt N+Lu)^2)\,du
+\sum_{x_-<n<x_+}d(n)c_2(n).
}
\tag{53.7}
\]
With \(L=H/(4\sqrt N)\), the correction has \(H+O(1)\) terms.
The two values in (53.3) have overlapping windows, so their union
still contains only \(H+O(1)\) integers. Factoring the local
correction therefore costs \(H N^{o(1)}\) expected operations.

This is a genuine higher-Riesz smoothing identity. The positivity of
the original bump is not needed for the algebraic identity or for
Fourier decay; the price is that the correction weights and quadrature
are signed.

### 53.2 The order-two dual amplitude and its finite difference

For \(r\ge1\), define the continuous power Riesz mean
\[
P_r(x)=\frac1{r!}\sum_{n\ge1}d(n)(x-n)_+^r.
\]
Its Mellin transform is exactly
\[
\boxed{
P_r(x)=\frac1{2\pi i}
\int_{(c)}
\frac{\zeta(s)^2x^{s+r}}
{s(s+1)\cdots(s+r)}\,ds,
\qquad c>1.
}
\tag{53.8}
\]
Indeed,
\[
\frac1{r!}\int_n^\infty
(x-n)^r x^{-s-r-1}\,dx
=\frac{n^{-s}}{s(s+1)\cdots(s+r)}.
\]
For the second binomial mean,
\[
S_2(x)=P_2(x)-\frac12P_1(x).
\tag{53.9}
\]

After the divisor functional equation, the saddle in the dual
variable has height \(t\asymp\sqrt{mx}\). The extra denominator
\((s+1)(s+2)\) in (53.8) contributes two extra powers of \(t^{-1}\)
relative to \(P_0\). The leading oscillatory symbol is therefore
\[
\boxed{
P_r:\qquad
C_r x^{r/2+1/4}d(m)m^{-r/2-3/4}
e\!\left(2\sqrt{mx}+\theta_r\right),
}
\tag{53.10}
\]
with \(C_r\) and \(\theta_r\) depending only on the fixed order.
For \(S_2\), the \(P_2\) symbol is
\[
C_2 N^{5/4}d(m)m^{-7/4}
e\!\left(2\sqrt{Nm}+\theta_2\right),
\tag{53.11}
\]
and the \(-P_1/2\) term is lower by a factor
\((m/N)^{1/2}\) throughout \(m=o(N)\).

Now apply the exact first difference in (53.3). At the phase level,
\[
e(2\sqrt{(N+2)m})-e(2\sqrt{(N+1)m})
=
\left(2\pi i\sqrt{\frac mN}
+O\!\left(\frac mN+\frac{\sqrt m}{N^{3/2}}\right)\right)
e(2\sqrt{Nm}),
\tag{53.12}
\]
up to the harmless choice of the central phase. Thus the extra
\(m^{-1/2}\) in the order-two Riesz amplitude is canceled:
\[
N^{5/4}m^{-7/4}
\left(\frac mN\right)^{1/2}
=
N^{3/4}m^{-5/4}.
\tag{53.13}
\]
The constant and phase also match the first-Riesz symbol after the
standard Voronoï normalization: the finite difference contributes
the missing \(2\pi i\) and \(+\pi/2\) phase. This is forced globally
by the exact identity (53.3).

So the higher Riesz mean has a smoother-looking dual coefficient,
but the finite difference that recovers \(R_1\) removes exactly the
extra smoothing at each high frequency. It does not produce an
additional power of \(m\)-decay in the target.

### 53.3 General order: the same cancellation persists

The exact binomial polynomial has the Stirling expansion
\[
\binom{x-n}{k}
=\sum_{r=1}^k
\frac{r!\,s(k,r)}{k!}\,
\frac{(x-n)_+^r}{r!}
\quad(x\ge n),
\]
where \(s(k,r)\) are the signed Stirling numbers of the first kind.
Its top term is \(P_k\). For \(m=o(N)\), the successive power-Riesz
symbols in (53.10) differ by factors \((N/m)^{1/2}\), so the top
order-\(k\) symbol controls the high-frequency envelope:
\[
A_k(N,m)\asymp
N^{k/2+1/4}d(m)m^{-k/2-3/4}.
\tag{53.14}
\]
On the other hand, each unit finite difference in \(N\) contributes
\[
e(2\sqrt{(N+1)m})/e(2\sqrt{Nm})-1
\asymp \sqrt{m/N}.
\]
The \(k-1\) differences in (53.2) therefore give
\[
\boxed{
A_k(N,m)\left(\sqrt{\frac mN}\right)^{k-1}
\asymp N^{3/4}d(m)m^{-5/4}.
}
\tag{53.15}
\]
The same conclusion follows from the exact Mellin denominator:
the \(k\) extra powers of \(s^{-1}\) in the order-\(k\) Riesz kernel
are canceled by the \(k-1\) finite differences, leaving the first
Riesz transform's one-integration factor.

For fixed \(k\), the higher-order smoothing correction can also be
made compact. Choose an even compact Gevrey bump \(\eta_k\) with
\[
\int\eta_k=1,\qquad
\int u^j\eta_k(u)\,du=0\quad(1\le j\le2k).
\tag{53.16}
\]
Such a function is obtained from the base bump by adding a linear
combination of its even derivatives through order \(2k\); the moment
system is triangular. Its Fourier transform is a polynomial of
degree \(2k\) times the original Gevrey transform. Since
\((\sqrt N+Lu)^2-n\) is quadratic in \(u\), every polynomial Riesz
kernel of degree at most \(k\) is reproduced below the transition.
Thus the local correction remains supported on \(H+O(1)\) integers.
For every fixed \(k\), the polynomial Fourier factor changes only
constants and logarithmic factors in the spectral cutoff.

### 53.4 Complexity conclusion

The phase of the high-cone dual sum remains \(2\sqrt{Nab}\) for every
Riesz order. The cubic Taylor coefficient, the high-slope restriction,
and the Li moment-table key counts are unchanged. For fixed \(k\), the
higher-order analytic weight is still holomorphic on the same Bernstein
ellipses; its extra factor \(m^{-k/2}\) and the fixed polynomial
\(\widehat\eta_k/\widehat\rho\) cost only \(O_k(\log N)\) extra
precision and \(N^{o(1)}\) overhead.

Consequently the same high-cone table and local-correction balance is
\[
H \quad\hbox{versus}\quad
N^{1/35}(N/H^2)^{5/7},
\]
and still gives
\[
\boxed{H=N^{26/85},\qquad T=N^{26/85+o(1)}.}
\tag{53.17}
\]
Taking the second, third, or any other *fixed* Riesz order does not
lower the \(26/85\) exponent within this Li-table plus local-correction
architecture. It changes the intermediate representation, but the
finite differences required to recover the first mean restore the
same high-frequency symbol.

This is a useful negative result, not a general impossibility theorem.
A gain would require something beyond ordinary finite differencing:
for example, a shared evaluator that exploits cancellation between
the \(k\) neighboring Riesz transforms *before* evaluating their
high-frequency sums, or a new local-correction algorithm that costs
less than \(H\). For growing \(k\), one also needs uniform bounds for
the moment-corrected Gevrey bump and its polynomial Fourier factor;
the fixed-order argument alone does not justify letting \(k\to\infty\).


## 54. Exact matching identity: the reciprocal partial Riesz block plus the spline correction

This section puts the returned partial Riesz primitive from §§26 and 10.29 in exactly the same coordinates as the higher-order compact transition in §1. The result is an exact *joint-evaluation identity*. It does not identify the local correction with the Riesz block by itself; rather, their sum is the high-order filtered column sum.

Let
\[
T\in\mathbb Z_{>0},\qquad
r(u)=u_+,\qquad
q_{s,h}(u)=\Phi_{s,h}(u)-r(u),
\]
with \(\Phi_{s,h}\) and \(c_j\) as in §1. Then \(q_{s,h}\) is supported on \([-sh,0]\), and for integers \(1\leq v<sh\),
\[
q_{s,h}(-v)=\Phi_{s,h}(-v).
\]
Thus the full local transition correction at \(T=N+1\) is
\[
\mathcal C_{s,h}(T)
=\sum_{x,y\geq1}q_{s,h}(T-xy)
=\sum_{v=1}^{sh-1}\Phi_{s,h}(-v)d(T+v).
\tag{54.1}
\]

For an arbitrary integer column cutoff \(A\geq1\), define the *matching partial correction*
\[
\mathcal Q_A(T)
=\sum_{x=1}^{A}\sum_{y\in\mathbb Z}q_{s,h}(T-xy)
=\sum_{v=1}^{sh-1}\Phi_{s,h}(-v)
  \#\{x\leq A:x\mid T+v\},
\tag{54.2}
\]
and the partial first Riesz mean
\[
\mathcal R_A(T-1)
=\sum_{x=1}^{A}\sum_{y\geq1}(T-xy)_+.
\tag{54.3}
\]
The \(y\)-sum in (54.2) is automatically over positive \(y\), because \(q_{s,h}(T-xy)\ne0\) forces \(T<xy<T+sh\).

### 54.1 Fourier transform of the compact correction

With
\[
\widehat f(\xi)=\int_{\mathbb R}f(u)e^{-2\pi i\xi u}\,du,
\]
the distributional derivative is
\[
\Phi_{s,h}^{(s+1)}
=h^{1-s}\sum_{j=0}^{s}c_j\delta_{-jh}.
\]
Consequently, for \(\xi\ne0\),
\[
\widehat\Phi_{s,h}(\xi)
=\frac{h^{1-s}}{(2\pi i\xi)^{s+1}}
  \sum_{j=0}^{s}c_j e(jh\xi).
\tag{54.4}
\]
The ramp has the nonzero-frequency transform
\[
\widehat r(\xi)=-\frac1{4\pi^2\xi^2}.
\]
Since \(q_{s,h}=\Phi_{s,h}-r\),
\[
\boxed{\displaystyle
\widehat q_{s,h}(\xi)
=\widehat\Phi_{s,h}(\xi)+\frac1{4\pi^2\xi^2},
\qquad \xi\ne0.
}
\tag{54.5}
\]
The apparent pole at zero cancels: the binomial moments of \(c_j\) make the leading term of (54.4) equal to \(-1/(4\pi^2\xi^2)\). This is consistent with the compact support of \(q_{s,h}\).

The zero mode is explicit. Integrating the truncated powers gives
\[
\begin{aligned}
\widehat q_{s,h}(0)
&=\int_{-sh}^{0}\Phi_{s,h}(u)\,du\\
&=\frac{h^2}{(s+1)!}\sum_{j=0}^{s}c_jj^{s+1}\\
&=\boxed{-\frac{(s-1)(3s+2)}{24}h^2}.
\end{aligned}
\tag{54.6}
\]
For the last equality, write
\[
\sum_jc_jj^{s+1}
=-s!\left(\frac{s+1}{2}\,\left\{\begin{matrix}s+1\\s\end{matrix}\right\}
-\frac1s\,\left\{\begin{matrix}s+2\\s\end{matrix}\right\}\right),
\]
and use
\[
\left\{\begin{matrix}s+1\\s\end{matrix}\right\}
=\binom{s+1}{2},\qquad
\left\{\begin{matrix}s+2\\s\end{matrix}\right\}
=\binom{s+2}{3}+3\binom{s+2}{4}.
\]

### 54.2 Exact periodization and the Bernoulli/Riesz identity

For each positive integer \(x\), Poisson summation applies to the compact, piecewise-polynomial function \(q_{s,h}\):
\[
\begin{aligned}
\sum_{y\in\mathbb Z}q_{s,h}(T-xy)
&=\frac1x\sum_{k\in\mathbb Z}
  \widehat q_{s,h}(k/x)e(kT/x)\\
&=\frac{\widehat q_{s,h}(0)}x
 +\frac{x}{4\pi^2}\sum_{k\ne0}\frac{e(kT/x)}{k^2}
 +\frac1x\sum_{k\ne0}\widehat\Phi_{s,h}(k/x)e(kT/x).
\end{aligned}
\]
Using
\[
B_2(\{u\})=\frac1{2\pi^2}\sum_{k\ne0}\frac{e(ku)}{k^2},
\]
we obtain
\[
\boxed{\displaystyle
\sum_{y\in\mathbb Z}q_{s,h}(T-xy)
=\frac{\widehat q_{s,h}(0)}x
+\frac{x}{2}B_2(\{T/x\})
+\frac1x\sum_{k\ne0}\widehat\Phi_{s,h}(k/x)e(kT/x).
}
\tag{54.7}
\]

Define
\[
\mathcal S_{\Phi,A}(T)
=\sum_{x=1}^{A}\frac1x
  \sum_{k\ne0}\widehat\Phi_{s,h}(k/x)e(kT/x),
\qquad
H_A=\sum_{x=1}^{A}\frac1x.
\]
Summing (54.7) over \(x\leq A\), and using the exact Bernoulli-to-Riesz identity
\[
\sum_{x=1}^{A}xB_2(\{T/x\})
=T^2H_A-TA+\frac{A(A+1)}{12}
-2\mathcal R_A(T-1),
\]
gives the central identity
\[
\boxed{\displaystyle
\begin{aligned}
\mathcal R_A(T-1)+\mathcal Q_A(T)
={}&
\left(\frac{T^2}{2}
-\frac{(s-1)(3s+2)}{24}h^2\right)H_A\\
&-\frac{TA}{2}+\frac{A(A+1)}{24}
+\mathcal S_{\Phi,A}(T).
\end{aligned}
}
\tag{54.8}
\]
There are no asymptotic errors in (54.8). In repository notation,
\[
\mathcal R_A(T-1)=\operatorname{weightedS1}(T-1,A+1).
\]
Thus the exact partial Riesz primitive returned by the reciprocal-cone calculation and the *same-cutoff* partial spline correction are not separate objects: their sum is the high-order filtered column sum (54.8).

The filtered Fourier sum is itself a finite Bernoulli-polynomial sum. For \(s\geq2\), the Fourier series
\[
\sum_{k\ne0}\frac{e(ku)}{k^{s+1}}
=-\frac{(2\pi i)^{s+1}}{(s+1)!}B_{s+1}(\{u\})
\]
and (54.4) give
\[
\boxed{\displaystyle
\mathcal S_{\Phi,A}(T)
=-\frac{h^{1-s}}{(s+1)!}
 \sum_{x=1}^{A}x^s
 \sum_{j=0}^{s}c_j
 B_{s+1}\!\left(\left\{\frac{T+jh}{x}\right\}\right).
}
\tag{54.9}
\]
So the infinite \(k\)-sum has an exact closed form; no truncation of that Fourier series is necessary.

### 54.3 Why this is the relevant matching, and its limit

The reciprocal-cone complete-saddle calculation returns
\[
\mathcal R_A(T-1)
\]
with \(A\) determined by its reciprocal cutoff (in §26, \(A\asymp\sqrt{N/M}\)). Identity (54.8) holds for **every** \(A\), not only for a root-half cutoff. Therefore we can set \(A\) equal to that exact returned cutoff and match the complementary local term to
\[
\mathcal Q_A(T)
=\sum_{v<sh}\Phi_{s,h}(-v)\,
  \#\{x\leq A:x\mid T+v\}.
\]
This is the precise overlap that was missing from the earlier scale-only comparison.

There is a genuine joint-evaluation opportunity: whenever the reciprocal-cone analysis and the local recursion would separately produce \(\mathcal R_A\) and \(\mathcal Q_A\), replace the pair by the single filtered expression on the right of (54.8). Equivalently, one can regard (54.9) as a high-order Bernoulli evaluator for their sum. This avoids charging the returned partial Riesz block a second time if the filtered column sum is already part of the smoothed positive-quadrant calculation.

This is **not** a cancellation of \(\mathcal R_A\) against \(\mathcal Q_A\) alone. Their sum is generally nonzero and equals an explicit polynomial/harmonic term plus \(\mathcal S_{\Phi,A}\). Nor does (54.8) by itself prove a faster algorithm: (54.9) still has an \(x\leq A\) sum, and the same-cutoff divisor prefix in (54.2) needs a shared evaluator or the existing polynomial-weight/Farey machinery. The remaining columns \(x>A\) of the full local correction are not represented by \(\mathcal Q_A\); they must remain assigned to the complementary cone/central region.

The important correction to the previous audit is therefore:
- the point-kink reciprocal tail's partial Riesz block is exactly paired with a partial piece of the higher-order transition correction at the **same integer cutoff**;
- their sum has an exact order-\((s+1)\) Bernoulli representation with \(s+1\)-st order Fourier decay;
- the next algorithmic target is to evaluate (54.8) jointly on the existing Farey/polynomial-moment traversal, rather than evaluating the partial Riesz prefix and local divisor correction independently.

This identity supplies the algebraic interface; it does not yet close the mode-count, branch-count, or certified bit-cost ledger.


## 55. Piecewise-polynomial bands and the actual order/cutoff tradeoff

The exact identity (54.8) suggests an implementation that is particularly compatible with the repository's generic paired top loop. The local correction is not a generic smooth function: it is a sum over only \(s\) product bands, with an exact polynomial of degree \(s\) on each band.

### 55.1 Exact polynomial on each transition band

Write \(v=xy-T\). For integers \(j=0,\ldots,s-1\), on the half-open band
\[
jh<v\leq(j+1)h
\]
only the terms \(\ell\geq j+1\) in \(\Phi_{s,h}(-v)\) are nonzero. Therefore
\[
\boxed{\displaystyle
P_j(v):=\Phi_{s,h}(-v)
=\frac{h^{1-s}}{s!}
  \sum_{\ell=j+1}^{s}c_\ell(\ell h-v)^s,
\qquad jh<v\leq(j+1)h.
}
\tag{55.1}
\]
Each \(P_j\) is a rational polynomial of degree at most \(s\). The endpoint convention is exact: adjacent polynomials agree at their shared knot, and \(P_{s-1}(sh)=0\). Hence
\[
\boxed{\displaystyle
\mathcal Q_A(T)=
\sum_{j=0}^{s-1}
\ \sum_{\substack{x\leq A,\ y\geq1\\
T+jh<xy\leq T+(j+1)h}}
P_j(xy-T).
}
\tag{55.2}
\]
This is an exact disjoint decomposition into \(s\) weighted hyperbola bands. It avoids factoring the \(sh-1\) integers \(T+v\) individually.

For a fixed column \(x\), the inner \(y\)-range in band \(j\) is explicitly
\[
\left\lfloor\frac{T+jh}{x}\right\rfloor+1
\ \leq y\leq\
\left\lfloor\frac{T+(j+1)h}{x}\right\rfloor.
\tag{55.3}
\]
Because \(P_j(xy-T)\) is polynomial in \(y\) of degree at most \(s\), its sum over (55.3), intersected with any existing tangent-strip interval, is evaluated exactly by Faulhaber moments through degree \(s\).

This is the natural division of labor:
- the generic paired top loop in GenericTopLoop.lean already states the tangent-band telescoping identities with an opaque \(F:\mathbb Z\to R\), so the geometric partition does not need the weight to be affine;
- the polynomial-weight extension supplies exact polynomial moments on isolated polygons and columns;
- for the spline correction, use (55.1)–(55.3) at the product-band endpoints.

The remaining formal interface is to combine the node's tangent interval with the two quotient endpoints in (55.3), and to show the resulting band pieces are disjoint and exhaustive at all floor boundaries. The arbitrary-\(F\) telescope alone does not supply this polynomial-moment implementation.

### 55.2 The high-frequency filter and its cutoff

From (54.4) and \(\sum_j|c_j|\leq(s+1)2^{s-1}\),
\[
|\widehat\Phi_{s,h}(\xi)|
\leq \frac{s+1}{4\pi^{s+1}}h^2(h|\xi|)^{-s-1}.
\]
Relative to the ramp transform \(\widehat r(\xi)=-1/(4\pi^2\xi^2)\), the multiplier obeys
\[
\boxed{\displaystyle
\left|\frac{\widehat\Phi_{s,h}(\xi)}
{\widehat r(\xi)}\right|
\leq(s+1)(\pi h|\xi|)^{-(s-1)}.
}
\tag{55.4}
\]
At the order-two divisor-Voronoi saddle, \(|\xi|\asymp\sqrt{m/N}\). Multiplying the first-Riesz envelope
\(N^{3/4}d(m)m^{-5/4}\) by (55.4), and using
\(d(m)\ll_\epsilon m^\epsilon\), gives for \(s\geq3\)
\[
\boxed{\displaystyle
E_{\rm tail}(M)
\ll_\epsilon
(s+1)N^{3/4}M^{-1/4+\epsilon}
\left(\pi h\sqrt{\frac MN}\right)^{-(s-1)}.
}
\tag{55.5}
\]
This is the leading-symbol tail only; the separate Bessel-symbol and radial-transform remainders still need their own uniform bounds.

A useful diagonal choice is any \(s=s(N)\to\infty\) with
\(s\log s=o(\log N)\), for example
\[
s(N)=\left\lfloor\sqrt{\log\log N}\right\rfloor
\]
once it is at least \(3\). Given any fixed target precision \(N^{-B}\), take
\[
M=\frac{N}{h^2}\,N^{2C/(s-1)}
\tag{55.6}
\]
with \(C\) a sufficiently large constant depending on \(B\). Then
\[
h\sqrt{M/N}=N^{C/(s-1)}
\]
and (55.5) is \(O(N^{-B})\), after choosing \(C\) to dominate the polynomial prefactor. Since \(s\to\infty\), the extra factor \(N^{2C/(s-1)}\) is \(N^{o(1)}\). Thus the effective cutoff remains
\[
M=N^{1+o(1)}/h^2
\]
at the exponent level, while the filter has enough order for any prescribed fixed absolute precision. The coefficient and derivative constants from §1 are \(N^{o(1)}\) for this diagonal order.

### 55.3 Matching the reciprocal cutoff and the local frontier

The reciprocal complete-saddle return has \(A\asymp\sqrt{N/M}\). With (55.6),
\[
A=h\,N^{-C/(s-1)}=hN^{o(1)}.
\]
So the same cutoff \(A\) occurs in both sides of (54.8): it is the returned partial Riesz prefix and the column-restricted local spline correction.

If the transition support is \(W=sh\), the frontier scale indicated by the filtered spectrum is
\[
P\asymp M\asymp N/h^2
\]
up to \(N^{o(1)}\), not \(N/W^2\). The conditional prefix-antichain estimate in proof-ledger §7.3 therefore gives
\[
T_{\rm fallback}
\ll N^{1/6}\sqrt P\,N^{o(1)}
=N^{2/3}/h\cdot N^{o(1)}.
\tag{55.7}
\]
The geometric root-pair stability currently available is for a transition window of size at most \(N^{2/5+o(1)}\). Taking
\[
W=sh=N^{2/5+o(1)}
\quad\Longleftrightarrow\quad
h=N^{2/5+o(1)}
\]
makes (55.7) \(N^{4/15+o(1)}\). The finite cubic high-cone table through \(M=N^{1/5+o(1)}\) costs only
\[
N^{1/35}M^{5/7}=N^{6/35+o(1)}.
\]
Thus the spline filter and exact polynomial local weights are compatible with the existing \(4/15\) frontier scale.

Within this particular frontier estimate and the currently proved \(W\leq N^{2/5+o(1)}\) geometric envelope, increasing the Riesz/spline order does **not** lower the power exponent below \(4/15\): \(s=N^{o(1)}\) changes \(W/h\), the mode cutoff, and the polynomial degree only by subpower factors. To improve the exponent, one needs either a larger admissible transition window with a new paired-geometry theorem, or a local-correction evaluator whose cost is better than (55.7).

This is not a no-go theorem for higher Riesz means. It isolates the exact bottleneck: higher order supplies an arbitrarily strong algebraic spectral filter and an exactly polynomial correction, but the present local-frontier geometry still charges essentially \(N^{2/3}/h\).


### 54.4 Signed identification with the returned reciprocal block

Define the normalized returned Bernoulli block
\[
\mathcal B_A(T):=-\frac12\sum_{x\le A}xB_2(\{T/x\}).
\]
Then (54.7) gives the exact identity
\[
\boxed{\displaystyle
-\mathcal Q_A(T)
=\mathcal B_A(T)
+\frac{(s-1)(3s+2)}{24}h^2H_A
-\mathcal S_{\Phi,A}(T).
}
\tag{54.10}
\]
On the other hand, the reciprocal complete-saddle calculation in §26 gives
\[
\boxed{\displaystyle
\mathcal B_A(T)
=\mathcal R_A(T-1)
-\frac{T^2}{2}H_A+\frac{TA}{2}
-\frac{A(A+1)}{24}.
}
\tag{54.11}
\]
Here the symbol \(N\) in §26 is to be read as the same shifted integer \(T\); for the original input \(N_0\) with weight \(N_0+1-xy\), put \(T=N_0+1\).

Thus the returned block is exactly the Bernoulli component of the **subtracted** local spline correction, with the same sign. This is a shared algebraic component, not an opposite-sign cancellation. In particular, a derivation that has already included \(\mathcal B_A(T)\) must not include that Bernoulli piece a second time when it evaluates \(-\mathcal Q_A(T)\) by (54.10).

Equations (54.10)–(54.11) also make the sign-sensitive limitation explicit: the identity \( \mathcal R_A+\mathcal Q_A=\text{elementary}+\mathcal S_{\Phi,A}\) is exact, but it does not say that the end-to-end target decomposition contains \(\mathcal R_A+\mathcal Q_A\) with those signs. The spline smoothing identity has the form
\[
R_1(T-1)=\sum_{x,y\ge1}\Phi(T-xy)-\mathcal Q_{\infty}(T).
\]
A cancellation in the actual algorithm requires a cellwise derivation showing that the returned reciprocal block and the matching part of this correction enter with opposite coefficients. That global sign/multiplicity match is still open. What is now settled is the local algebra and the precise term that must be shared rather than charged twice.

---

## 56. Growing-order spline with a near-square-root support: a new conditional \(1/6\) target

The previous exponent balances in §§7 and 55 fixed the *total* transition support at \(N^{2/5+o(1)}\). For the spline, however, there are two separate scales:
\[
W=sh\quad\hbox{(total support)},\qquad h\quad\hbox{(knot spacing)}.
\]
The exact Fourier multiplier in (55.4) is controlled by \(h\), whereas the root-rectangle drift is controlled by \(W\). Since the order \(s\) can grow subpolynomially, these scales can be separated without changing either power exponent.

### 56.1 A diagonal choice

Take
\[
s=\left\lfloor\sqrt{\log\log N}\right\rfloor,\qquad
h=\left\lfloor N^{1/2-1/s}\right\rfloor,\qquad
W=sh,
\]
for sufficiently large \(N\). Then
\[
W=sN^{1/2-1/s}=o(\sqrt N),\qquad
h=N^{1/2-o(1)},\qquad
P_h:=\left\lceil\frac N{h^2}\right\rceil=N^{2/s+o(1)}=N^{o(1)}.
\tag{56.1}
\]
The transition still has only \(s=N^{o(1)}\) exact polynomial bands, each of degree \(s=N^{o(1)}\). Their coefficient bit lengths are \(O(s\log N)\), and the derivative constants \(\exp(O(s\log s))\) are \(N^{o(1)}\).

### 56.2 Root stability scales with \(W\sqrt{P_h/N}\), not with \(W\) alone

The balanced floor-quotient estimate used in the root-pair note gives, for \(r\le P_h+1\),
\[
|Q_r^\pm(n_1)-Q_r^\pm(n_0)|
\le 2+O\!\left(W\sqrt{\frac{P_h}{N}}\right)
=O(s),
\tag{56.2}
\]
provided \(n_0,n_1\asymp N\) and \(h\ge N^{1/3+o(1)}\). Indeed
\[
W\sqrt{\frac{P_h}{N}}
\asymp sh\sqrt{\frac{N/h^2}{N}}=s.
\]
The square-root quotient edges satisfy
\[
|X_r^\pm(n_1)-X_r^\pm(n_0)|
\le 1
\]
because \(W/\sqrt N=sN^{-1/s}=o(1)\). Thus the four root-box edges move by \(O(s)\), rather than the constant \(13\) in the fixed \(N^{2/5}\)-window theorem.

The integer split estimate from proof-ledger §4 similarly becomes
\[
|u(n_1)-u(n_0)|
\le 1+O\!\left(W\sqrt{\frac{P_h}{N}}\right)
+O\!\left(\frac{W}{\sqrt N}\right)
=O(s).
\tag{56.3}
\]
At a root branch, the lower-root boundary
\[
Z(t,n)=\frac{Kt-\sqrt{t^2-4pn}}{2p}
\]
has \(\partial_t Z=O(1)\) and
\(\partial_nZ=O(\sqrt{p/N})=O(1/h)\) in the same root regime. Combining these derivative bounds with (56.2)–(56.3) gives \(O(s)\) movement of the first branch polygon parameters \((u_4,v_4,v_5)\).

Therefore the root transition strips and first common-branch polygon differences still have only \(N^{o(1)}\) moment cost per root. Summed over \(P_h=N^{2/s+o(1)}\) roots, their cost is
\[
P_h\,\operatorname{poly}(s,\log N)=N^{o(1)}.
\tag{56.4}
\]
This is a genuine extension of the fixed-window root estimate. It does **not** yet prove the corresponding statement at every depth of the paired trees or close the one-sided branch/leaf mismatch.

### 56.3 The high-slope reciprocal cone is suppressed beyond its first possible product

Keep the spatial square \(X=N^{2/5}\), hence \(q_0=N/X^2=N^{1/5}\). In the high-slope cone \(b\ge q_0a\), every positive integer pair has
\[
ab\ge q_0+1.
\]
Thus there are no finite high-slope modes below \(M=q_0\).

For the order-\(s\) radial tail estimate (7.1), take \(L=s-4\), \(h=N^{1/2-1/s}\), and \(M=q_0=N^{1/5}\). Its exponent is
\[
\begin{aligned}
&\frac74+\frac L2
-\left(L+2\right)\left(\frac12-\frac1s\right)
-\left(\frac54+\frac L2\right)\frac15\\
&\hspace{35mm}
=\frac{19}{10}-\frac{s}{10}-\frac2s.
\end{aligned}
\]
Consequently, **if** the uniform radial-symbol estimate (7.1) is proved for this diagonal order, the high-slope tail is
\[
E_{\rm high}
\le \exp(O(s\log s))N^{19/10-s/10+o(1)}
=N^{-\omega(1)}.
\tag{56.5}
\]
The edge and complete-quadrant replacement bounds (2.2) and (3.3) also become \(N^{-\omega(1)}\) at these scales. This would eliminate the finite high-slope Li table entirely: the first admissible high-slope product is already beyond the high-order radial cutoff.

The qualification is important. Section 7.1 records (7.1) as a suggested radial estimate whose uniform proof is still an explicit obligation. Formula (56.5) is the exponent obtained *assuming that estimate*, not a completed tail theorem.

### 56.4 Conditional local cost and the unresolved central/high-\(m(F)\) transfer

If the local spline correction can be run through the existing prefix-antichain fallback with frontier
\[
m(F)\le P_h=N/h^2,
\]
then Theorem 7.2 charges its fallback by
\[
T_{\rm fallback}
\ll N^{1/6}\sqrt{P_h}\,\operatorname{polylog}N
=N^{1/6+1/s+o(1)}.
\tag{56.6}
\]
Together with the root transition cost (56.4), this suggests the conditional target
\[
\boxed{T(N)=N^{1/6+o(1)}.}
\tag{56.7}
\]

But there is a specific missing theorem, not just routine bookkeeping: the high-\(m(F)\) residual of the local Farey recursion must be identified *exactly* with the transformed positive-quadrant pieces, including the central wedge, axes, and every moving boundary. The high-slope estimate (56.5) alone does not evaluate that central residual. The existing roadmap §5.5 explicitly leaves this high-\(m(F)\)-to-smooth-dual map open. Nor does root-level \(O(s)\) drift prove propagation through the paired trees.

The next decisive lemma is therefore a **cellwise cutoff identity**: for each source Farey cell, split the product-band spline weight into \(m(F)\le P_h\) and \(m(F)>P_h\), and prove that the sum of all high-\(m(F)\) cell contributions equals the corresponding truncated positive-quadrant Bessel transform plus its exact axis/edge terms. The local low part is then charged by (56.6), while the high part is suppressed by the high-order filter and (56.5). Until this cellwise identity and the uniform radial bound are proved, \(1/6\) is a research target, not an algorithmic result.

This is the first scale choice in the current notes that makes the *spectral* cutoff subpolynomial while keeping root-boundary motion subpolynomial. It is worth pursuing before returning to the fixed \(N^{2/5}\)-support balance.
