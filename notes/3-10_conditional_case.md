# A conditional \(N^{3/10+o(1)}\) route from a smoothed partial first-Riesz mean

**Status: conditional architecture and exponent balance; not an end-to-end theorem.**

This note records the strongest coherent \(3/10\) parameter balance currently visible in the partial-Riesz/box-spline route. The point is to make the case auditable: each cost is derived, the quartic block table is used where the cubic table fails, and every missing interface is stated explicitly.

The claim is **not** that the divisor problem has already been solved in \(N^{3/10+o(1)}\). The claim is:

> If the partial-Riesz identity can be joined exactly to the low Farey forest and the restricted high-cone dual sum below, and if the listed endpoint, tail, and bit-precision obligations are discharged, then the resulting evaluator has expected bit complexity \(N^{3/10+o(1)}\).

The factorization step makes this an expected-time statement. No lower bound for the divisor problem, or even for the present algorithmic model, is claimed.

## 1. The three scales

Let
\[
\mathcal R(N)=\sum_{a,b\geq1}(N-ab)_+
\]
be the first Riesz mean; at integer input this is the weighted divisor-pair target. Introduce three independent scales:

- \(L\): half-width of a compact smoothing kernel in the Riesz variable;
- \(Y\): number of initial columns retained in the partial Riesz mean;
- \(Q=N/Y^2\): the slope cutoff produced by the upper endpoint \(a=Y\) in the B-process.

The finite dual product cutoff is
\[
M\asymp \frac{N}{h^2},\qquad h=\frac{2L}{r},\qquad r\asymp\log N.
\]
Thus \(M=N^{1-2\lambda+o(1)}\) when \(L=N^\lambda\). Importantly, \(Q\) and \(M\) are independent parameters in this construction: \(Q\) is set by the partial-column cutoff \(Y\), whereas \(M\) is set by smoothing in \(N\). Do not import the relation \(q_0\asymp N/H^2\) from the separate compact-spatial-cone construction; that is a different transform.

The proposed balance is
\[
\boxed{
L=N^{3/10},\qquad
Y=N^{11/30},\qquad
Q=\frac{N}{Y^2}=N^{4/15},\qquad
M=N^{2/5+o(1)}.
}
\tag{1.1}
\]
The rest of the note explains why all four exponents meet at \(3/10\).

## 2. Smoothing the partial first-Riesz mean

Define
\[
\mathcal R_Y(T)=\sum_{1\leq a\leq Y}\sum_{b\geq1}(T-ab)_+,
\qquad
d_Y(n)=\#\{a\leq Y:a\mid n\}.
\]
Let \(\psi_L\) be the \(r\)-fold convolution of the uniform probability measure on \([-h/2,h/2]\), where \(h=2L/r\) and \(r=\lceil C\log N\rceil\). Then \(\psi_L\) is a symmetric probability measure supported on \([-L,L]\), has mean zero, and
\[
\widehat\psi_L(\xi)
=\left(\frac{\sin(\pi h\xi)}{\pi h\xi}\right)^r.
\tag{2.1}
\]

Put
\[
\mathcal S_{Y,L}(N)=\int_{\mathbb R}\mathcal R_Y(N+t)\,d\psi_L(t).
\]
For the ramp \(u_+=\max(u,0)\), define the one-variable smoothing defect
\[
E_L(u)=\int (u+t)_+\,d\psi_L(t)-u_+.
\]
If \(u\geq L\), the integrand is linear throughout the support and the zero-mean condition gives \(E_L(u)=0\). If \(u\leq-L\), both positive parts vanish. Hence \(E_L\) is supported on \([-L,L]\).

Interchanging the finite divisor sum with the compact integral gives the exact correction identity
\[
\boxed{
\mathcal R_Y(N)-\mathcal S_{Y,L}(N)
=-\sum_{|v|\leq L}E_L(-v)\,d_Y(N+v),
}
\tag{2.2}
\]
with integer endpoints adjusted by floors and ceilings. Equivalently, if the correction is written with coefficients \(c_L(v)\), then
\[
c_L(v)=-E_L(-v).
\]
The sign is negative because \(u\mapsto u_+\) is convex and \(\psi_L\) is a mean-zero probability measure, so \(E_L(u)\geq0\). There are \(O(L)\) terms.

For each integer \(N+v\), factorization gives its divisors and hence \(d_Y(N+v)\). Standard randomized subexponential-in-\(\log N\) factorization has expected cost \(N^{o(1)}\) per integer. Consequently,
\[
T_{\rm correction}=L\,N^{o(1)}.
\tag{2.3}
\]
At \(L=N^{3/10}\), this is \(N^{3/10+o(1)}\) expected time. A deterministic factorization substitute would be needed to remove the expected-time qualification.

## 3. The finite restricted dual region

The exact Bernoulli identity for the partial Riesz mean is
\[
\mathcal R_Y(N)
=\frac{N^2}{2}\sum_{a\leq Y}\frac1a
-\frac{NY}{2}
+\frac{Y(Y+1)}{24}
-\frac12\sum_{a\leq Y}aB_2(\{N/a\}),
\tag{3.1}
\]
where \(B_2(u)=u^2-u+1/6\). Its Fourier expansion gives the reciprocal sum
\[
-\frac{1}{4\pi^2}
\sum_{a\leq Y}a\sum_{n\ne0}\frac{e(nN/a)}{n^2}.
\tag{3.2}
\]

After smoothing in \(N\), the Fourier term acquires the multiplier
\(\widehat\psi_L(n/a)\). Apply Poisson summation in \(a\) to the positive-frequency part. For a fixed \(n\geq1\), the stationary equation for the phase \(Nn/a+ka\) is
\[
a_*=\sqrt{\frac{Nn}{k}},
\qquad
\frac{Nn}{a_*}+ka_*=2\sqrt{Nnk}.
\tag{3.3}
\]
For the positive-frequency cosine sum
\[
O_{Y,L}(N)=\sum_{a\leq Y}\sum_{n\geq1}
\frac{a}{n^2}\cos\!\left(2\pi\frac{nN}{a}\right)
\widehat\psi_L(n/a),
\]
the stationary amplitude, including the factor \(a/n^2\), is exactly
\[
\frac1{\sqrt2}N^{3/4}(nk)^{-5/4},
\]
and the stationary-phase shift is \(+\pi/4\) in the cosine. Thus its interior dual term is
\[
\frac1{\sqrt2}N^{3/4}(nk)^{-5/4}
\widehat\psi_L\!\left(\sqrt{nk/N}\right)
\cos\!\left(4\pi\sqrt{Nnk}+\frac\pi4\right).
\tag{3.4}
\]
The original Bernoulli Fourier series (3.2) has the additional global factor \(-1/(4\pi^2)\); it must be carried unchanged in the full Riesz identity.
The upper column restriction \(a_*\leq Y\) is exactly
\[
k\geq \frac{N}{Y^2}n=Qn.
\tag{3.5}
\]
At the saddle,
\[
\widehat\psi_L(n/a_*)
=\widehat\psi_L\!\left(\sqrt{\frac{nk}{N}}\right).
\tag{3.6}
\]
By (2.1), this multiplier is negligible once \(nk\) exceeds a sufficiently large constant multiple of \(N/h^2\). Thus the intended finite interior dual sum is, up to fixed constants, its conjugate term, and the boundary terms,
\[
\boxed{
\mathcal D_{Q,M}(N)
=
N^{3/4}
\sum_{\substack{n,k\geq1\\ k\geq Qn\\ nk\leq M}}
(nk)^{-5/4}\,
W_L(nk)\,
e\!\left(2\sqrt{Nnk}+\gamma\right),
}
\tag{3.7}
\]
where
\[
W_L(m)=
\left(
\frac{\sin(\pi h\sqrt{m/N})}{\pi h\sqrt{m/N}}
\right)^r
\]
and \(\gamma\) is the fixed stationary-phase shift.

The tail \(nk>M\) is absolutely suppressible for this smoothed sum: choose the constant in \(M\asymp N/h^2\) and \(C\) in \(r=C\log N\) so that the power in (2.1) beats any prescribed \(N^{-A}\). The remaining divisor-weighted absolute series has coefficients \(m^{-5/4+o(1)}\), so the dyadic tail is summable after this attenuation.

**Boundary warning.** Equation (3.7) is the interior stationary contribution, not yet a complete transformation theorem. The endpoint \(a=Y\) produces an incomplete stationary/Fresnel transition and must be included with a certified error and cost. The endpoint \(a=1\) is strongly damped by \(\widehat\psi_L(n)\) when \(h\gg1\), but that endpoint estimate also belongs in the final proof. The exact B-process remainder and the uniform tail estimate must be written for the finite interval \(1\leq a\leq Y\), not inferred from the formal saddle alone.

The domain in (3.7) is the restricted factor cone
\[
n\geq1,\qquad k\geq Qn,\qquad nk\leq M.
\tag{3.8}
\]
It is empty for \(nk<Q\). On a dyadic product shell \(X\leq nk<2X\), the cone implies
\[
n\ll\sqrt{X/Q},\qquad k\gg\sqrt{XQ}.
\tag{3.9}
\]
Only shells \(Q\lesssim X\lesssim M\) need be considered.

## 4. Cubic Li-style blocks on the restricted cone

This section is the main finite-cost calculation. It uses Li's actual contiguous blocks with normalized parameter \(t=j/K\in[0,1)\). Under this convention the quartic Taylor term is uniformly \(o(1)\), so a cubic table suffices. The earlier quartic-table variant is a conservative alternative, but it is not needed.

Fix a dyadic shell \(X\leq nk<2X\), and write the factor variables as \(a,b\), with \(ab\asymp X\) and \(b\geq Qa\). Then
\[
a\ll\sqrt{X/Q},\qquad B\gg\sqrt{XQ}
\tag{4.1}
\]
at every block start \(B\).

Use **contiguous** blocks \(b=B+j\), \(0\leq j<K\), and normalized parameter \(t=j/K\). The phase is
\[
\phi(t)=2\sqrt{Na(B+Kt)}
=\alpha_0+\sum_{\nu\geq1}\alpha_\nu t^\nu,
\qquad
\alpha_\nu=
2\sqrt{NaB}\binom{1/2}{\nu}(K/B)^\nu.
\tag{4.2}
\]
This is the normalized-block convention used by the Li moment-table method: at sample \(t=j/K\), adding an integer multiple of \(K^\nu\) to the \(\nu\)-th polynomial coefficient changes the phase by an integer. The first two phase-key coordinates therefore have at most \(K\) and \(K^2\) choices. The argument below budgets the full \(K^3\) possibilities for them; it does not assume any sparsity or sharing among queried \((q_1,q_2)\) keys.

From (4.1) and \(aB\asymp X\),
\[
|\alpha_3|
\ll \frac{\sqrt N\,K^3}{XQ^{3/2}},
\qquad
|\alpha_4|
\ll \frac{\sqrt N\,K^4}{X^{3/2}Q^2}.
\tag{4.3}
\]
Choose
\[
K=\lfloor X^{1/4}\rfloor
\tag{4.4}
\]
(up to harmless constants). Define the ranges
\[
A_3(X)=\frac{\sqrt N}{X^{1/4}Q^{3/2}},
\qquad
A_4(X)=\frac{\sqrt N}{X^{1/2}Q^2}.
\tag{4.5}
\]
The integer part of the cubic coefficient has \(O(1+A_3(X))\) possible values. The first two coefficients contribute at most \(K\cdot K^2=K^3\) keys. Thus the cubic table has size
\[
\widetilde O\!\left(K^3(1+A_3(X))\right).
\tag{4.6}
\]
The omitted quartic coefficient satisfies
\[
|\alpha_4|\ll A_4(X):=\frac{\sqrt N}{X^{1/2}Q^2}
\leq \sqrt N\,Q^{-5/2}=N^{-1/6},
\tag{4.7}
\]
so it belongs to the bounded analytic residual and needs no fourth table coordinate. Since \(K^3\asymp X^{3/4}\), (4.6) becomes
\[
\begin{aligned}
T_{\rm table}(X)
&\ll \widetilde O\!\left(
X^{3/4}
+X^{3/4}A_3(X)
\right)\\
&=\widetilde O\!\left(
X^{3/4}
+\sqrt N\,Q^{-3/2}X^{1/2}
\right).
\end{aligned}
\tag{4.8}
\]
The number of full blocks is
\[
\widetilde O(X/K)=\widetilde O(X^{3/4}),
\tag{4.9}
\]
and the incomplete terminal blocks cost
\[
O\!\left(K\sqrt{X/Q}\right)
=O\!\left(X^{3/4}Q^{-1/2}\right),
\tag{4.10}
\]
which is smaller than the full-block count.

At the top shell \(X=M=N^{2/5+o(1)}\), both terms in (4.8) have exponent \(3/10+o(1)\):
\[
M^{3/4}=N^{3/10+o(1)},
\qquad
\sqrt N\,Q^{-3/2}M^{1/2}
=N^{1/2-2/5+1/5+o(1)}
=N^{3/10+o(1)}.
\tag{4.11}
\]
The same is true of the query count (4.9). Summing over \(O(\log N)\) product shells does not change the exponent.

### 4.1 Validity of the cubic approximation

For a cubic phase table, Li's curvature condition is
\[
NaK^8\ll B^7.
\tag{4.12}
\]
Using \(a\ll\sqrt{X/Q}\), \(B\gg\sqrt{XQ}\), and \(K=X^{1/4}\),
\[
\frac{NaK^8}{B^7}
\ll
\frac{N}{XQ^4}
\leq\frac{N}{Q^5}
=N^{-1/3}.
\tag{4.13}
\]
There is a polynomial margin throughout \(Q\leq X\leq M\).

More directly, the discarded quartic term on a fixed Bernstein ellipse is
\[
|\alpha_4|
\ll\frac{\sqrt N K^4}{X^{3/2}Q^2}
=\frac{\sqrt N}{X^{1/2}Q^2}
\leq N^{-1/6}.
\tag{4.14}
\]
The fifth-and-higher Taylor tail is smaller by an additional factor \(K/B\ll Q^{-3/4}=N^{-1/5}\). Thus the cubic phase plus the analytic amplitude has a bounded Bernstein-ellipse residual, and the standard Chebyshev construction gives degree \(O_A(\log N)\) approximation at accuracy \(N^{-A}\), provided the smoothed amplitude has the required uniform Bernstein-ellipse bound.

This is the correct contiguous-block conclusion: the quartic coefficient is absorbed into the residual; the cubic phase table already suffices.

## 5. The low-side forest budget

The companion note [4-15_spine_length_charge.md](4-15_spine_length_charge.md) proves the following conditional charge. If every retained low-side maximal smaller-product spine reaches a certified fallback, the fallback leaves form a prefix-antichain, and their smaller products satisfy \(m\leq P\), then the combined branch and fallback work is
\[
T_{\rm low}
\ll
\operatorname{polylog}N
\left[
N^{1/6}\sqrt P\,(1+\log(2P))+P
\right].
\tag{5.1}
\]
This includes branch nodes, not just fallback leaves. The note also explains how to run a fixed number of threshold trees independently, so four cumulative thresholds do not change the exponent.

The intended interface here is
\[
P=Q=N^{4/15}.
\tag{5.2}
\]
Then
\[
T_{\rm low}
\ll N^{1/6+2/15+o(1)}
=N^{3/10+o(1)}.
\tag{5.3}
\]

The numerical/head-scale hypotheses in the spine note are compatible with this exponent: \(P=N^{4/15}=o(N^{1/3})\). What is **not** established is the exact transfer from the partial-Riesz decomposition to this pruned Farey forest. In particular, one still needs to prove that every high child cut at \(m>P\) is represented exactly once in (3.7), while every retained low spine inherits the required survival-to-fallback data. Equation (5.3) is a conditional cost for that interface, not evidence that the interface is already formalized.

## 6. The \(3/10\) balance, and why it is a natural stopping point

Write
\[
L=N^\lambda,\qquad Y=N^y,\qquad
Q=N^{1-2y},\qquad M=N^{1-2\lambda+o(1)}.
\]
The four exponent costs in this model are

\[
\begin{array}{c|c}
\text{component}&\text{exponent}\\ \hline
\text{local smoothing correction}&\lambda\\
\text{low-side forest}&\frac23-y\\
\text{base quartic table / block queries}&\frac34(1-2\lambda)\\
\text{restricted cubic-coordinate table term}&3y-\lambda-\frac12.
\end{array}
\tag{6.1}
\]

To make all four at most \(\theta\), the first and third terms imply
\[
\theta\geq\lambda,\qquad
\theta\geq\frac34(1-2\lambda).
\]
Their minimum possible common upper envelope occurs at
\[
\lambda=\theta=\frac3{10}.
\]
The low-side constraint then requires
\[
\frac23-y\leq\frac3{10}
\quad\Longleftrightarrow\quad
y\geq\frac{11}{30}.
\]
The restricted cubic-coordinate term requires
\[
3y-\frac3{10}-\frac12\leq\frac3{10}
\quad\Longleftrightarrow\quad
y\leq\frac{11}{30}.
\]
Thus the two constraints meet at the unique balance
\[
\boxed{\lambda=\frac3{10},\qquad y=\frac{11}{30},
\qquad Q=N^{4/15},\qquad M=N^{2/5+o(1)}.}
\tag{6.2}
\]
The quartic-coordinate term is then already \(O(1)\), by (4.7). This is a clean explanation for the \(3/10\) candidate: the local correction, the base table, the restricted cubic coordinate, and the low-side forest all meet at the same exponent.

This is an architecture-specific balance, not an optimality theorem for the divisor problem.

## 7. Conditional end-to-end statement

Assume all of the following.

1. **Exact decomposition.** There is an exact first-Riesz identity splitting the target into the smoothed partial mean, the local correction (2.2), elementary/overlap terms, and a low Farey forest with cutoff \(P=Q=N/Y^2\). The high residual is exactly the restricted dual region (3.8), with no missing multiplicity or uncharged cut cells.
2. **Finite-interval B-process.** The transformation leading to (3.7) is proved for \(1\leq a\leq Y\), including the \(a=Y\) incomplete saddle, the \(a=1\) endpoint, all nonstationary terms, and an absolute error \(<N^{-A}\) for any fixed \(A\).
3. **Dual tail.** The B-spline multiplier gives the stated finite product cutoff \(M\), with a certified \(N^{-A}\) tail for the full divisor-weighted sum.
4. **Quartic tables.** The restricted-shell table construction is implemented with the coefficient ranges (4.3), curvature bound (4.13), uniform analytic weight bounds, polylogarithmic table/query overhead, and certified fixed precision.
5. **Low forest.** The actual low forest satisfies the spine/fallback hypotheses in (5.1), and the high-cut children are transferred exactly once to the high dual computation.
6. **Correction and rounding.** The factorization correction is evaluated in expected \(L N^{o(1)}\) time, and all quadrature, approximation, endpoint, and arithmetic errors sum to less than \(1/2\), so the integer first-Riesz target can be recovered by rounding.

Then the total expected bit complexity is
\[
\boxed{
T(N)=N^{3/10+o(1)}.
}
\tag{7.1}
\]
The present repository contains pieces of these ingredients, but does not yet establish all six assumptions. In particular, (7.1) must be read as a conditional algorithm theorem.

## 8. What \(4/15\) would require

The \(3/10\) balance identifies the obstruction. In the present table architecture, local smoothing and the base table alone force
\[
\max\left\{L,\ M^{3/4}\right\}
\quad\text{with}\quad M\asymp N/L^2.
\]
Their minimum is \(N^{3/10+o(1)}\). Thus merely tuning \(L\) cannot reach \(4/15\).

At the \(4/15\) target, the corresponding low-side balance would be
\[
Y=N^{2/5},\qquad Q=N^{1/5},\qquad L=N^{4/15},
\qquad M=N^{7/15+o(1)}.
\]
A hypothetical high evaluator of cost \(M^\gamma\) would need at least
\[
\gamma\leq\frac{4/15}{7/15}=\frac47.
\tag{8.1}
\]
Moreover, the present restricted quartic table has the additional \(Q\)-dependent term in (6.1), which at these parameters is too large. So \(4/15\) requires a genuine aggregate/cancellation method for the restricted divisor shell sum, not a cosmetic change of block length or a table lookup optimization.

The existing notes on the non-null cone and the \(q_1,q_2\) table are useful diagnostics, but neither closes that problem. The key-density experiments are not used in the \(3/10\) upper bound: that bound simply budgets the full \(K^3\) first-two-coordinate table. Also, the \(q_1,q_2\) experiment's stride-block notation should be reconciled with the normalized contiguous blocks \(b=B+j,\ t=j/K\) in (4.2) before its finite-grid equivalence or occupancy claims are imported into this Li-table calculation.

## 9. Immediate proof checklist

The shortest route from this candidate to a defensible theorem is:

1. Write the exact identity connecting the full first-Riesz target to the partial-Riesz column sum plus the low forest; prove \(P=Q=N/Y^2\) is the actual common frontier parameter.
2. Prove the finite-interval B-process with the incomplete \(a=Y\) transition retained, and show its total cost is \(N^{3/10+o(1)}\).
3. Prove the analytic Bernstein-ellipse bound for the smoothed product weight and implement the restricted quartic table with certified precision.
4. Join the high dual domain to every high cut cell with exact multiplicity and no omitted boundary region.
5. Complete the low-forest transfer and the global error ledger.

Until these are done, \(3/10\) is the best balanced **candidate** in this architecture—not a proved complexity.