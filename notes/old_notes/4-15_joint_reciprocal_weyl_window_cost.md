# Joint reciprocal-Weyl structure and a finite-cell zero/edge ledger

## Status and scope

This note follows the reduction
\[
-\frac1{2\pi^2}\sum_{a\ge1}\frac{\Re W_a(N;Y)}{a^2},
\qquad
W_a(N;Y)=\sum_{y\le Y}y\,e(aN/y),
\qquad
Y\asymp N^{2/5}(\log N)^{-2}.
\]
It also revisits the exact finite-cell Poisson window from the boundary-spine note.

The main new conclusions are:

1. The original phase \(aN/y\) has no interior stationary point in the continuous \((a,y)\)-plane. Its joint structure appears after Poisson summation in \(y\).
2. On a dyadic \(y\)-block, the B-process produces a square-root phase \(2\sqrt{Nak}\). After the \(a^{-2}\) weight is included, the dual sum groups by \(m=ak\) with a short-interval divisor-count coefficient.
3. A periodic-tail estimate improves the elementary absolute truncation bound for the \(a\)-series from \(Y^2/A\) to \(Y^3/A^2+Y\tau(N)/A\). At constant absolute precision, this allows \(A=Y^{3/2+o(1)}\), but it is still nowhere near the target exponent.
4. The zero spatial-frequency coefficient of a finite Farey cell has an exact one-dimensional coarea formula. Both dual null axes reduce to one-dimensional slices; for the high boundary cone, one is harmonic plus one transition integral, and the opposite is a short lower-edge sum plus a harmonic block and an Euler--Maclaurin-evaluable smooth tail.
5. A mean-matched smooth reference removes the \(\xi=0\) singularity from the residual full-plane Fresnel kernel.
6. A symmetric Gevrey step gives an exact continuous partition of unity across each shared Farey diagonal, including the lattice diagonal with half-weight on each side. This resolves the internal diagonal edge at the abstract cone level; actual node-rectangle compatibility and the outer frontier remain to be certified.

No \(N^{4/15+o(1)}\) evaluator is obtained here.

---

## 1. The original two-variable phase has no critical point

Write
\[
\Phi(a,y)=\frac{aN}{y}.
\]
Then
\[
\partial_a\Phi=\frac Ny>0,\qquad
\partial_y\Phi=-\frac{aN}{y^2}<0.
\]
So there is no interior stationary point in the original continuous variables. In particular, it is misleading to search for a simultaneous stationary point of \(aN/y\) before applying a summation transform. The useful coupling is a *dual* stationary relation.

The \(a\)-series is absolutely convergent, and the exact identity
\[
\sum_{a\ge1}\frac{\cos(2\pi aN/y)}{a^2}
=\pi^2 B_2(\{N/y\})
\]
is simply the Fourier expansion of \(B_2\). Summing over \(y\) therefore recovers the truncated Bernoulli sum; it does not itself produce cancellation across \(y\).

## 2. Dyadic B-process and the joint divisor coefficient

Let \(\omega\in C_c^\infty((1,2))\), and isolate
\[
W_{a,X}
=\sum_{y\ge1} y\,\omega(y/X)e(aN/y),
\qquad X\le Y.
\]
The phase for the Poisson integral with dual index \(-k\), \(k>0\), is
\[
\phi_{a,k}(y)=\frac{aN}{y}+ky.
\]
Its unique stationary point is
\[
y_{a,k}=\sqrt{\frac{aN}{k}},
\qquad
\phi_{a,k}(y_{a,k})=2\sqrt{aNk},
\qquad
\phi_{a,k}''(y_{a,k})=\frac{2aN}{y_{a,k}^3}>0.
\]
The weighted stationary-phase amplitude is therefore
\[
\frac{y_{a,k}}{\sqrt{\phi_{a,k}''(y_{a,k})}}
=\frac{(aN)^{3/4}}{\sqrt2\,k^{5/4}}.
\]
The B-process principal term is
\[
W_{a,X}\ \leadsto\
\frac{(aN)^{3/4}}{\sqrt2}
\sum_{k\ge1} k^{-5/4}
\omega\!\left(\frac{\sqrt{aN/k}}X\right)
e\!\left(2\sqrt{aNk}+\frac18\right),
\tag{2.1}
\]
with the usual B-process remainder. The support of the cutoff forces
\[
\frac{aN}{4X^2}\ \lesssim k\lesssim\frac{aN}{X^2}.
\]
The standard B-process is applicable on this block when the curvature scale
\[
\lambda_{a,X}\asymp\frac{aN}{X^3}
\]
is bounded by a sufficiently small absolute constant; the higher derivatives satisfy the corresponding \(X^{-1}\) and \(X^{-2}\) derivative-ratio conditions. A rigorous algorithm still has to sum the B-process remainders over \(a\) and over the dyadic \(X\)-blocks.

Now include the original \(a^{-2}\) coefficient. The amplitude simplifies:
\[
a^{-2}(aN)^{3/4}k^{-5/4}
=N^{3/4}(ak)^{-5/4}.
\]
Put \(m=ak\). The principal dual expression becomes
\[
\frac{N^{3/4}}{\sqrt2}
\sum_{m\ge1}m^{-5/4}
e\!\left(2\sqrt{Nm}+\frac18\right)D_{X,A}(m),
\tag{2.2}
\]
where, after truncating \(a\le A\),
\[
D_{X,A}(m)
=\sum_{\substack{a\mid m\\a\le A}}
\omega\!\left(\frac{a}{X}\sqrt{\frac Nm}\right).
\tag{2.3}
\]
Thus \(D_{X,A}(m)\) counts divisors in a *multiplicative interval*:
\[
X\sqrt{\frac mN}\lesssim a\lesssim2X\sqrt{\frac mN}.
\tag{2.4}
\]
Equivalently, the stationary dual pairs satisfy
\[
\frac{a^2N}{4X^2}\lesssim m=ak\lesssim\frac{a^2N}{X^2}.
\]

This is the cleanest joint structure found so far. It is not the unweighted divisor function: the divisor interval moves with \(m\), and its endpoint is tied to the original \(y\)-block. Summing over dyadic \(X\) gives a controlled family of such short-interval divisor coefficients.

### 2.1 Why one B-process does not yet save the exponent

The low-curvature range is
\[
a\lesssim A_0:=\frac{X^3}{N}.
\]
With \(A=A_0\), the largest \(m\) in (2.2) is
\[
m_{\max}\asymp \frac{A_0^2N}{X^2}
=\frac{X^4}{N}.
\]
At the relevant scale \(X\asymp Y\asymp N^{2/5}(\log N)^{-2}\),
\[
A_0\asymp N^{1/5}(\log N)^{-6},
\qquad
m_{\max}\asymp N^{3/5}(\log N)^{-8}.
\]
The number of possible \(m\)-values is therefore \(N^{3/5+o(1)}\), not \(N^{4/15+o(1)}\). Reindexing \((a,k)\) by \(m=ak\) is structurally useful, but the raw support length is essentially the same as the number of pairs in the original low-curvature block:
\[
A_0X\asymp X^4/N.
\]
The remaining gain would have to come from cancellation in the \(m\)-sum with coefficient \(D_{X,A}(m)\), or from a second transform that exploits this short-interval divisor structure. A second B-process without controlling the divisor coefficient merely risks cycling back to another reciprocal sum.

### 2.2 The B-process range and the certified tail range do not meet

There is an additional obstruction in combining this transform with the tail estimate of §3. The low-curvature B-process range is
\[
A_0\asymp X^3/N,
\]
whereas discarding the remaining \(a\)-tail at fixed absolute precision by (3.3) requires
\[
A_{\rm tail}\asymp Y^{3/2+o(1)}.
\]
At \(X\asymp Y\asymp N^{2/5}(\log N)^{-2}\),
\[
A_0\asymp N^{1/5}(\log N)^{-6},\qquad
A_{\rm tail}\asymp N^{3/5+o(1)}.
\]
So the range \(A_0<a\le A_{\rm tail}\) is not covered by either the small-curvature B-process or the absolute periodic-tail discard. Its treatment needs a separate large-curvature/short-sum argument. In particular, it would be incorrect to describe (2.2) plus (3.3) as a complete truncation of the original reciprocal-Weyl sum: the B-process formula has only been justified through \(A_0\), while the tail estimate only permits discarding frequencies past the much larger \(A_{\rm tail}\).


## 3. How much of the \(a^{-2}\) tail can be discarded?

For
\[
T_A(N;Y)
=\sum_{y\le Y}y\sum_{a>A}\frac{e(aN/y)}{a^2},
\]
the trivial absolute estimate is
\[
|T_A(N;Y)|
\le\sum_{y\le Y}y\sum_{a>A}a^{-2}
\ll\frac{Y^2}{A}.
\tag{3.1}
\]

There is a sharper estimate using the rational period in \(a\). Write
\[
d_y=(N,y),\qquad q_y=\frac{y}{d_y},
\qquad \frac Ny=\frac{r_y}{q_y},\quad (r_y,q_y)=1.
\]
If \(q_y\ge2\), the geometric progression has uniformly bounded partial sums
\[
\sup_{L_1\le L_2}
\left|\sum_{L_1\le a\le L_2}e(ar_y/q_y)\right|
\ll q_y.
\]
Partial summation against \(a^{-2}\) gives
\[
\left|\sum_{a>A}\frac{e(aN/y)}{a^2}\right|
\ll\frac{q_y}{A^2}
\qquad(q_y\ge2).
\tag{3.2}
\]
If \(q_y=1\), then \(y\mid N\), there is no cancellation in \(a\), and the correct bound is \(O(A^{-1})\). Consequently
\[
\begin{aligned}
|T_A(N;Y)|
&\ll \frac1{A^2}\sum_{\substack{y\le Y\\y\nmid N}}yq_y
  +\frac1A\sum_{\substack{y\le Y\\y\mid N}}y\\
&\ll \frac{Y^3}{A^2}+\frac{Y\tau(N)}A.
\end{aligned}
\tag{3.3}
\]
Here \(yq_y=y^2/(N,y)\le y^2\), and the divisor contribution is at most \(Y\tau(N)\).

For an absolute tail budget \(\varepsilon\), it is sufficient to take
\[
A\gg
\max\!\left(
Y^{3/2}\varepsilon^{-1/2},
Y\tau(N)\varepsilon^{-1}
\right).
\tag{3.4}
\]
At fixed precision, using \(\tau(N)=N^{o(1)}\), this is
\[
A=Y^{3/2+o(1)}=N^{3/5+o(1)}
\]
rather than the \(Y^2=N^{4/5}\) cutoff from (3.1).

This is a real improvement in the tail certificate, but it is not yet an algorithmic speedup: evaluating all \(a\le A\) and \(y\le Y\) directly would be much more expensive than the original \(O(Y)\) Bernoulli evaluation. The bound is useful only when paired with a fast evaluator for the low-\(a\) block and a separate treatment of the periodic tail. For an exact-integer output assembled by rounding, one may set the final total absolute error below \(1/2\), but that rounding step has to be justified in the complete algorithm; otherwise \(\varepsilon\) should remain an explicit error-budget parameter in (3.4).

---

## 4. Exact zero-frequency formula for a finite Farey cell

Let
\[
Q_F^+(m,n)=pm^2+Kmn+qn^2,
\]
where
\[
p=a_1b_1,\quad K=a_1b_2+a_2b_1,\quad q=a_2b_2,
\]
so that
\[
Q_F^+(m,n)=(a_1m+a_2n)(b_1m+b_2n).
\]
Let \(W_F\in C_c^\infty(\mathbb R^2)\) be the exact smooth node window, optionally including the product-band factor, and let \(P\) be the polynomial weight. The zero spatial-frequency coefficient in Poisson summation is
\[
I_{F,0}
=\int_{\mathbb R^2}W_F(m,n)P(Q_F^+(m,n))\,dm\,dn.
\tag{4.1}
\]

Set
\[
t=\frac mn,\qquad
q_F(t)=pt^2+Kt+q=(a_1t+a_2)(b_1t+b_2),
\qquad u=Q_F^+(m,n)=n^2q_F(t).
\]
The Jacobian is exact:
\[
dm\,dn=\frac{du\,dt}{2q_F(t)}.
\tag{4.2}
\]
Thus
\[
\boxed{\displaystyle
I_{F,0}
=\frac12\int_0^\infty P(u)
\int_0^\infty
\frac{
W_F\!\left(
t\sqrt{u/q_F(t)},\sqrt{u/q_F(t)}
\right)}
{q_F(t)}\,dt\,du.
}
\tag{4.3}
\]
If the window contains \(\rho_{A,B}(Q_F^+)\), it simply inserts \(\rho_{A,B}(u)\) in the outer integral. The zero mode is therefore a one-dimensional coarea integral in \(t\), followed by a one-dimensional \(u\)-integral. There is no need to obtain it as a limit of the singular \(1/|\xi|\) Fresnel kernel.

For the boundary cone \(B_s\),
\[
p=0,\quad K=1,\quad q=s-1,\quad q_{B_s}(t)=t+s-1.
\]
With the positive-coordinate cutoff \(m,n\ge\delta\), the condition \(u=n^2(t+s-1)\) gives
\[
t_-(u)\le t\le t_+(u),
\]
where
\[
t_-(u)
=\frac{\delta^2+\sqrt{\delta^4+4u\delta^2(s-1)}}{2u},
\qquad
t_+(u)=\frac{u}{\delta^2}-(s-1).
\]
Hence its angular/coarea factor is explicitly
\[
\boxed{\displaystyle
L_{B_s}(u)
=\frac12\log
\frac{t_+(u)+s-1}{t_-(u)+s-1}.
}
\tag{4.4}
\]
For \(\delta=1/4\) and \(u\asymp N\), this is
\[
L_{B_s}(u)=\frac12\log\!\left(\frac{16u}{s-1}\right)
+O\!\left(\frac{1}{\sqrt{u(s-1)}}\right)
\]
when \(2\le s\ll u\). Thus the tail-cone zero mode has an explicit logarithmic angular measure; it is not an uncontrolled two-dimensional bulk term.

For a finite node rectangle, the four affine inequalities in the Gram chart restrict \(t\) through expressions of the form
\[
\sqrt{\frac{u}{q_F(t)}}(\alpha t+\beta).
\]
A transition point at value \(c\) solves
\[
u(\alpha t+\beta)^2=c^2q_F(t),
\]
a quadratic equation in \(t\). There are only finitely many such breakpoints (at most two per affine edge unless the equation degenerates). Between them, the inner integrand in (4.3) is a fixed smooth expression. This gives an explicit one-dimensional decomposition for the zero mode of each clipped finite cell.

What is still absent is a uniform condition-number/quadrature bound for those intervals, summed over the actual high frontier.

---

## 5. The two dual null axes are one-dimensional edge transforms

In canonical cone coordinates
\[
(x,y)^T=U_F(m,n)^T,\qquad
U_F=\begin{pmatrix}a_1&a_2\\b_1&b_2\end{pmatrix}\in SL_2(\mathbb Z),
\]
a dual lattice frequency \(\nu=(\alpha,\beta)\) becomes
\[
(\gamma,\delta)^T=U_F^{-T}\nu.
\]
The dual quadratic form factors as
\[
(Q_F^+)^*(\nu)=\gamma\delta.
\tag{5.1}
\]
The exceptional set for the full-plane Fresnel formula is therefore exactly the union of the two primitive dual lattice axes
\[
\gamma=0\quad\text{or}\quad\delta=0.
\]
These are not a two-dimensional family: up to height \(R\), they contain only \(O(R)\) lattice frequencies.

Write
\[
\widetilde W_F(x,y)=W_F(U_F^{-1}(x,y)).
\]
For a null-axis frequency \((\gamma,\delta)=(0,\ell)\), the finite-cell Fourier coefficient is
\[
\begin{aligned}
\widehat{W_FP(Q_F^+)}(0,\ell)
&=\int_0^\infty e(-\ell y)
  \int_0^\infty \widetilde W_F(x,y)P(xy)\,dx\,dy\\
&=\boxed{\displaystyle
\int_0^\infty e(-\ell y)\,A_F(y)\,dy,}\\
A_F(y)&=\frac1y\int_0^\infty
\widetilde W_F(u/y,y)P(u)\,du.
\end{aligned}
\tag{5.2}
\]
The other axis is symmetric. The inner integral is over the product coordinate \(u=xy\); for a polygonal node window, the horizontal cross-section is an interval, and its endpoints are obtained from the affine edge equations. Thus every null-axis coefficient is an explicit one-dimensional Fourier integral. The zero vector \(\ell=0\) is the zero mode in (4.1).

This provides the correct finite-window interpretation of the \(\xi=0\) obstruction: the two full-plane null lines are replaced by one-dimensional transforms of the actual clipped edges. Their cost can be certified using one-dimensional derivative bounds for \(A_F\), rather than by pretending the full-plane \(1/|\xi|\) kernel is integrable on those lines.

### 5.1 The high boundary-cone null axis is exactly harmonic

For the tail cone \(B_{Q+2}\), put \(q_0=Q+1\). In the product coordinates associated with this cone,
\[
x=m+q_0n,\qquad y=n,
\]
the cone window contains the positive-coordinate factors
\(\rho_+(m)\rho_+(n)\), with \(\rho_+(t)=0\) for \(t\le1/4\) and
\(\rho_+(t)=1\) for \(t\ge3/4\). The \(x\)-zero-frequency slice is therefore
\[
\mathscr A(y)
=\rho_+(y)\int_{\mathbb R}\rho_+(x-q_0y)c(xy)\,dx
=\frac{\rho_+(y)}y
 \int_0^\infty
 \rho_+\!\left(\frac uy-q_0y\right)c(u)\,du
\tag{5.3}
\]
for \(y>0\), and is zero for \(y\le0\). Unlike the uncut expression \(y^{-1}\int_{u>q_0y^2}c(u)\,du\), this is smooth and compactly supported in \(y\): the factor \(\rho_+(y)\) removes the apparent singularity at \(y=0\), while compact product support bounds \(y\) above.

Assume \(\operatorname{supp}c\subset(A,B)\). Define
\[
r_\alpha(C)=\frac{\sqrt{\alpha^2+4q_0C}-\alpha}{2q_0},
\qquad
Y_-=\left\lfloor r_{3/4}(A)\right\rfloor.
\tag{5.4}
\]
For every integer \(1\le y\le Y_-\),
\[
q_0y^2+\frac34y\le A,
\]
so \(u/y-q_0y\ge3/4\) throughout the support of \(c\). Hence
\[
\mathscr A(y)=\frac My,\qquad M=\int c(u)\,du.
\tag{5.5}
\]
If
\[
r_{1/4}(B)-r_{3/4}(A)<1,
\tag{5.6}
\]
then for every integer \(y\ge Y_-+2\) one has
\(q_0y^2+\frac14y>B\), so the \(\rho_+\)-factor in (5.3) vanishes on the support of \(c\). At the scales here,
\[
r_{1/4}(B)-r_{3/4}(A)
\ll \frac{B-A}{\sqrt{q_0A}}+\frac1{q_0}
\ll \frac{H}{\sqrt{Nq_0}}+\frac1{q_0}<1,
\]
because \(B-A=O(H)\), \(A\asymp N\), and
\(q_0\asymp (N/H^2)(\log N)^4\). Thus only \(y=Y_-+1\) can be a transition sample. Its slice is the explicit one-dimensional integral
\[
\mathscr A(Y_-+1)
=\frac1{Y_-+1}\int_A^B
\rho_+\!\left(\frac{u}{Y_-+1}-q_0(Y_-+1)\right)c(u)\,du.
\tag{5.7}
\]
The symmetric smooth step makes \(\mathscr A\in C_c^\infty(\mathbb R)\), so one-dimensional Poisson summation is legitimate:
\[
\boxed{\displaystyle
\sum_{\ell\in\mathbb Z}\widehat{\mathscr A}(\ell)
=\sum_{y\in\mathbb Z}\mathscr A(y)
=M\mathcal H_{Y_-}+\mathscr A(Y_-+1).
}
\tag{5.8}
\]
Here \(M=-\operatorname{Var}(X)/2\). The continuous transition slice (5.7) is distinct from the discrete transition row \(T_{\rm tr}\) in the primal cone identity. The remaining non-null modes supply the difference between these continuous slices and the original discrete \(x\)-sum, including the Bernoulli kink.

Thus, for the high boundary cone with its *actual smooth positive-coordinate window*, the \((\gamma=0)\) null-axis subfamily reduces to a harmonic number and one explicit integral. The opposite axis \((\gamma,\delta)=(\ell,0)\) is another one-dimensional slice, obtained by fixing \(x\) and integrating in \(y\); formula (5.2) applies, but its smooth \(\rho_+(y)\) transition spans a macroscopic range of the fixed coordinate. It is not evaluated by this harmonic argument and remains a separate cost item. The non-null reciprocal-Weyl modes remain the other hard part.



### 5.2 The opposite high-boundary null axis: short edge, harmonic block, smooth tail

Now take the other null axis, with frequency \((\gamma,\delta)=(\ell,0)\). Integrating in \(y\) at fixed \(x\) gives the slice
\[
\mathscr B(x)
=\int_{\mathbb R}\rho_+(x-q_0y)\rho_+(y)c(xy)\,dy.
\tag{5.9}
\]
For \(x>0\), substitute \(u=xy\):
\[
\boxed{\displaystyle
\mathscr B(x)=\frac1x\int_A^B
c(u)\rho_+\!\left(x-\frac{q_0u}{x}\right)
\rho_+\!\left(\frac ux\right)\,du.
}
\tag{5.10}
\]
It is zero for \(x\le0\). The smooth cutoffs and compact \(u\)-support make \(\mathscr B\in C_c^\infty(\mathbb R)\), so
\[
\sum_{\ell\in\mathbb Z}\widehat{\mathscr B}(\ell)
=\sum_{x\in\mathbb Z}\mathscr B(x)
\tag{5.11}
\]
is an exact one-dimensional Poisson identity.

Define the threshold function
\[
\lambda_\eta(C)=\frac{\eta+\sqrt{\eta^2+4q_0C}}2,
\qquad
\lambda_\eta(C)-\frac{q_0C}{\lambda_\eta(C)}=\eta.
\tag{5.12}
\]
It satisfies
\[
\lambda_{3/4}(B)-\lambda_{1/4}(A)
\ll 1+\sqrt{q_0}(\sqrt B-\sqrt A)
\ll 1+H\sqrt{\frac{q_0}{N}}
\asymp 1+\sqrt C\,(\log N)^2.
\tag{5.13}
\]
Set
\[
L=\left\lceil\lambda_{3/4}(B)\right\rceil,
\qquad
K=\left\lfloor\frac{4A}{3}\right\rfloor,
\qquad
E=\left\{x\in\mathbb Z:
\left\lfloor\lambda_{1/4}(A)\right\rfloor\le x<L
\right\}.
\tag{5.14}
\]
At the chosen scales \(q_0=o(N)\), so \(L<K\) for sufficiently large \(N\). Moreover \(|E|=O(1+\sqrt C\log^2N)\).

The three ranges are now exact.

- If \(x\in E\), then \(x\le L\ll N\), so \(u/x\ge3/4\) throughout \(u\in[A,B]\). The second cutoff in (5.10) is identically one, and
  \[
  \mathscr B(x)=\frac1x\int_A^B
  c(u)\rho_+\!\left(x-\frac{q_0u}{x}\right)\,du.
  \tag{5.15}
  \]
  If \(x<\lambda_{1/4}(A)\), the first cutoff is zero for every \(u\in[A,B]\). Thus all nonzero lower-edge samples are contained in \(E\), a set of \(O(\log^2N)\) integers.

- If \(L\le x\le K\), both cutoffs in (5.10) are identically one, and
  \[
  \mathscr B(x)=\frac Mx,\qquad M=\int_A^B c(u)\,du.
  \tag{5.16}
  \]

- If \(x\ge K+1\), the first cutoff is identically one, and
  \[
  \mathscr B(x)=F_K(x):=\frac1x\int_A^B c(u)\rho_+(u/x)\,du.
  \tag{5.17}
  \]
  This is the long upper transition, but it varies on the scale \(N\), not on the lattice scale.

The integer sum is therefore exactly
\[
\boxed{\displaystyle
\sum_{x\in\mathbb Z}\mathscr B(x)
=
\sum_{x\in E}\mathscr B(x)
+M(\mathcal H_K-\mathcal H_{L-1})
+\sum_{x=K+1}^\infty F_K(x).
}
\tag{5.18}
\]
The first term has only \(O(\log^2N)\) one-dimensional integrals; the second is a harmonic-number difference.

For the final sum, apply Euler--Maclaurin on \([K,\infty)\). Since \(K\asymp N\), \(u\asymp N\), and \(\rho_+\) is Gevrey-two, differentiation under the \(u\)-integral gives, for \(r\ge1\),
\[
\|F_K^{(r)}\|_{L^1([K,\infty))}
\ll
\|c\|_{L^1}\frac{C_1^r(r!)^2}{N^r}.
\tag{5.19}
\]
At the lower endpoint, \(u/K\ge A/K\ge3/4\), so the step is on its constant plateau to infinite order. Thus
\[
F_K^{(r)}(K)=(-1)^r r!\frac{M}{K^{r+1}}.
\tag{5.20}
\]
With \(p\ge1\) Euler--Maclaurin terms,
\[
\begin{aligned}
\sum_{x=K+1}^\infty F_K(x)
={}&I_K-\frac{M}{2K}
+\sum_{r=1}^p\frac{B_{2r}M}{2rK^{2r}}
+\mathcal E_p,\\
|\mathcal E_p|
\ll{}&\|c\|_{L^1}
\left(\frac{C_2p^2}{N}\right)^{2p},
\end{aligned}
\tag{5.21}
\]
where \(B_{2r}\) are Bernoulli numbers and
\[
I_K=\int_K^\infty F_K(x)\,dx.
\]
Taking \(p=\lceil c_0\log N\rceil\) makes \(\mathcal E_p=O(N^{-B_0})\) for any fixed \(B_0>0\), after fixing \(c_0>0\) and taking \(N\) sufficiently large. The error is in fact stretched-exponentially small in \(\log N\).

The integral \(I_K\) is explicit. Fubini and \(z=u/x\) give
\[
I_K
=\int_A^B c(u)\Psi(u/K)\,du,
\qquad
\Psi(v)=\int_0^v\frac{\rho_+(z)}z\,dz.
\]
Since \(u/K\ge3/4\),
\[
\Psi(u/K)=C_\rho+\log\frac{4u}{3K},
\qquad
C_\rho=\int_{1/4}^{3/4}\frac{\rho_+(z)}z\,dz.
\]
Consequently
\[
\boxed{\displaystyle
I_K
=M\left(C_\rho+\log\frac4{3K}\right)
+\int_A^B c(u)\log u\,du.
}
\tag{5.22}
\]
For the correction \(c(u)=(N-u)_+-\mathbb E[(X-u)_+]\), the remaining log moment is itself an elementary expectation:
\[
\int_A^B c(u)\log u\,du
=L(N)-\mathbb E L(X),
\qquad
L(t)=\frac{t^2}{2}\log t-\frac{3t^2}{4}.
\tag{5.23}
\]
Indeed \(L(t)=\int_0^t(t-u)\log u\,du\).

Combining (5.18)--(5.23) gives a complete costed representation of the opposite null-axis sum:
\[
\boxed{\begin{aligned}
\sum_{\ell\in\mathbb Z}\widehat{\mathscr B}(\ell)
={}&\sum_{x\in E}\frac1x\int_A^B
c(u)\rho_+\!\left(x-\frac{q_0u}{x}\right)\,du
+M(\mathcal H_K-\mathcal H_{L-1})\\
&+M\left(C_\rho+\log\frac4{3K}\right)
+L(N)-\mathbb E L(X)
-\frac{M}{2K}
+\sum_{r=1}^p\frac{B_{2r}M}{2rK^{2r}}
+O(N^{-B_0}).
\end{aligned}}
\tag{5.24}
\]
Thus this second null axis is also reduced to \(O(\log^2N)\) lower-edge slices, harmonic numbers, \(O(\log N)\) Bernoulli corrections, and one smooth one-dimensional expectation. The macroscopic transition is not summed pointwise; Euler--Maclaurin collapses it to its integral and explicit endpoint data.

The remaining qualifications are computational rather than structural: the \(O(\log^2N)\) edge integrals and \(\mathbb E L(X)\) must be evaluated with the already-used Gevrey quadrature at the required bit precision, and the full finite-cell frontier must still sum these costs within the target budget. This closes the *formula* for the opposite null axis of the high boundary cone, not the non-null reciprocal-Weyl modes or the global \(4/15\) theorem.


### 5.3 The log moment reduces to the first few moments of the bump

Write \(X=N+HZ\), with \(|Z|\le1\) and \(\mathbb EZ=0\). Since
\[
L'(t)=t(\log t-1),\quad L''(t)=\log t,\quad
L'''(t)=1/t,\quad L^{(4)}(t)=-1/t^2,
\]
Taylor's theorem on \([N-H,N+H]\), for \(H\le N/2\), gives
\[
\boxed{\displaystyle
L(N)-\mathbb E L(X)
=M\log N-\frac{H^3}{6N}\mathbb E Z^3
+O\!\left(\frac{H^4}{N^2}\right),
}
\tag{5.25}
\]
where \(M=-H^2\mathbb EZ^2/2\). The remainder can be bounded explicitly by
\[
\frac{H^4}{24(N-H)^2}.
\]
At \(H\asymp N^{2/5}\), this is \(O(N^{-2/5})\), already below unit absolute precision. If the bump law is symmetric, \(\mathbb EZ^3=0\), and the log moment is \(M\log N+O(N^{-2/5})\). Thus (5.24) needs only the second and third centered moments, not a separate numerical evaluation of a logarithmic expectation, at the precision relevant to integer rounding.

### 5.4 The lower-edge slices have a polylogarithmic integration scale

For \(x\in E\), the factor \(\rho_+(u/x)\) is one. In (5.15), make the affine substitution
\[
v=x-\frac{q_0u}{x},\qquad
u=\frac{x(x-v)}{q_0},\qquad
du=-\frac{x}{q_0}\,dv.
\]
This gives
\[
\boxed{\displaystyle
\mathscr B(x)=\frac1{q_0}
\int_{x-q_0B/x}^{x-q_0A/x}
c\!\left(\frac{x(x-v)}{q_0}\right)\rho_+(v)\,dv.
}
\tag{5.26}
\]
The integration interval has length
\[
\frac{q_0(B-A)}x
\ll \frac{q_0H}{\sqrt{q_0N}}
=H\sqrt{\frac{q_0}{N}}
\asymp \sqrt C\,(\log N)^2.
\tag{5.27}
\]
The only nonsmooth point of \(c\) is its hinge at \(u=N\), corresponding to
\[
v_N(x)=x-\frac{q_0N}{x}.
\]
Split the integral at \(v_N(x)\) whenever that point lies in the interval. On each side, the hinge is affine and the expectation term has the Gevrey-two regularity inherited from \(f_X\). Since \(du/dv=x/q_0\asymp H/(\sqrt C\log^2N)\), the Gevrey scale in \(v\) is polylogarithmic. Hence each of the \(O(\log^2N)\) edge slices is a one-dimensional Gevrey quadrature problem on a polylogarithmic interval, rather than a length-\(H\) or length-\(N\) sum.

Split additionally at \(v=1/4\), \(v=3/4\), and \(v_N(x)\). There are at most four nontrivial pieces. On the plateau pieces, rescale the whole interval to \([0,1]\); the \(u\)-range is \(O(H)\), so the composed expectation term has uniform Gevrey-two constants. On the cutoff-transition piece, the \(v\)-interval has fixed length \(1/2\), while the \(u\)-variation is only \(O(H/\log^2N)\), again giving uniform Gevrey-two constants. A standard Gevrey-two trapezoidal/Clenshaw--Curtis rule therefore needs \(O((\log N)^2)\) nodes per slice for error \(N^{-B_0}/|E|\), with constants depending on the fixed bump and \(B_0\). Since \(|E|=O(\log^2N)\), the total quadrature-node count is \(O(\log^4N)\) for this opposite-axis family.

This is a structural quadrature reduction. To turn the node count into a bit-complexity theorem, one still needs explicit derivative constants for the chosen bump and a precision allocation across all edge slices.


The preceding rescaling shows that this is polylogarithmic in a more concrete sense: split at the two fixed step endpoints and the transported hinge, then use \(O(\log^2N)\) Gevrey-two quadrature nodes on each of the at most four normalized pieces per \(x\). With \(O(\log^2N)\) values of \(x\), this gives \(O(\log^4N)\) quadrature nodes for the opposite-axis family, conditional only on the uniform derivative constants of the fixed bump.

---

## 6. Removing the Fresnel singularity by matching the mean

For the correction
\[
c(u)=(N-u)_+-\mathbb E[(X-u)_+],
\qquad \mathbb E X=N,
\]
the mean is
\[
M:=\int_{\mathbb R}c(u)\,du
=-\frac{\operatorname{Var}(X)}2.
\tag{6.1}
\]
Choose a fixed Gevrey-two function \(\phi\in C_c^\infty((-1,1))\) with \(\int\phi=1\), and define
\[
c_{\rm ref}(u)=\frac{M}{H}\phi\!\left(\frac{u-N}{H}\right),
\qquad h(u)=c(u)-c_{\rm ref}(u).
\tag{6.2}
\]
Then
\[
\int h(u)\,du=0,\qquad
\widehat h(\xi)=O(|\xi|)\quad(\xi\to0).
\]
At infinity, \(c''=\delta_N-f_X\) is a finite measure, so \(\widehat c(\xi)=O(|\xi|^{-2})\), while \(\widehat{c_{\rm ref}}\) has Gevrey-two decay. Hence
\[
\frac{\widehat h(\xi)}{|\xi|}\in L^1(\mathbb R).
\tag{6.3}
\]
The full-plane Fresnel representation for \(h(Q_F^+)\) now has an absolutely integrable \(\xi\)-amplitude even at \(\xi=0\):
\[
\mathcal K_h(\nu)
=\int_{\mathbb R}
\frac{\widehat h(\xi)}{|\xi|}
e\!\left(-\frac{(Q_F^+)^*(\nu)}{\xi}\right)\,d\xi.
\tag{6.4}
\]
This removes the formal low-\(\xi\) divergence for the mean-zero residual. The reference \(c_{\rm ref}\) is smooth and Gevrey; its positive-product modes are subject to the already established Gevrey suppression once \(j\ell/P\gg(\log N)^4\). Its zero and null-axis terms are instead assigned to the explicit finite-window coarea/slice formulas (4.3) and (5.2).

This mean-matching does not make the whole finite-window transform free: the residual still has its finite spatial-window convolution, and the smooth reference still has zero/edge modes. It does, however, isolate the only part that genuinely requires a singular Fresnel limiting argument.

---

## 7. An exact smooth partition across the shared Farey diagonal

The child-cone split can be made exact at the level of *continuous windows*, not merely by taking half of a stationary-phase contribution.

Choose the Gevrey-two step \(\sigma\) so that
\[
\sigma(t)=0\ (t\le-1/4),\qquad
\sigma(t)=1\ (t\ge1/4),\qquad
\sigma(t)+\sigma(-t)=1.
\tag{7.1}
\]
Such a step is obtained by integrating an even compactly supported Gevrey-two probability density. In particular,
\[
\sigma(k)=
\begin{cases}
1,&k\ge1,\\[1mm]
1/2,&k=0,\\[1mm]
0,&k\le-1,
\end{cases}
\qquad k\in\mathbb Z.
\]
For a parent Farey cone with canonical coordinates \(m,n>0\), set
\[
\chi_L(m,n)=\sigma(m-n),\qquad
\chi_R(m,n)=\sigma(n-m).
\]
Then
\[
\boxed{\chi_L+\chi_R=1}
\tag{7.2}
\]
for every real \((m,n)\), not just for lattice points. On the lattice, the left child receives all points \(m>n\), the right child receives all points \(n>m\), and the common diagonal \(m=n\) is split half-and-half. Thus both the lattice sum and the continuous Poisson integral satisfy the exact identity
\[
\sum_{(m,n)\in\mathbb Z^2}F(m,n)
=
\sum_{(m,n)\in\mathbb Z^2}\chi_L(m,n)F(m,n)
+
\sum_{(m,n)\in\mathbb Z^2}\chi_R(m,n)F(m,n),
\tag{7.3}
\]
and the corresponding integral identity holds with the same two windows.

Under the child shears
\[
(m_L,n_L)=(m-n,n),\qquad
(m_R,n_R)=(m,n-m),
\]
these are precisely the two child cones with complementary smooth boundary weights. The parent mediant ray is not an extra leftover term: it is the sum of two half-weights. This gives an exact analytic realization of the diagonal half-saddle matching from the earlier note.

The same construction applies to any primitive rational boundary: use the primitive integral linear form vanishing on that ray as the argument of \(\sigma\). A symmetric step can also make adjacent integer coordinate intervals form a smooth partition of unity across their shared half-integer boundary.

**Important limitation.** Equation (7.3) resolves the internal cone diagonal only when the remaining spatial windows on the two children are the matching pullbacks of the parent window. The actual Lean node children have additional offset and dimension truncations. Their rectangle windows still have to be shown to obey the same complementary identity, or their discrepancy must be charged to the four outer parallelogram edges. The \(m=P_*\) frontier and the root edges also remain.

---

## 8. A quantitative window-tail certificate

Let
\[
F_F(m,n)=W_F(m,n)P(Q_F^+(m,n))
\]
be one compact finite-cell summand. A sufficient Gevrey certificate is the existence of \(C_F,L_F\ge1\) such that for every multi-index \(\alpha\),
\[
\|D^\alpha F_F\|_{L^1(\mathbb R^2)}
\le C_F L_F^{|\alpha|}(|\alpha|!)^2.
\tag{8.1}
\]
Repeated integration by parts and optimization in the derivative order give
\[
|\widehat F_F(\nu)|
\ll C_F\exp\!\left(-c\sqrt{\frac{\|\nu\|}{L_F}}\right).
\tag{8.2}
\]
Consequently, for \(R\ge L_F\),
\[
\sum_{\|\nu\|_\infty>R}|\widehat F_F(\nu)|
\ll C_F L_F^2
\left(1+\sqrt{R/L_F}\right)^3
\exp\!\left(-c\sqrt{R/L_F}\right).
\tag{8.3}
\]
It suffices to take
\[
R_F\asymp L_F
\left(1+\log\frac{C_FL_F^2}{\varepsilon_F}\right)^2
\tag{8.4}
\]
to make the omitted two-dimensional Fourier tail at most \(\varepsilon_F\). This costs \(O(R_F^2)\) bulk modes. The null axes contain only \(O(R_F)\) modes and are instead handled by (5.2), with the corresponding one-dimensional Gevrey tail.

This turns the vague phrase “bound the finite-window tails” into a concrete quantity: compute \(C_F,L_F\) from the four affine rectangle cutoffs, the product-band cutoff (if retained), and the polynomial weight, then sum the per-cell costs. If the product-band step has transition width \(1/2\) in \(Q\), its derivatives introduce a factor comparable to \(\sup_{\operatorname{supp}W_F}\|\nabla Q_F^+\|\); it cannot be ignored. Using the true compact bump instead of a separate sharp-in-\(Q\) window may improve this scale, but then the kink at \(u=N\) has to be handled as a separate one-dimensional singular component.

A sufficient (not necessary) global target for this direct Fourier-truncation route is
\[
\sum_{F\in\mathcal F_{\rm high}}R_F^2
\le N^{4/15+o(1)}.
\tag{8.5}
\]
No bound of this strength has been proved. In particular, the Gram coefficients in the rectangle window and \(\|\nabla Q_F^+\|\) may make \(L_F\) much too large. Formulae (4.3), (5.2), and (7.3) are intended to reduce the difficult part before attempting (8.5), not to claim it already holds.

---

## 9. Current assessment and next mathematical target

The joint reciprocal-Weyl calculation identifies a natural transformed object:
\[
\sum_m m^{-5/4}e(2\sqrt{Nm}+1/8)D_{X,A}(m),
\]
where \(D_{X,A}(m)\) counts divisors in the moving interval (2.4). This is the most promising interface with divisor-sum machinery, but the first transform leaves a \(N^{3/5+o(1)}\)-length range at the natural curvature threshold. The periodic tail estimate (3.3) improves the cutoff required for a fixed error, but still asks for \(a\) up to \(N^{3/5+o(1)}\) if the tail is simply discarded. Neither fact closes the \(4/15\) gap.

For finite cells, the zero mode and dual null axes now have exact lower-dimensional descriptions. The \(\xi=0\) issue can be split into (i) a mean-matched smooth reference and (ii) a zero-mean residual with an integrable Fresnel amplitude. The shared mediant diagonal can be assigned by an exact smooth partition of unity. The remaining cellwise work is therefore concentrated in:
- verifying the complementary window identity against the actual child offset/dimension formulas;
- evaluating the reference's zero/null-axis edge integrals with a uniform total cost;
- proving a frontier-summed bound for the non-null bulk modes, using the actual \(L_F\) rather than a formal \(C^\infty\) assertion.

**Bottom line:** the zero-frequency singularity is now explicitly isolable, the internal diagonal can be split exactly, and the reciprocal-Weyl B-process has a concrete short-divisor dual. The missing \(N^{4/15+o(1)}\) saving is still in the cancellation/evaluation of that short-divisor oscillatory sum and in the frontier-summed geometric scale \(L_F\).



### 5.2 The opposite high-boundary null axis: short edge, harmonic block, smooth tail

Now take the other null axis, with frequency \((\gamma,\delta)=(\ell,0)\). Integrating in \(y\) at fixed \(x\) gives the slice
\[
\mathscr B(x)
=\int_{\mathbb R}\rho_+(x-q_0y)\rho_+(y)c(xy)\,dy.
\tag{5.9}
\]
For \(x>0\), substitute \(u=xy\):
\[
\boxed{\displaystyle
\mathscr B(x)=\frac1x\int_A^B
c(u)\rho_+\!\left(x-\frac{q_0u}{x}\right)
\rho_+\!\left(\frac ux\right)\,du.
}
\tag{5.10}
\]
It is zero for \(x\le0\). The smooth cutoffs and compact \(u\)-support make \(\mathscr B\in C_c^\infty(\mathbb R)\), so
\[
\sum_{\ell\in\mathbb Z}\widehat{\mathscr B}(\ell)
=\sum_{x\in\mathbb Z}\mathscr B(x)
\tag{5.11}
\]
is an exact one-dimensional Poisson identity.

Define the threshold function
\[
\lambda_\eta(C)=\frac{\eta+\sqrt{\eta^2+4q_0C}}2,
\qquad
\lambda_\eta(C)-\frac{q_0C}{\lambda_\eta(C)}=\eta.
\tag{5.12}
\]
It satisfies
\[
\lambda_{3/4}(B)-\lambda_{1/4}(A)
\ll 1+\sqrt{q_0}(\sqrt B-\sqrt A)
\ll 1+H\sqrt{\frac{q_0}{N}}
\asymp 1+\sqrt C\,(\log N)^2.
\tag{5.13}
\]
Set
\[
L=\left\lceil\lambda_{3/4}(B)\right\rceil,
\qquad
K=\left\lfloor\frac{4A}{3}\right\rfloor,
\qquad
E=\left\{x\in\mathbb Z:
\left\lfloor\lambda_{1/4}(A)\right\rfloor\le x<L
\right\}.
\tag{5.14}
\]
At the chosen scales \(q_0=o(N)\), so \(L<K\) for sufficiently large \(N\). Moreover \(|E|=O(1+\sqrt C\log^2N)\).

The three ranges are now exact.

- If \(x\in E\), then \(x\le L\ll N\), so \(u/x\ge3/4\) throughout \(u\in[A,B]\). The second cutoff in (5.10) is identically one, and
  \[
  \mathscr B(x)=\frac1x\int_A^B
  c(u)\rho_+\!\left(x-\frac{q_0u}{x}\right)\,du.
  \tag{5.15}
  \]
  If \(x<\lambda_{1/4}(A)\), the first cutoff is zero for every \(u\in[A,B]\). Thus all nonzero lower-edge samples are contained in \(E\), a set of \(O(\log^2N)\) integers.

- If \(L\le x\le K\), both cutoffs in (5.10) are identically one, and
  \[
  \mathscr B(x)=\frac Mx,\qquad M=\int_A^B c(u)\,du.
  \tag{5.16}
  \]

- If \(x\ge K+1\), the first cutoff is identically one, and
  \[
  \mathscr B(x)=F_K(x):=\frac1x\int_A^B c(u)\rho_+(u/x)\,du.
  \tag{5.17}
  \]
  This is the long upper transition, but it varies on the scale \(N\), not on the lattice scale.

The integer sum is therefore exactly
\[
\boxed{\displaystyle
\sum_{x\in\mathbb Z}\mathscr B(x)
=
\sum_{x\in E}\mathscr B(x)
+M(\mathcal H_K-\mathcal H_{L-1})
+\sum_{x=K+1}^\infty F_K(x).
}
\tag{5.18}
\]
The first term has only \(O(\log^2N)\) one-dimensional integrals; the second is a harmonic-number difference.

For the final sum, apply Euler--Maclaurin on \([K,\infty)\). Since \(K\asymp N\), \(u\asymp N\), and \(\rho_+\) is Gevrey-two, differentiation under the \(u\)-integral gives, for \(r\ge1\),
\[
\|F_K^{(r)}\|_{L^1([K,\infty))}
\ll
\|c\|_{L^1}\frac{C_1^r(r!)^2}{N^r}.
\tag{5.19}
\]
At the lower endpoint, \(u/K\ge A/K\ge3/4\), so the step is on its constant plateau to infinite order. Thus
\[
F_K^{(r)}(K)=(-1)^r r!\frac{M}{K^{r+1}}.
\tag{5.20}
\]
With \(p\ge1\) Euler--Maclaurin terms,
\[
\begin{aligned}
\sum_{x=K+1}^\infty F_K(x)
={}&I_K-\frac{M}{2K}
+\sum_{r=1}^p\frac{B_{2r}M}{2rK^{2r}}
+\mathcal E_p,\\
|\mathcal E_p|
\ll{}&\|c\|_{L^1}
\left(\frac{C_2p^2}{N}\right)^{2p},
\end{aligned}
\tag{5.21}
\]
where \(B_{2r}\) are Bernoulli numbers and
\[
I_K=\int_K^\infty F_K(x)\,dx.
\]
Taking \(p=\lceil c_0\log N\rceil\) makes \(\mathcal E_p=O(N^{-B_0})\) for any fixed \(B_0>0\), after fixing \(c_0>0\) and taking \(N\) sufficiently large. The error is in fact stretched-exponentially small in \(\log N\).

The integral \(I_K\) is explicit. Fubini and \(z=u/x\) give
\[
I_K
=\int_A^B c(u)\Psi(u/K)\,du,
\qquad
\Psi(v)=\int_0^v\frac{\rho_+(z)}z\,dz.
\]
Since \(u/K\ge3/4\),
\[
\Psi(u/K)=C_\rho+\log\frac{4u}{3K},
\qquad
C_\rho=\int_{1/4}^{3/4}\frac{\rho_+(z)}z\,dz.
\]
Consequently
\[
\boxed{\displaystyle
I_K
=M\left(C_\rho+\log\frac4{3K}\right)
+\int_A^B c(u)\log u\,du.
}
\tag{5.22}
\]
For the correction \(c(u)=(N-u)_+-\mathbb E[(X-u)_+]\), the remaining log moment is itself an elementary expectation:
\[
\int_A^B c(u)\log u\,du
=L(N)-\mathbb E L(X),
\qquad
L(t)=\frac{t^2}{2}\log t-\frac{3t^2}{4}.
\tag{5.23}
\]
Indeed \(L(t)=\int_0^t(t-u)\log u\,du\).

Combining (5.18)--(5.23) gives a complete costed representation of the opposite null-axis sum:
\[
\boxed{\begin{aligned}
\sum_{\ell\in\mathbb Z}\widehat{\mathscr B}(\ell)
={}&\sum_{x\in E}\frac1x\int_A^B
c(u)\rho_+\!\left(x-\frac{q_0u}{x}\right)\,du
+M(\mathcal H_K-\mathcal H_{L-1})\\
&+M\left(C_\rho+\log\frac4{3K}\right)
+L(N)-\mathbb E L(X)
-\frac{M}{2K}
+\sum_{r=1}^p\frac{B_{2r}M}{2rK^{2r}}
+O(N^{-B_0}).
\end{aligned}}
\tag{5.24}
\]
Thus this second null axis is also reduced to \(O(\log^2N)\) lower-edge slices, harmonic numbers, \(O(\log N)\) Bernoulli corrections, and one smooth one-dimensional expectation. The macroscopic transition is not summed pointwise; Euler--Maclaurin collapses it to its integral and explicit endpoint data.

The remaining qualifications are computational rather than structural: the \(O(\log^2N)\) edge integrals and \(\mathbb E L(X)\) must be evaluated with the already-used Gevrey quadrature at the required bit precision, and the full finite-cell frontier must still sum these costs within the target budget. This closes the *formula* for the opposite null axis of the high boundary cone, not the non-null reciprocal-Weyl modes or the global \(4/15\) theorem.


### 5.3 The log moment reduces to the first few moments of the bump

Write \(X=N+HZ\), with \(|Z|\le1\) and \(\mathbb EZ=0\). Since
\[
L'(t)=t(\log t-1),\quad L''(t)=\log t,\quad
L'''(t)=1/t,\quad L^{(4)}(t)=-1/t^2,
\]
Taylor's theorem on \([N-H,N+H]\), for \(H\le N/2\), gives
\[
\boxed{\displaystyle
L(N)-\mathbb E L(X)
=M\log N-\frac{H^3}{6N}\mathbb E Z^3
+O\!\left(\frac{H^4}{N^2}\right),
}
\tag{5.25}
\]
where \(M=-H^2\mathbb EZ^2/2\). The remainder can be bounded explicitly by
\[
\frac{H^4}{24(N-H)^2}.
\]
At \(H\asymp N^{2/5}\), this is \(O(N^{-2/5})\), already below unit absolute precision. If the bump law is symmetric, \(\mathbb EZ^3=0\), and the log moment is \(M\log N+O(N^{-2/5})\). Thus (5.24) needs only the second and third centered moments, not a separate numerical evaluation of a logarithmic expectation, at the precision relevant to integer rounding.

### 5.4 The lower-edge slices have a polylogarithmic integration scale

For \(x\in E\), the factor \(\rho_+(u/x)\) is one. In (5.15), make the affine substitution
\[
v=x-\frac{q_0u}{x},\qquad
u=\frac{x(x-v)}{q_0},\qquad
du=-\frac{x}{q_0}\,dv.
\]
This gives
\[
\boxed{\displaystyle
\mathscr B(x)=\frac1{q_0}
\int_{x-q_0B/x}^{x-q_0A/x}
c\!\left(\frac{x(x-v)}{q_0}\right)\rho_+(v)\,dv.
}
\tag{5.26}
\]
The integration interval has length
\[
\frac{q_0(B-A)}x
\ll \frac{q_0H}{\sqrt{q_0N}}
=H\sqrt{\frac{q_0}{N}}
\asymp \sqrt C\,(\log N)^2.
\tag{5.27}
\]
The only nonsmooth point of \(c\) is its hinge at \(u=N\), corresponding to
\[
v_N(x)=x-\frac{q_0N}{x}.
\]
Split the integral at \(v_N(x)\) whenever that point lies in the interval. On each side, the hinge is affine and the expectation term has the Gevrey-two regularity inherited from \(f_X\). Since \(du/dv=x/q_0\asymp H/(\sqrt C\log^2N)\), the Gevrey scale in \(v\) is polylogarithmic. Hence each of the \(O(\log^2N)\) edge slices is a one-dimensional Gevrey quadrature problem on a polylogarithmic interval, rather than a length-\(H\) or length-\(N\) sum.

Split additionally at \(v=1/4\), \(v=3/4\), and \(v_N(x)\). There are at most four nontrivial pieces. On the plateau pieces, rescale the whole interval to \([0,1]\); the \(u\)-range is \(O(H)\), so the composed expectation term has uniform Gevrey-two constants. On the cutoff-transition piece, the \(v\)-interval has fixed length \(1/2\), while the \(u\)-variation is only \(O(H/\log^2N)\), again giving uniform Gevrey-two constants. A standard Gevrey-two trapezoidal/Clenshaw--Curtis rule therefore needs \(O((\log N)^2)\) nodes per slice for error \(N^{-B_0}/|E|\), with constants depending on the fixed bump and \(B_0\). Since \(|E|=O(\log^2N)\), the total quadrature-node count is \(O(\log^4N)\) for this opposite-axis family.

This is a structural quadrature reduction. To turn the node count into a bit-complexity theorem, one still needs explicit derivative constants for the chosen bump and a precision allocation across all edge slices.


The preceding rescaling shows that this is polylogarithmic in a more concrete sense: split at the two fixed step endpoints and the transported hinge, then use \(O(\log^2N)\) Gevrey-two quadrature nodes on each of the at most four normalized pieces per \(x\). With \(O(\log^2N)\) values of \(x\), this gives \(O(\log^4N)\) quadrature nodes for the opposite-axis family, conditional only on the uniform derivative constants of the fixed bump.


## 2.3 A second B-process in the dual variable is an involution, not a new saving

There is a useful obstruction to the most tempting next step. Fix \(a\) and a dyadic cutoff \(\omega(y/X)\). The first B-process replaces the \(y\)-sum by
\[
\frac{(aN)^{3/4}}{\sqrt2}
\sum_{k\ge1} k^{-5/4}
\omega\!\left(\frac{\sqrt{aN/k}}X\right)
e\!\left(2\sqrt{aNk}+\frac18\right).
\tag{2.5}
\]
Now apply Poisson summation to this \(k\)-sum. With dual frequency \(h\), the phase is
\[
\Phi_h(k)=2\sqrt{aNk}-hk.
\]
Its stationary point exists for \(h>0\) and is
\[
k_*=\frac{aN}{h^2},\qquad
\Phi_h(k_*)=\frac{aN}{h},\qquad
\Phi_h''(k_*)=-\frac{h^3}{2aN}.
\tag{2.6}
\]
The amplitude at the saddle is
\[
\frac{(aN)^{3/4}}{\sqrt2}k_*^{-5/4}
=\frac{h^{5/2}}{\sqrt{2aN}}.
\]
Dividing by \(\sqrt{|\Phi_h''(k_*)|}\), the stationary-phase factor, gives exactly
\[
\frac{h^{5/2}}{\sqrt{2aN}}
\frac{\sqrt{2aN}}{h^{3/2}}=h.
\tag{2.7}
\]
The negative curvature contributes the phase \(-1/8\), which cancels the \(+1/8\) from the first B-process. Finally,
\[
\omega\!\left(\frac{\sqrt{aN/k_*}}X\right)
=\omega(h/X).
\]
Thus the second B-process has principal term
\[
\sum_{h\ge1}h\,\omega(h/X)e(aN/h),
\tag{2.8}
\]
which is precisely the original dyadic sum \(W_{a,X}\).

This is more than a heuristic phase resemblance: the stationary point, amplitude, cutoff, and Maslov phase all return exactly. The B-transform is microlocally self-inverting here. Applying another one-dimensional B-process to the \(k\)-sum cannot by itself produce a shorter evaluator; at principal-symbol level it reconstructs the original \(y\)-sum. Any useful second transform must act on additional arithmetic structure—most plausibly the moving divisor coefficient \(D_{X,A}(m)\)—rather than merely transforming the square-root phase again.

The statement is at the principal stationary-phase level. A quantitative algorithm would still have to propagate both B-process remainders, endpoint terms, and the finite \(a\)-cutoff. But it rules out treating a second B-process as an independent source of cancellation.


## 2.4 Two-dimensional Poisson in \((a,k)\): a degenerate divisor resonance

The next natural attempt is to Poisson-sum the *pair* \((a,k)\) in (2.1), after inserting smooth cutoffs in \(a\) and \(k\). The phase against dual frequency \((r,s)\in\mathbb Z^2\) is
\[
\Phi_{r,s}(a,k)=2\sqrt{Nak}-ra-sk.
\tag{2.9}
\]
Its critical equations are
\[
r=\sqrt{\frac{Nk}{a}},\qquad
s=\sqrt{\frac{Na}{k}}.
\tag{2.10}
\]
Multiplying gives the exact arithmetic condition
\[
\boxed{rs=N.}
\tag{2.11}
\]
If \(r,s>0\) and \(rs=N\), the critical set is not an isolated point: it is the entire ray
\[
k=\frac rs\,a.
\tag{2.12}
\]
This is forced by homogeneity. Along that ray,
\[
2\sqrt{Nak}=ra+sk,
\]
so the dual phase vanishes identically. The Hessian has determinant zero; ordinary nondegenerate two-dimensional stationary phase does not apply.

For \(rs\ne N\), there is no exact critical point. But the finite \(a\)-range makes *near*-resonances relevant. To see the scale, put \(t=k/a\). The phase becomes
\[
a\psi_{r,s}(t),\qquad
\psi_{r,s}(t)=2\sqrt{Nt}-r-st.
\]
For fixed \(s>0\), its \(t\)-stationary point is \(t=N/s^2\), and
\[
\psi_{r,s}(N/s^2)=N/s-r=\frac{N-rs}{s}.
\tag{2.13}
\]
On a dyadic radial block \(a\asymp U\), this residual phase is unresolved whenever
\[
|N-rs|\lesssim \frac{s}{U}.
\tag{2.14}
\]
In the low-curvature range \(U\le A_0=X^3/N\), with \(s\asymp X\), the tolerance \(s/U\) is at least \(X/A_0=N/X^2\). Thus the exact divisor pairs \(rs=N\) sit inside a much wider near-resonant band. Merely observing that (2.11) has \(\tau(N)\) solutions is not enough to bound the dual sum: the off-divisor near-resonances are not separated at this radial resolution.

The \(t\)-stationary calculation makes the degeneracy explicit. Since
\[
\psi''_{r,s}(N/s^2)=-\frac{s^3}{2N},
\]
the leading \(t\)-stationary factor, including the amplitude
\(N^{3/4}a^{-3/2}t^{-5/4}/\sqrt2\) and the Jacobian \(dk=a\,dt\), is
\[
s\,a^{-2}e\!\left(a\frac{N-rs}{s}\right)\omega(s/X)
\]
up to the usual stationary-phase remainder. The remaining radial integral is therefore a Fourier transform of the \(a^{-2}\) weight at frequency \((N-rs)/s\). This is a useful reduction of the geometry, but not yet a saving: one must control the aggregate of these near-resonant radial transforms uniformly in \(r,s\), including the dyadic \(U\)-sum and the \(a\)-cutoff endpoints.

**Conclusion of this test.** Two-dimensional Poisson exposes a divisor-resonance surface, but its degeneracy and near-resonant width prevent a direct reduction to the \(\tau(N)\) exact divisors. The next genuinely arithmetic subproblem is a uniform estimate for
\[
\sum_{s\asymp X}\sum_{r\in\mathbb Z}
s\,\widehat{\chi_U(a)a^{-2}}
\!\left(\frac{rs-N}{s}\right),
\tag{2.15}
\]
with the actual smooth radial partition and the correct stationary-phase remainders. No \(N^{4/15}\) bound follows from the geometry alone.


There is also an exact warning hidden in (2.15). If the radial amplitude is \(f_U(a)\), then summing its Fourier samples over *all* \(r\) gives, by Poisson,
\[
\sum_{r\in\mathbb Z}\int_{\mathbb R}
f_U(a)e\!\left(a\left(\frac Ns-r\right)\right)\,da
=\sum_{a\in\mathbb Z}f_U(a)e(aN/s).
\tag{2.16}
\]
Thus an unrestricted \(r\)-sum reconstructs the original periodic \(a\)-sum at \(y=s\). The apparent dual localization near \(r=N/s\) is not by itself a compression: the remaining \(r\)-frequencies collectively encode the Bernoulli value \(B_2(\{N/s\})\). A successful use of (2.15) must either evaluate that periodization faster across \(s\), or prove that a restricted near-resonant \(r\)-window captures the required total with a certified tail. This makes the connection to the original truncated Bernoulli sum exact, not just asymptotic.


## 2.5 Divisor sparsity of the near-resonant radial blocks

The near-resonant band in (2.14) is not merely a wide collection of unrelated pairs. It has a useful exact divisor encoding. Fix a dyadic radial block \(a\asymp U\), with \(U\ge4\), and a dyadic dual block \(S\le s<2S\), where \(S\asymp X\). Write
\[
\delta_s=\left\|\frac Ns\right\|_{\mathbb R/\mathbb Z}.
\]

### Lemma 2.5.1 (near-resonant pair count)

For \(1\le T\le U/4\),
\[
\boxed{\displaystyle
\#\left\{s\in[S,2S)\cap\mathbb Z:
\delta_s\le\frac TU\right\}
\ll_\epsilon
\left(1+\frac{ST}{U}\right)N^\epsilon.
}
\tag{2.28}
\]
In particular, the genuinely dominant band \(U\delta_s\le1\) contains only
\[
O_\epsilon\!\left((1+S/U)N^\epsilon\right)
\]
values of \(s\), and for each such \(s\) there is at most one resonant integer \(r\).

**Proof.** For each counted \(s\), let \(r\) be the nearest integer to \(N/s\) and put
\[
d=N-rs.
\]
Since \(s<2S\),
\[
|d|=s\delta_s\le \frac{2ST}{U}.
\]
Also \(s\mid N-d\). For each fixed integer \(d\), the number of possible \(s\in[S,2S)\) is at most \(\tau(N-d)\). In the present range \(S\ll N^{2/5+o(1)}\) and \(T/U\le1/4\), we have \(N-d\asymp N\), so the standard divisor bound gives
\[
\#\{\text{pairs }(s,r)\}
\le
\sum_{|d|\le 2ST/U}\tau(N-d)
\ll_\epsilon
\left(1+\frac{ST}{U}\right)N^\epsilon.
\]
The interval of possible \(r\)'s has length \(2T/U\le1/2\), so there is at most one such \(r\) for each \(s\). \(\square\)

### Fourier localization and the aggregate bound

Let \(\chi\in C_c^\infty((1,2))\) be the radial partition function and
\[
f_U(a)=a^{-2}\chi(a/U).
\]
Scaling followed by repeated integration by parts gives, for every fixed \(M_0\ge1\),
\[
\left|\widehat f_U(\xi)\right|
\ll_{M_0} U^{-1}(1+U|\xi|)^{-M_0}.
\tag{2.29}
\]
For fixed \(s\), the sum over \(r\) is therefore dominated by the nearest integer to \(N/s\); the remaining \(r\)'s contribute \(O(U^{-M_0-1})\). Decomposing \(U\delta_s\) into dyadic shells and applying Lemma 2.5.1 yields, for \(M_0>1\),
\[
\sum_{S\le s<2S}\sum_{r\in\mathbb Z}
\left|\widehat f_U\!\left(\frac Ns-r\right)\right|
\ll_{\epsilon,M_0}
U^{-1}N^\epsilon\left(1+\frac SU\right)
+\frac{S}{U^{M_0+1}}.
\tag{2.30}
\]
Consequently the absolute aggregate of the leading terms in (2.15) obeys
\[
\boxed{\displaystyle
\sum_{S\le s<2S}\sum_{r\in\mathbb Z}
s\left|\widehat f_U\!\left(\frac{N-rs}{s}\right)\right|
\ll_{\epsilon,M_0}
N^\epsilon\left(\frac SU+\frac{S^2}{U^2}\right)
+\frac{S^2}{U^{M_0+1}}.
}
\tag{2.31}
\]
The important new point is the divisor-count bound on the *number* of dominant resonances. The absolute-size estimate (2.31) is a separate statement; it should not be mistaken for an operation count.

### Why this sparsity does not yet give \(4/15\)

At first sight, the \(O(N^\epsilon S/U)\) dominant pairs look promising when \(U\) is near the maximal low-curvature scale
\[
A_0=\frac{X^3}{N}.
\]
But there are also smaller \(U\)-blocks. On \(a\asymp U\), the direct first B-process has
\[
k\asymp\frac{UN}{X^2},
\qquad
C_{\rm B}(U)\asymp U\frac{UN}{X^2}
=\frac{U^2N}{X^2}
\tag{2.32}
\]
dual terms. If one optimistically assumes that the dominant pairs in Lemma 2.5.1 can be *listed* and evaluated in polylogarithmic cost, the two candidate costs are
\[
C_{\rm hybrid}(U)
\lesssim
\min\left(\frac{U^2N}{X^2},\,\frac XU\right)N^{o(1)}.
\tag{2.33}
\]
Their crossover is
\[
U_c^3=\frac{X^3}{N},\qquad
U_c=\frac{X}{N^{1/3}},
\qquad
C_{\rm hybrid}(U_c)=N^{1/3}.
\tag{2.34}
\]
For \(X=N^{2/5}(\log N)^{-2+o(1)}\), this is
\[
U_c=N^{1/15}(\log N)^{-2+o(1)},
\qquad C_{\rm hybrid}(U_c)=N^{1/3+o(1)}.
\]
The dyadic sums on either side are geometric and have the same \(N^{1/3+o(1)}\) envelope. Thus this straightforward two-regime use of the divisor sparsity does not beat the already-established \(N^{9/28+o(1)}\) branch, let alone reach \(N^{4/15+o(1)}\).

There is also a genuine algorithmic gap: Lemma 2.5.1 bounds the cardinality of
\[
\{(s,d):S\le s<2S,\ |d|\ll S/U,\ s\mid N-d\},
\]
but does not provide a sublinear-time procedure for listing it. Scanning \(s\) costs \(S\); scanning \(d\) requires finding divisors of the shifted integers \(N-d\), and no batched divisor-enumeration routine with the required bit cost has been supplied. The \(N^{1/3+o(1)}\) crossover is therefore an *optimistic term-count model*, not a proved algorithmic upper bound.

**Conclusion.** The near-resonant set is divisor-sparse, with a clean \(N^\epsilon(1+ST/U)\) counting law. This sharpens the qualitative obstruction in §2.4, but the elementary hybrid balance stalls at \(N^{1/3+o(1)}\). To improve it, one needs either a faster way to enumerate the divisors of the short shifts \(N-d\), or a further transform that aggregates the shifted-divisor family without listing its members. No \(N^{4/15+o(1)}\) or \(N^{1/5+o(1)}\) evaluator is obtained.


## 2.6 The \(S/U\) resonance count is sharp in the worst case

The cardinality scale in Lemma 2.5.1 cannot in general be improved to \(o(S/U)\) uniformly in \(N\). Assume \(S/U\to\infty\), and define
\[
R_U(N;S)=
\#\left\{s\in[S,2S)\cap\mathbb Z:
\left\|\frac Ns\right\|\le\frac1U\right\}.
\]
For each fixed \(s\), exactly
\[
K_s=2\left\lfloor\frac{s}{U}\right\rfloor+1
\asymp \frac{s}{U}
\]
residue classes modulo \(s\) satisfy the displayed condition. Let
\[
\mathcal I=[N_0+1,N_0+2S]\cap\mathbb Z.
\]
Because \(s<2S=|\mathcal I|\), this interval contains at least one complete residue system modulo \(s\). Therefore
\[
\begin{aligned}
\sum_{N\in\mathcal I}R_U(N;S)
&=\sum_{S\le s<2S}
\#\left\{N\in\mathcal I:
\left\|\frac Ns\right\|\le\frac1U\right\}\\
&\ge\sum_{S\le s<2S}K_s
\gg \frac{S^2}{U}.
\end{aligned}
\]
Dividing by \(|\mathcal I|=2S\) gives
\[
\boxed{\displaystyle
\max_{N\in\mathcal I}R_U(N;S)\gg\frac SU.
}
\tag{2.35}
\]
If \(S=o(N_0)\), every \(N\in\mathcal I\) remains on the same asymptotic \(N\)-scale. Thus the lower bound is a genuine worst-case statement within a short interval around any sufficiently large input scale, not an average over inputs of radically different sizes.

At the hybrid crossover \(S\asymp X=N^{2/5}(\log N)^{-2}\) and \(U=U_c=X/N^{1/3}\), this gives
\[
R_{U_c}(N;S)\gg N^{1/3}
\]
for some \(N\) in every interval of \(2S\) consecutive inputs. Consequently, any method that explicitly processes each dominant near-resonant pair has a worst-case \(\Omega(N^{1/3})\) term count at the balanced scale. The divisor-sparsity upper bound is therefore essentially sharp for termwise processing. The only route past this barrier is a *bulk evaluator* for the shifted-divisor sum, not a better pointwise count or a faster loop over the same resonant pairs.


## 2.7 The resonant bulk is a polylogarithmic family of weighted divisor-prefix moments

The previous section treated the near-resonant pairs as objects to list. There is a more useful bulk representation.

Let
\[
f_U(a)=a^{-2}\chi(a/U),\qquad
F(z)=\int_0^\infty t^{-2}\chi(t)e(-zt)\,dt,
\]
where \(\chi\) is the fixed Gevrey-two cutoff supported in \((1,2)\). Then
\[
\widehat f_U(\xi)=U^{-1}F(U\xi).
\]
For \(S\le s<2S\), define the leading radial Poisson block
\[
\mathcal B_{U,S}(N)
=\sum_{S\le s<2S}\sum_{r\in\mathbb Z}
s\,\widehat f_U\!\left(\frac Ns-r\right).
\tag{2.36}
\]
This is the principal clean-stationary expression from §2.4, not the full B-process identity; its endpoint and stationary-phase remainders remain separate.

Put
\[
D=\frac SU,\qquad w=\frac sS,\qquad z=\frac{N-rs}{D}.
\]
The scaling identity is exact:
\[
\boxed{\displaystyle
\mathcal B_{U,S}(N)
=D\sum_{S\le s<2S}\sum_{r\in\mathbb Z}
w\,F(z/w).
}
\tag{2.37}
\]
For Gevrey-two \(\chi\), \(F(z)\ll \exp(-c\sqrt{|z|})\) on the real axis. Since the \(z\)-values for fixed \(s\) are spaced by \(s/D=Uw\ge1\), truncating to
\[
|z|\le T,\qquad T=C_B(\log N)^2,
\tag{2.38}
\]
makes the omitted total \(O(N^{-B})\), after choosing \(C_B\) sufficiently large relative to the fixed prefactors. In this band \(rs=N+O(DT)>0\), so only \(r\ge1\) occurs.

On the compact rectangle \(1\le w\le2,\ |z|\le T\), the function
\[
\Phi(w,z)=wF(z/w)
\]
admits a polynomial approximation
\[
\Phi(w,z)=\sum_{j\le P_w}\sum_{k\le P_z}c_{jk}w^jz^k
+O(N^{-B-2}),
\qquad
P_w,P_z=(\log N)^{O(1)}.
\tag{2.39}
\]
One explicit construction is to Taylor-expand the entire function \(F(z/w)\) in \(z\), using that the support of \(\chi\) bounds all Taylor moments by \(C^k\), and then approximate the powers \(w^{1-k}\) uniformly on \([1,2]\) by truncated binomial expansions about \(w=3/2\). Both truncation orders can be chosen \(O_B((\log N)^2)\). The coefficient precision can be increased so that, after summing the \(O(S(1+T/U))\) points in the product band, the total approximation error is \(O(N^{-B})\).

Let
\[
M_-=\left\lceil N-DT\right\rceil,\qquad
M_+=\left\lfloor N+DT\right\rfloor
\]
and define the polynomially weighted divisor-prefix moments
\[
\boxed{\displaystyle
H_{a,b}(X;S)
=\sum_{\substack{S\le s<2S,\ r\ge1\\sr\le X}}s^a r^b,
\qquad a,b\in\mathbb Z_{\ge0}.
}
\tag{2.40}
\]
Substituting (2.39) into (2.37), then expanding
\[
s^j(N-sr)^k
=\sum_{\ell=0}^k
(-1)^\ell {k\choose\ell}N^{k-\ell}s^{j+\ell}r^\ell,
\]
gives
\[
\boxed{\begin{aligned}
\mathcal B_{U,S}(N)
={}&D\sum_{j\le P_w}\sum_{k\le P_z}
c_{jk}S^{-j}D^{-k}
\sum_{\ell=0}^k(-1)^\ell{k\choose\ell}N^{k-\ell}\\
&\quad\cdot
\left[
H_{j+\ell,\ell}(M_+;S)
-H_{j+\ell,\ell}(M_--1;S)
\right]
+O(N^{-B}).
\end{aligned}}
\tag{2.41}
\]
After grouping repeated moment indices, only polylogarithmically many \(H_{a,b}\) values occur. Thus the leading near-resonant block has been reduced to a polylogarithmic family of exact weighted hyperbola-prefix sums. No individual divisor/factor pair needs to be generated in this representation.

### 2.7.1 A sharp-window identity: the unweighted count is a second Riesz difference

There is an especially simple exact special case. Suppose \(2D+1<S\), with \(D\) a nonnegative integer. For every \(s\in[S,2S)\), the interval \([N-D,N+D]\) contains at most one multiple of \(s\). Therefore
\[
\boxed{\displaystyle
\sum_{S\le s<2S}
\mathbf 1_{\{\exists r:\ |N-rs|\le D\}}
=
H_{0,0}(N+D;S)-H_{0,0}(N-D-1;S).
}
\tag{2.42}
\]
Writing
\[
\mathcal R_S(x)=\sum_{S\le s<2S}\sum_{r\ge1}(x-sr)_+,
\]
we have
\[
H_{0,0}(X;S)=\mathcal R_S(X+1)-\mathcal R_S(X),
\]
so (2.42) is exactly
\[
\boxed{\begin{aligned}
&\mathcal R_S(N+D+1)-\mathcal R_S(N+D)\\
&\qquad-\mathcal R_S(N-D)+\mathcal R_S(N-D-1).
\end{aligned}}
\tag{2.43}
\]
This gives an exact aggregate count by four partial first-Riesz values; it does not require factoring the shifted integers \(N-d\). The smooth transform (2.41) needs higher coordinate-weighted moments \(H_{a,b}\), not just \(H_{0,0}\).

### What algorithmic theorem is now needed

A sufficient new primitive would evaluate
\[
H_{a,b}(X;S)
=\sum_{\substack{S\le s<2S\\r\ge1,\ sr\le X}}s^a r^b
\]
for \(X=N+O(N^{1/3}\log^2N)\), \(S\asymp N^{2/5}\), and \(a,b\le(\log N)^{O(1)}\), in \(N^{4/15+o(1)}\) bit operations, uniformly in the polynomial degree with only polylogarithmic overhead. The degree restriction is essential: (2.41) is not useful if the cost grows exponentially in \(a+b\).

The current general-weight/Farey notes already call for polynomial moments and row/column power sums on branch polygons. What has not been proved is that this machinery evaluates the *factor-size-restricted hyperbola moments* (2.40), with the stated degree and total-node cost. In particular, \(H_{a,b}\) is not automatically the same as the existing product-only first Riesz mean: the factor \(s^a r^b\) is a coordinate weight, and the strip \(S\le s<2S\) must be retained through the recursion.

This is now a sharply specified route for testing the \(4/15\) target. It replaces a termwise \(N^{1/3}\) resonance loop by a polylogarithmic number of weighted prefix queries, conditional on the missing moment oracle. It does not yet prove that oracle or the full \(4/15\) evaluator.


## 2.8 Short-interval divisor results: relevant scale, but not an algorithm

Patrick Letendre's paper *Divisors of an Integer in a Short Interval*, published in *Integers* 26 (2026), A115 (October 7, 2026), studies
\[
D_n(X,Y)=\#\{d\mid n:X\le d\le X+Y\}.
\]
Theorem 1 specializes at
\[
\theta=\frac25,\qquad \eta=\frac13
\]
to \(\xi(\theta,\eta)=4(\theta-\eta)=4/15\), and hence
\[
D_n(n^{2/5},n^{1/3})
\ll
\tau(n)^{11/15}V(n)\log\tau(n)
=n^{o(1)},
\tag{2.44}
\]
where \(V(n)\) is the largest exponent in the prime factorization of \(n\). The numerical appearance of \(4/15\) is striking, but it is an exponent saving in a divisor-count bound, not an algorithmic complexity exponent.

The theorem controls a single power-aligned short interval near \(n^{2/5}\). Our block spans the full dyadic range \(s\asymp N^{2/5}\), and the weighted sum (2.41) ranges over all the corresponding product pairs. Even extending the pointwise theorem uniformly to translated intervals would give a sparsity statement, not a procedure for evaluating their weighted aggregate. It therefore supports the plausibility of subpolynomial local divisor counts but does not replace the moment oracle in (2.40).

Likewise, Matomäki, Radziwiłł, Shao, Tao and Teräväinen's 2026 *Higher uniformity of arithmetic functions in short intervals II* concerns almost all interval locations, with power-length hypotheses in its applications. Such results are valuable distributional evidence, but they do not give a deterministic bound for this particular input \(N\) at the critical \(D=N^{1/3+o(1)}\) scale.

References:
- P. Letendre, [Divisors of an Integer in a Short Interval](https://math.colgate.edu/~integers/aa115/aa115.pdf), *Integers* 26 (2026), A115; [arXiv:2503.12146](https://arxiv.org/abs/2503.12146).
- K. Matomäki, M. Radziwiłł, X. Shao, T. Tao and J. Teräväinen, [Higher uniformity of arithmetic functions in short intervals II. Almost all intervals](https://doi.org/10.1007/s00222-026-01408-6), *Inventiones Mathematicae* 244 (2026), 967–1091.



## 2.9 Compatibility with the existing polynomial-moment recursion

The new moments \(H_{a,b}\) are not a new weight class. They are a product-band sum with a fixed factor rectangle.

Let \(X_-\le X_+\), \(S\ge1\), and \(R=\lfloor X_+/S\rfloor\). Then
\[
\boxed{\displaystyle
H_{a,b}(X_+;S)-H_{a,b}(X_--1;S)
=
\sum_{\substack{S\le s\le2S-1,\ 1\le r\le R\\
X_-\le sr\le X_+}}s^ar^b.
}
\tag{2.44}
\]
The restriction \(r\le R\) is redundant on the product band, but makes the finite window explicit.

Now take any determinant-one chart
\[
\binom{s}{r}
=
\begin{pmatrix}\alpha&\beta\\ \gamma&\delta\end{pmatrix}
\binom{x}{y},
\qquad \alpha\delta-\beta\gamma=1.
\]
The weight becomes the bivariate polynomial
\[
Q_{a,b}(x,y)
=(\alpha x+\beta y)^a(\gamma x+\delta y)^b,
\qquad \deg Q_{a,b}=a+b.
\tag{2.45}
\]
The factor rectangle \(S\le s<2S,\ 1\le r\le R\) becomes the intersection of four affine half-planes in \((x,y)\), hence a convex lattice polygon. Under every unimodular child shear, those four inequalities remain affine. Thus the algebraic part of the \(H_{a,b}\) oracle is already covered by the mixed-moment calculation in the polynomial-weight extension: once a clipped branch piece is represented as a bounded-complexity union of the supported triangle/strip pieces, its polynomial weight is evaluated with \(\operatorname{poly}(a+b)\) exact rational operations per piece.

There is also an immediate bivariate extension of the paired-rectangle identity from that note. For any polynomial \(Q(x,y)\), define
\[
\mathcal W_Q(F,B;X)
=\sum_{\substack{(t,s)\in B\\x,y\ge1,\ xy\le X}}Q(x,y).
\]
Then for \(X_-\le X_+\),
\[
\boxed{\displaystyle
\mathcal W_Q(F,B_1;X_+)-\mathcal W_Q(F,B_0;X_--1)
=
\sum_{\substack{(t,s)\in B_0\cap B_1\\X_-\le xy\le X_+}}Q(x,y)
+\mathcal W_Q(F,B_1\setminus B_0;X_+)
-\mathcal W_Q(F,B_0\setminus B_1;X_--1).
}
\tag{2.46}
\]
The proof is the same pointwise indicator identity as Theorem 9.1 of the polynomial-weight note; it uses no property of \(Q\) beyond being a well-defined weight. For \(H_{a,b}\), take \(B_0=B_1\) to be the same factor-window polygon. The entire query is then a single product band in a fixed window; no root-rectangle displacement term is introduced at this algebraic level.

**What is not automatic.** The existing moment formulas are explicit for the branch triangles and terminal row/column pieces in the current recursion. After intersecting them with the four affine factor-window inequalities, one still has to prove that every clipped piece has a constant- or polylogarithmic-size decomposition into moment-evaluable lattice polygons, and that the number of paired states/mismatch pieces stays within the target budget. The child shears preserve affine inequalities, but that alone does not bound the total number of states or prove a common-branch recurrence. Thus the polynomial degree issue is closed; the clipped traversal/cost issue is not.

### 2.9.1 The low-\(m\) split coordinate is stable on the resonant width

There is one useful stability consequence of the existing split-displacement inequality (4.1) in the proof ledger. Let
\[
u(n)=\operatorname{isqrt}\!\left(4pn+\left\lfloor\frac n{D_0}\right\rfloor\right),
\qquad D_0\ge p\ge1,
\]
and let \(n_1=n_0+\Delta\), with
\[
n_0\ge N/2,\quad p\le C_0N^{1/5},\quad
0\le\Delta\le C_1N^{1/3}(\log N)^2.
\]
Then (4.1) gives
\[
u(n_1)-u(n_0)
\le
1+O(N^{-1/15}(\log N)^2)
 +O(N^{-1/6}(\log N)^2)
 +O(N^{-1/2})<2
\]
for sufficiently large \(N\), with constants depending only on \(C_0,C_1\). Since \(u(n_i)\) are integers,
\[
\boxed{u(n_1)-u(n_0)\le1.}
\tag{2.47}
\]
The transposed statement holds with \(q\le C_0N^{1/5}\) for the other split coordinate.

At the crossover \(U_c=X/N^{1/3}\), the product-band half-width in (2.38) is
\[
DT\asymp\frac{S}{U_c}(\log N)^2
\asymp N^{1/3}(\log N)^{O(1)}
\]
when \(S\asymp X\asymp N^{2/5}(\log N)^{O(1)}\). Hence the first split coordinate moves by at most one throughout the low-\(m\) range \(p\le P_H\asymp N^{1/5}\).

This is stronger than an \(O(1)\) root-only bound, but deliberately weaker than a paired-tree stability theorem: it controls this one square-root split coordinate only. It does not by itself control the other polygon endpoints, strip-state changes, or branch/leaf mismatches. Those still need their own displacement and frontier charges.


## 2.10 A fixed-dimensional exact oracle for every clipped polynomial-moment piece

The remaining local issue in §2.9 is the lattice-point sum over the intersection of a branch polygon with the factor-window inequalities. There is a general exact algorithmic primitive for this: short rational generating functions in fixed dimension.

Let \(P\subset\mathbb R^2\) be a bounded rational polygon given by at most \(m_0\) rational linear inequalities, with all coefficient numerators and denominators having at most \(L\) bits. Let \(Q(u,v)\in\mathbb Q[u,v]\) have total degree at most \(d\), and coefficient bit length at most \(B\).

### Theorem 2.10.1 (weighted rational-polygon oracle)

For fixed \(m_0\), the exact sum
\[
\boxed{\displaystyle
\sum_{(u,v)\in P\cap\mathbb Z^2}Q(u,v)
}
\tag{2.48}
\]
can be computed in time polynomial in \(L+B+d\). In particular, when \(L,B,d=(\log N)^{O(1)}\), the bit complexity is \(N^{o(1)}\).

**Proof.** First compute the short rational generating function
\[
G_P(z_1,z_2)=
\sum_{(u,v)\in P\cap\mathbb Z^2}z_1^uz_2^v.
\]
By Barvinok's fixed-dimension algorithm, for dimension two this has a rational representation of size polynomial in the input bit length. After expanding any bounded-size numerators, write it as a signed sum of terms whose denominators are products of at most two factors
\[
1-z_1^{a}z_2^{b},\qquad (a,b)\in\mathbb Z^2\setminus\{(0,0)\}.
\]
Let \(R\) be the number of denominator vectors in this representation; \(R\) is polynomial in \(L\).

Choose an integer \(\lambda\) and specialize
\[
z_1=e^t,\qquad z_2=e^{\lambda t}.
\]
For a denominator vector \((a,b)\), the corresponding factor becomes
\[
1-e^{(a+\lambda b)t}.
\]
It is not identically zero provided \(a+\lambda b\ne0\). Each vector with \(b\ne0\) forbids at most one integer \(\lambda\), and a vector with \(b=0\) forbids none. Hence among any \(R+d+1\) consecutive integers there are at least \(d+1\) admissible values. Choose distinct admissible values
\[
\lambda_0,\ldots,\lambda_d.
\]

For each admissible \(\lambda\),
\[
G_P(e^t,e^{\lambda t})
=\sum_{(u,v)\in P\cap\mathbb Z^2}e^{t(u+\lambda v)}.
\]
The coefficient of \(t^k\) is
\[
\frac1{k!}M_k(\lambda),\qquad
M_k(\lambda)=
\sum_{(u,v)\in P\cap\mathbb Z^2}(u+\lambda v)^k.
\]
Each rational-function summand has pole order at most two at \(t=0\). Expand every summand as a Laurent series through degree \(d\), sum the expansions, and use the fact that the total is the finite exponential sum above, hence analytic at zero. The negative powers cancel exactly. This computes \(M_k(\lambda_j)\) for every \(0\le k\le d\) and every selected \(\lambda_j\).

For fixed \(k\),
\[
M_k(\lambda)
=\sum_{j=0}^k {k\choose j}\lambda^j\mu_{k-j,j},
\qquad
\mu_{i,j}:=\sum_{(u,v)\in P\cap\mathbb Z^2}u^iv^j.
\]
This is a polynomial in \(\lambda\) of degree at most \(k\). Its values at any \(k+1\) of the selected distinct \(\lambda_j\)'s determine all its coefficients by exact rational interpolation. Thus every mixed moment \(\mu_{i,j}\), \(i+j\le d\), is computed. Expanding \(Q\) in monomials gives (2.48).

The number of selected directions is \(O(R+d)\). Laurent expansion to order \(d\), rational interpolation, and the final polynomial combination all require polynomially many rational operations. The coefficient bit lengths remain polynomial: the direction parameters have \(O(\log(R+d))\) bits, the exponential-series coefficients through order \(d\) have \(O(d(L+\log(R+d)+\log d))\) bits per term up to polynomial accumulation, and the output moment has \(O(dL+B+L)\) bits beyond the input coefficient growth. Therefore the whole procedure is polynomial in \(L+B+d\). Degenerate polygons are handled separately as rational segments or points, or by the corresponding lower-dimensional generating function. \(\square\)

### Application to the clipped Farey pieces

In §2.9, the factor window
\[
S\le s\le2S-1,\qquad 1\le r\le R
\]
becomes four affine inequalities in any determinant-one chart. Every branch triangle, terminal strip, or bounded node polygon is already described by a constant number of affine inequalities. Intersecting it with the factor window therefore gives a rational polygon with \(m_0=O(1)\) facets. Under a unimodular child shear, the factor-window inequalities remain affine and their coefficient bit lengths remain \(O(\log N)\).

The weight
\[
s^ar^b=(\alpha u+\beta v)^a(\gamma u+\delta v)^b
\]
is a polynomial of degree \(a+b\). If \(a+b\le(\log N)^{O(1)}\) and the chart coefficients have \(O(\log N)\) bits, its coefficient bit lengths are also \((\log N)^{O(1)}\). Theorem 2.10.1 therefore evaluates each clipped branch/strip/terminal piece in \(N^{o(1)}\) bit operations, without enumerating its lattice points and without requiring a bespoke triangle decomposition.

This closes the *local clipped-moment evaluation* gap in §2.9, subject to the usual exact description of each branch piece by its affine inequalities. It does not bound how many paired states or clipped pieces the global traversal visits. In particular, it does not prove the paired-frontier coverage, common-branch recurrence, or \(N^{4/15+o(1)}\) total state count. Those global traversal obligations remain the main obstacle.

**References.** A. I. Barvinok, “A Polynomial Time Algorithm for Counting Integral Points in Polyhedra When the Dimension is Fixed,” *Mathematics of Operations Research* 19 (1994), 769–779; A. Barvinok and K. Woods, “Short Rational Generating Functions for Lattice Point Problems,” *Journal of the AMS* 16 (2003), 957–979.


## 2.11 The conjugate branch boundary moves by only \(N^{1/15+o(1)}\) on a low spine

The split coordinate stability in §2.9.1 controls the \(u\)-coordinate. For a one-sided branch/leaf transition, the other two branch parameters are floor values of the conjugate quadratic boundary. They are not constant, but on a certified low smaller-product spine their displacement has the precise scale needed by the \(4/15\) charge.

Assume a left smaller-product spine, so \(p\le q\), and write
\[
D=p+q+K,\qquad K^2=4pq+1.
\]
Assume
\[
p\le C_pN^{1/5},\qquad D\le C_DN^{1/3},
\qquad n_0,n_1\in[N/2,2N],
\]
and
\[
0\le\Delta n=n_1-n_0
\le C_\Delta N^{2/5}(\log N)^2.
\]
Let
\[
u(n)=\operatorname{isqrt}\!\left(4pn+\left\lfloor\frac nD\right\rfloor\right),
\]
and assume the split stability already proved in §2.9.1:
\[
u(n_1)-u(n_0)\le1.
\]
For \(\varepsilon\in\{0,1\}\), put
\[
Z_\varepsilon(n)=
\frac{K(u(n)+\varepsilon)
-\sqrt{(u(n)+\varepsilon)^2-4pn}}{2p}.
\]

### Lemma 2.11.1 (conjugate-boundary displacement)

For sufficiently large \(N\), uniformly in the above parameters,
\[
\boxed{\displaystyle
\left|\lfloor Z_\varepsilon(n_1)\rfloor
-\lfloor Z_\varepsilon(n_0)\rfloor\right|
\ll_{C_p,C_D,C_\Delta}
N^{1/15}(\log N)^2,
\qquad \varepsilon=0,1.
}
\tag{2.49}
\]
The transposed statement holds on a right smaller-product spine, with \(p,q\) and the two coordinates interchanged.

**Proof.** Write \(t=u(n)+\varepsilon\) and
\[
\Delta(t,n)=t^2-4pn.
\]
Since \(D\ge p\ge1\), we have \(n/D\le pn\), and hence
\[
u(n)\ll\sqrt{pn}.
\]
The integer-square-root inequalities give
\[
u(n)^2=4pn+\frac nD+O(u(n)+1),
\]
uniformly also after replacing \(u(n)\) by \(u(n)+1\). Now
\[
\frac{D(u(n)+1)}n
\ll D\sqrt{\frac p n}+\frac Dn
\ll N^{-1/15}.
\]
Therefore
\[
\Delta(t,n)=\frac nD\left(1+O(N^{-1/15})\right),
\qquad
\Delta(t,n)\ge\frac n{2D}.
\tag{2.50}
\]
In particular,
\[
\left|\frac{\partial Z}{\partial n}\right|
=\frac1{\sqrt{\Delta(t,n)}}
\ll\sqrt{\frac Dn}.
\tag{2.51}
\]

For the \(t\)-derivative,
\[
\frac{\partial Z}{\partial t}
=\frac1{2p}\left(K-\frac t{\sqrt{\Delta(t,n)}}\right).
\]
Using (2.50) and \(t^2=4pn+n/D+O(\sqrt{pn})\), expansion of the quotient gives
\[
\frac t{\sqrt{\Delta(t,n)}}
=
\sqrt{4pD+1}
+O\!\left(\frac{pD^{3/2}}{\sqrt n}
+\sqrt{\frac Dn}\right).
\]
Consequently
\[
\frac{\partial Z}{\partial t}
=
\frac{K-\sqrt{4pD+1}}{2p}
+O\!\left(\frac{D^{3/2}}{\sqrt n}
+\frac1p\sqrt{\frac Dn}\right).
\tag{2.52}
\]
The main term is bounded absolutely. Indeed, \(D-q=p+K\), so
\[
\frac{\sqrt{4pD+1}-K}{2p}
=
\frac{2(p+K)}{\sqrt{4pD+1}+K}
\ll1
\]
because \(p\le q\), \(K\ge2\sqrt{pq}\), and \(D\ge q\). Also \(D^{3/2}/\sqrt n=O(1)\) by \(D\le C_DN^{1/3}\). Thus
\[
\left|\frac{\partial Z}{\partial t}\right|\ll1
\tag{2.53}
\]
throughout the interpolation rectangle between the two endpoint pairs.

By split stability, \(|u(n_1)-u(n_0)|\le1\). The mean-value theorem, (2.51), and (2.53) now give
\[
\begin{aligned}
|Z_\varepsilon(n_1)-Z_\varepsilon(n_0)|
&\ll 1+\Delta n\sqrt{D/N}\\
&\ll 1+N^{2/5}(\log N)^2N^{-1/3}\\
&\ll N^{1/15}(\log N)^2.
\end{aligned}
\]
Taking floors adds at most one. The right-spine case is the same calculation after transposition. \(\square\)

### Consequence for the mismatch charge

The two conjugate branch cutoffs \(v_4,v_5\) are precisely these floor values, up to the node's integer offset, which is fixed along a paired source state. Thus their displacement is \(O(N^{1/15}\log^2N)\) on every low-spine state satisfying the certified determinant bound.

The remaining geometric statement is now sharply localized:

> **Mismatch-strip lemma still required.** At the first branch/leaf mismatch on a paired low spine, prove that the symmetric difference between the branch-side polygon-plus-child partition and the leaf-side terminal region is a union of \(O(1)\) row/column strips whose total thickness is
> \[
> O(N^{1/15}\log^2N).
> \]

If this lemma holds, each mismatch is evaluated by \(O(N^{1/15}\log^2N)\) exact row/column polynomial-moment sums, each costing \(\operatorname{polylog}N\). The number of low-spine heads is \(O(P\log(2P))\) by the existing prefix-antichain injection. Hence the total mismatch charge would be
\[
O\!\left(PN^{1/15}\operatorname{polylog}N\right)
=O(N^{4/15}\operatorname{polylog}N)
\]
at \(P=N^{1/5}\).

This is an exponent-compatible conditional charge, not yet a proof of the mismatch-strip lemma. The exact common-branch recurrence and the low-spine count are already available; the geometric comparison at the first one-sided branch/leaf state is the remaining local theorem.



## 2.10 Euclidean root coordinates and the residual \(1/3\) barrier

The weighted prefix moments also admit an exact decomposition into the repository's root Farey cones. This gives a second way to aggregate the near-resonant pairs, now by Euclidean quotient rather than by the small product defect.

Assume \(X_->4S^2\), so every pair in the band
\[
S\le s<2S,\qquad X_-\le rs\le X_+,\qquad r,s\ge1
\]
has \(r>s\). Write
\[
q=\left\lfloor\frac rs\right\rfloor,\qquad
m=r-qs,\qquad n=s-m.
\]
Then \(0\le m<s\), \(n\ge1\), and
\[
s=m+n,\qquad
r=(q+1)m+qn.
\]
Consequently
\[
\boxed{\displaystyle
rs=((q+1)m+qn)(m+n)
=q(m+n)^2+m(m+n).
}
\tag{2.48}
\]
This is exactly the root Farey product form for
\[
F_q=((q+1,1),(q,1)).
\]
The Euclidean half-open convention \(0\le m<s\) assigns each pair to a unique root quotient \(q\); the boundary \(m=0\) is retained explicitly.

The quotient range is small compared with the number of factor pairs:
\[
\boxed{\displaystyle
\max\!\left(1,\left\lfloor\frac{X_-}{4S^2}\right\rfloor-1\right)
\le q\le
\left\lfloor\frac{X_+}{S^2}\right\rfloor.
}
\tag{2.49}
\]
Thus there are \(O(X/S^2)\) root quotients. A coordinate weight becomes
\[
s^i r^j=(m+n)^i\big((q+1)m+qn\big)^j,
\tag{2.50}
\]
a polynomial of degree \(i+j\) on that root cone. The product-band and factor-window constraints become, respectively,
\[
X_-\le q(m+n)^2+m(m+n)\le X_+,
\qquad
S\le m+n<2S.
\]
This is precisely the kind of polynomially weighted root-cell band for which the existing root row/column formulas and generalized moments were designed.

There are now two natural ways to process one dyadic factor block:

- scan its \(S\) possible smaller factors \(s\), evaluating the unique possible nearby multiple \(r\);
- sweep the \(O(X/S^2)\) Euclidean root quotients \(q\), evaluating the product-band moment in each root chart.

If the per-root clipped band moment can be evaluated in \(\operatorname{polylog}N\) work, the optimistic term count is
\[
\boxed{\displaystyle
C_{\rm root}(S)
\lesssim \min\left(S,\frac{X}{S^2}\right)N^{o(1)}.
}
\tag{2.51}
\]
For the largest block \(S\asymp N^{2/5}\), the quotient sweep costs \(N^{1/5+o(1)}\), which is comfortably below \(N^{4/15}\). But the two terms balance at
\[
S=X^{1/3},\qquad C_{\rm root}(S)=X^{1/3}.
\]
Thus the quotient sweep independently recovers the classical \(1/3\) barrier: it compresses the largest-factor blocks but does not solve the critical \(S\asymp N^{1/3}\) block. At that scale the first B-process also has order-one curvature for the smallest radial frequency, so neither direct factor scanning nor quotient enumeration is enough.

The exact root-coordinate identity (2.48) is useful because it puts the weighted \(H_{i,j}\) queries inside the existing Farey recursion, and the root stability estimate controls the displacement of nearby product thresholds. But (2.51) is only a candidate term-count model: the per-root clipped band moment and its shared recursion have to be proved. In particular, the number of root quotients alone does not show that a product-band contribution in one root can be evaluated in polylogarithmic work.

**Current bottleneck after this change of coordinates.** The target is now a bulk evaluator for the critical quotient range
\[
q\asymp N^{1/3},\qquad s\asymp N^{1/3},
\]
which must aggregate the root moments across \(q\), rather than visit each quotient separately. Any claimed \(4/15\) gain has to come from this aggregation or from cancellation between the paired thresholds; it cannot come from the polynomial moment algebra alone.




## 2.11 A restricted Li-table evaluator for finite high-cone sums

There is a nontrivial improvement available if the high-cone point-kink sum can be truncated. It comes from the ratio restriction itself, not from the generic divisor-table bound.

Consider a finitely truncated shell sum
\[
\mathcal K_{q_0}(R)
=\sum_{\substack{j\ge1,\ \ell>q_0j\\j\ell\le R}}
(j\ell)^{-5/4}A(j\ell)e(2\sqrt{Nj\ell}),
\tag{2.52}
\]
where \(A\) is analytic on the block Bernstein ellipses and has polylogarithmic growth there. Factor row-wise with \(a=j\), \(b=\ell\). The Li block \(b=B+Kt\) now starts at \(B\ge q_0a+1\), instead of \(B\ge a\). Its admissibility conditions
\[
a\le B,\quad a(B+K-1)\le R,\quad 8K\le B,\quad
2^{20}NaK^{10}\le B^9
\tag{2.53}
\]
are therefore easier at the lower endpoint; the block moment table is unchanged.

More importantly, Li's fourth Taylor coefficient for the square-root phase is
\[
\alpha_4
=-\frac5{64}\sqrt{N}(aB)^{-3/2}(a/B)^2K^4.
\]
On this cone \(B\ge q_0a\), so
\[
\boxed{\displaystyle
|\alpha_4|
\ll \sqrt N\,X^{-3/2}q_0^{-2}K^4
\qquad (X\le aB<2X).
}
\tag{2.54}
\]
Thus the fourth-coordinate residue count in a shell is
\[
O\!\left(1+C_{X,q_0}K^4\right),
\qquad
C_{X,q_0}:=\min(1,\sqrt N\,X^{-3/2}q_0^{-2}),
\]
instead of \(O(1+\min(1,\sqrt N X^{-3/2})K^4)\).

For the high-boundary choice
\[
q_0\asymp N^{1/5}(\log N)^4,
\qquad X\ge q_0,
\]
we have
\[
C_{X,q_0}X^{4/7}
\le \sqrt N\,q_0^{-2}X^{-13/14}
\le \sqrt N\,q_0^{-41/14}
=N^{-3/35+o(1)}<1.
\tag{2.55}
\]
Consequently, at the natural table/query balance \(K\asymp X^{1/7}\), the restricted fourth-coordinate table is dominated by its \(K^6\) part:
\[
K^6+C_{X,q_0}K^{10}=O(X^{6/7+o(1)}).
\]
The number of row blocks in a shell is at most
\[
O\!\left(\frac{X\log(2X/q_0)}K+\sqrt X\log X\right),
\]
because \(j\le\sqrt{X/q_0}\) and the row starts at \(q_0j+1\). Taking \(K\asymp X^{1/7}\) makes the table and block terms \(X^{6/7+o(1)}\). The curvature condition (2.53) also holds at this scale: the worst product shell is \(X=q_0\), where \(N K^{10}\le q_0^9\) follows from \(q_0^{53/7}\ge N\), valid for \(q_0=N^{1/5+o(1)}\). Hence, for a finite cutoff \(R\ge q_0\),
\[
\boxed{\displaystyle
\mathcal K_{q_0}(R)
\text{ is evaluable in }R^{6/7+o(1)}
\text{ table/query work}
}
\tag{2.56}
\]
up to the standard polylogarithmic precision and shell overhead. At \(R=q_0\operatorname{polylog}N\), this is \(N^{6/35+o(1)}\), below \(N^{4/15}\).

### The truncation obstruction survives

The actual point-kink term is not finitely supported. Its coefficient is
\[
N^{3/4}(j\ell)^{-5/4}e(-2\sqrt{Nj\ell}-1/8),
\qquad \ell>q_0j.
\]
The absolute tail estimate already established in §10.16 is
\[
\sum_{\substack{j\ell>R\\\ell>q_0j}}
N^{3/4}(j\ell)^{-5/4}
\ll
N^{3/4}R^{-1/4}
\left(1+\log\frac R{q_0}\right).
\tag{2.57}
\]
At \(R=q_0\operatorname{polylog}N=N^{1/5+o(1)}\), this is \(N^{7/10+o(1)}\), not \(o(1)\). To make this *absolute* tail less than one requires \(R\ge N^{3-o(1)}\), at which point (2.56) is useless.

This is not a lower bound on the true oscillatory tail. It says exactly that the finite Li-table evaluator cannot be combined with the existing absolute tail estimate. The ratio restriction makes the finite part much cheaper, but does not by itself control the infinite point-mass tail. The smooth-density \(K_2\) term does have Gevrey suppression above \(R/q_0\gg(\log N)^4\); it is the point mass \(-N K_2(4\pi i\sqrt{Nj\ell})\) that remains.

**New conditional target.** It would suffice to prove a *bulk tail transformation* for the point-mass restricted sum beyond \(R_0=q_0(\log N)^{O(1)}\), reducing it to explicit coarea/null-axis terms plus an \(O(N^{-B})\) remainder, or to another sum with total \(N^{4/15+o(1)}\) cost. If such a transformation exists, the finite high-cone remainder is already within budget by (2.56). The required new theorem is therefore more sharply isolated: not a faster finite table, but an analytic evaluation of the infinite restricted K2 tail.

