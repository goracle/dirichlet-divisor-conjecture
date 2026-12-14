# Global incomplete-chirp symbol in the \(\rho\)-coordinate

**Purpose.** Give the next Lean formalisation target after the finite-interval
Hadamard recurrence. This is a change of coordinates for the global symbol
estimate in [3-10_incomplete_chirp_expansion.md], chosen so the phase geometry,
Jacobian, and two tails are rational functions of one positive variable. The
estimates below are an analytic proof blueprint; this file is not itself a Lean
proof.

## 1. Exact coordinate change

Let
\[
 \rho(v)=\frac{v+\sqrt{v^2+4}}2>0.
\]
The quadratic identity \(\rho^2-v\rho-1=0\) gives
\[
 v=\rho-\rho^{-1},\qquad
 \sqrt{v^2+4}=\rho+\rho^{-1},\qquad
 \frac{dv}{d\rho}=\frac{1+\rho^2}{\rho^2}.
\]
Equivalently,
\[
 \frac{d}{dv}=\mathcal D
 :=\frac{\rho^2}{1+\rho^2}\frac{d}{d\rho},
 \qquad dv=\frac{1+\rho^2}{\rho^2}\,d\rho.
\]

For \(z(v)=\rho(v)^2\) and \(P(v)=z(v)z'(v)\), the identities are exact:
\[
 z'=\frac{2\rho^3}{1+\rho^2},\qquad
 P=\frac{2\rho^5}{1+\rho^2}
   =2\rho^3-2\rho+\frac{2\rho}{1+\rho^2}.
\]
Thus for \(S(u)=\sin(u)/u\), with \(S(0)=1\),
\[
 g_{\alpha,r}(v)
 =P(v)S\!\left(\frac{\alpha}{z(v)}\right)^r
 =\widetilde g_{\alpha,r}(\rho(v)),
\quad
 \widetilde g_{\alpha,r}(\rho)
 =\frac{2\rho^5}{1+\rho^2}
   S\!\left(\frac{\alpha}{\rho^2}\right)^r.
\]
For every fixed \(m\),
\[
 \int_{\mathbb R}|g_{\alpha,r}^{(m)}(v)|\,dv
 =\int_0^\infty
   \left|\mathcal D^m\widetilde g_{\alpha,r}(\rho)\right|
   \frac{1+\rho^2}{\rho^2}\,d\rho.
 \tag{1}
\]
This removes square roots and turns the Morse geometry into the single first-order
operator \(\mathcal D=a(\rho)\partial_\rho\), \(a(\rho)=\rho^2/(1+\rho^2)\).

## 2. The derivative-operator coefficients

Define \(c_{m,j}\) by
\[
 \mathcal D^m f=\sum_{j=1}^{m}c_{m,j}f^{(j)},\quad
 c_{1,1}=a,\quad c_{m,0}=0,\quad
 c_{m+1,j}=a\,c'_{m,j}+a\,c_{m,j-1}.
 \tag{2}
\]
The diagonal coefficient is \(c_{m,m}=a^m\). The useful endpoint bounds, for each
fixed \(m,j\), are
\[
 |c_{m,j}(\rho)|\le C_{m,j}\rho^{m+j}
       \quad(0<\rho\le1),
 \tag{3}
\]
and, for \(j<m\),
\[
 |c_{m,j}(\rho)|\le C_{m,j}\rho^{-(m-j+2)}
       \quad(\rho\ge1),\qquad
 |c_{m,m}(\rho)|\le1.
 \tag{4}
\]
These follow inductively from the recurrence: near zero \(a=\rho^2/(1+\rho^2)\)
has a factor \(\rho^2\); at infinity \(a=1+O(\rho^{-2})\) and
\(a^{(q)}=O_q(\rho^{-q-2})\) for \(q\ge1\). More explicitly, each off-diagonal
coefficient is a finite sum of products of derivatives of \(a\), with total
differentiation order \(m-j\) and at least one differentiated factor. This yields
the decay exponent \(m-j+2\) in (4).

These coefficient bounds should be proved once in a small helper module, independent
of the sinc factor.

## 3. Sinc-power derivative bounds

Put \(u(\rho)=\alpha\rho^{-2}\) and \(H(\rho)=S(u(\rho))^r\). For fixed \(j\le m\)
and \(r\ge m\), the estimates needed near zero are
\[
 |H^{(j)}(\rho)|\le C_{j,C}r^j\rho^{-j},
 \qquad 0<\rho\le1,\quad 0\le\alpha\le C.
 \tag{5}
\]
Use a two-case proof in \(u\), not a Cauchy contour:

* If \(0\le u\le1\), all fixed derivatives of \(S\) are bounded. The chain rule
  and \(u^{(q)}=(-1)^q(q+1)!\,u\rho^{-q}\) give (5).
* If \(u\ge1\), \(|S^{(q)}(u)|\le C_q/u\), including \(q=0\). Leibniz over the
  \(r\) factors gives
  \[
    |(S^r)^{(\ell)}(u)|\le C_\ell r^\ell u^{-r}.
  \]
  Faà di Bruno contributes \(u^\ell\rho^{-j}\); since \(\ell\le j\le r\),
  \(u^{\ell-r}\le1\), again giving (5).

For the positive tail, take \(\rho\ge\max(1,\sqrt C)\), so \(u\le1\). Since
\(S(u)=1+O(u^2)\), the sharper estimates are
\[
 |H-1|\le C r\alpha^2\rho^{-4},\qquad
 |H^{(j)}|\le C_{j}r^j\alpha^2\rho^{-4-j}\quad(j\ge1).
 \tag{6}
\]
For \(j\ge1\), the factor \(u^2\) comes from \(S'(u)=O(u)\) when one
\(u\)-derivative is used, and from \(u^\ell\le u^2\) when at least two are used.
The compact interval \(1\le\rho\le\max(1,\sqrt C)\) contributes
\(O_{m,C}(r^m)\) by ordinary Leibniz and boundedness of \(S\)'s derivatives.

## 4. Integrability at both ends

Write \(P(\rho)=2\rho^5/(1+\rho^2)\). On \(0<\rho\le1\),
\[
 |P^{(i)}(\rho)|\le C_i\rho^{5-i}.
\]
Together with (5),
\[
 |(PH)^{(j)}(\rho)|\le C_{j,C}r^j\rho^{5-j}.
\]
Each term in (2), multiplied by the Jacobian in (1), is therefore
\[
 |c_{m,j}(PH)^{(j)}|\frac{1+\rho^2}{\rho^2}
 \le C_{m,C}r^m\rho^{m+3},
\]
which is integrable at zero.

At infinity use
\[
 P=2\rho^3-2\rho+\frac{2\rho}{1+\rho^2}.
\]
For \(i\le3\), \(|P^{(i)}|\le C_i\rho^{3-i}\); for \(i\ge4\),
\(|P^{(i)}|\le C_i\rho^{-1-i}\). The \(i\ge4\) estimate is precisely the
cancellation of the cubic and linear polynomial terms. By (6), for \(m\ge4\),
\[
 |(P(H-1))^{(m)}|\le C_{m,C}r^m\rho^{-1-m}.
\]
Consequently
\[
 |(PH)^{(j)}|\le
 \begin{cases}
 C_{j,C}(\rho^{3-j}+r^{\max(1,j)}\rho^{-1-j}),&j\le3,\\
 C_{j,C}r^j\rho^{-1-j},&j\ge4.
 \end{cases}
\]
For \(j<m\), (4) turns the first term in the \(j\le3\) case into
\(O(\rho^{1-m})\), integrable for \(m\ge3\); the correction and \(j\ge4\)
terms decay faster. The diagonal \(j=m\) is integrable by the preceding
\(m\)-th derivative bound. The Jacobian in (1) is \(O(1)\) at infinity.

This gives the required fixed-order estimate
\[
 \boxed{\displaystyle
 \int_{\mathbb R}|g_{\alpha,r}^{(m)}(v)|\,dv
 \le C_{m,C}r^m,\quad
 m\ge4,\ r\ge m,\ 0\le\alpha\le C.}
 \tag{7}
\]
The all-\(\alpha\) extension is treated separately in
[3-10_endpoint_pairing_all_orders.md], §§21–24. For the product-truncated rows,
\(C=2\pi\) follows from \(\alpha=2\pi h\sqrt{nk/N}\) and
\(nk\le N/h^2\).

## 5. Lean target and why order 16 is the first application

The finite-interval recurrence and abstract whole-line bound already exist:

* ThreeTen.FiniteChirp.finite_chirp_expansion;
* ThreeTen.FiniteChirpL1.finite_chirp_remainder_G_le;
* ThreeTen.FiniteChirpCoeff.chainF_coeff.

The all-orders endpoint analysis selects \(K=8\), so the only symbol derivative
needed for that remainder is \(m=2K=16\). The first useful Lean milestone should
therefore be the fixed-order theorem, rather than a general theorem over every
\(m\ge4\):
\[
 \int_{\mathbb R}
   \left|\operatorname{iteratedDeriv}\,16\,
     g_{\alpha,r}(v)\right|\,dv
 \le C\,r^{16}
 \quad(0\le\alpha\le2\pi,\ 16\le r).
\]
Then set \(G(j,v)=\operatorname{iteratedDeriv}(j,g_{\alpha,r})(v)\), cast to
\(\mathbb C\), and apply finite_chirp_remainder_G_le at \(K=8\).
The note's row sum gives
\[
 E_{\rm whole}=O(r^{16}N^{1-19(8)/30})
 =O(r^{16}N^{-61/15})
 =N^{-61/15+o(1)},
\]
so the whole-interval remainder is far below the \(1/N\) allocation.

Suggested Lean file split:

1. ThreeTen.RhoCoordinate: prove the exact \(\rho\), inverse, Jacobian, and
   \(\mathcal D\) identities using the existing WindowNormalForm.r and
   hasDerivAt_r.
2. ThreeTen.RhoDerivCoefficients: define (2) recursively and prove (3)–(4)
   at the fixed order 16. Keep this file independent of Real.sinc.
3. ThreeTen.GlobalSymbol: define \(\widetilde g\), prove the two-case
   derivative bounds for \(H\), the integrable envelope, and the \(m=16\) L1
   theorem. Only then instantiate FiniteChirpL1.

Do not replace the \(m=16\) task by a compact saddle window: the cubic tail is
exactly why the \(m=3\) L1 norm diverges, and the fourth derivative is the first
order at which the polynomial tail cancels.
