# Endpoint accounting for the cutoff-free chirp recurrence

**Status: exact first-endpoint identity; higher-order cost still open.** This note isolates the true endpoint terms in the divided-difference expansion from notes/3-10_incomplete_chirp_expansion.md. The main warning is that its q_0 term is not exactly the standard first Lemma A coefficient: it has an additional central-amplitude correction, which must remain paired with the incomplete Fresnel factor.

## 1. Geometry at an integer endpoint

Fix n,k≥1, c=nN, x_0=√(c/k), λ=√(ck), and
\[
v_T=\frac{T-x_0}{\sqrt{Tx_0}},\qquad
X(v)=x_0\rho(v)^2,\qquad
A(t)=t\,\operatorname{sinc}(2\pi nh/t)^r.
\]
The exact inverse-coordinate identities give
\[
X(v_T)=T,\qquad
X'(v_T)=\frac{2T\sqrt{Tx_0}}{T+x_0},\qquad
\frac{X'(v_T)}{v_T}=\frac{2T^2x_0}{T^2-x_0^2}.
\tag{1.1}
\]
At the saddle,
\[
G(v)=A(X(v))X'(v),\qquad
G(0)=x_0^2\operatorname{sinc}(2\pi nh/x_0)^r
=x_0^2\operatorname{sinc}(\alpha)^r,
\quad \alpha=2\pi h\sqrt{nk/N}.
\tag{1.2}
\]

Let \(q_0(v)=(G(v)-G(0))/v\), with its smooth value \(G'(0)\) at v=0, and \(s=(4\pi i\lambda)^{-1}\).

## 2. Exact relation to the first Lemma A endpoint term

Since
\[
F_+(t)=-c/t-kt,\qquad F_+'(T)=c/T^2-k=-k(T^2-x_0^2)/T^2,
\]
the identities (1.1)–(1.2) give, for \(v_T\ne0\),
\[
\boxed{
-sq_0(v_T)
=\frac{A(T)}{2\pi i F_+'(T)}
+s\,\frac{G(0)}{v_T}.
}
\tag{2.1}
\]
The identity extends continuously through \(v_T=0\) only as the *combined left-hand side*: the two terms on the right individually have poles when the saddle coincides with the endpoint. Never estimate or evaluate them separately in the resonant band.

At an integer endpoint T, the oscillatory phase is independent of k:
\[
e^{2\pi iF_+(T)}
=e^{2\pi i(-c/T-kT)}
=e^{2\pi i(-c/T)}.
\tag{2.2}
\]
This is exactly the phase identity already formalized by eF_Fphase_nat. The opposite non-stationary phase F_-(t)=kt-c/t has the same endpoint phase, and its ordinary first endpoint coefficient is \(A(T)/(2\pi i(k+c/T^2))\).

Consequently, at T=Y and away from the resonant point \(x=c/Y^2\in\mathbb Z\), the *ordinary* first coefficients from the two halves pair using paired_first_endpoint:
\[
\sum_{k\ge1}\frac{A(Y)}{2\pi i}
\left(\frac1{x-k}+\frac1{x+k}\right)
=\frac{A(Y)}{2\pi i}\left(\pi\cot(\pi x)-\frac1x\right).
\tag{2.3}
\]
The additional term \(sG(0)/v_Y\) in (2.1) is not part of this cotangent identity. It belongs with the incomplete Fresnel endpoint transition; the combined expression is smooth as \(x_0\to Y\).

At T=1, the ordinary coefficient \(A(1)/(2\pi iF_+'(1))\) is super-polynomially small because
\[
A(1)=\operatorname{sinc}(2\pi nh)^r,\qquad h=L/r\asymp N^{3/10}/\log N.
\]
But the extra term \(sG(0)/v_1\) need not be small by itself: G(0) samples the multiplier at the saddle, not at t=1. It must be combined with the lower incomplete-Fresnel tail \(\Phi_\lambda(v_1,\cdot)\) before invoking the lower-endpoint damping. This is an essential cancellation/accounting obligation, not a negligible standalone term.

## 3. Higher q_j coefficients

The recurrence is
\[
f_0=G,\qquad q_j(v)=\frac{f_j(v)-f_j(0)}v,\qquad f_{j+1}=q_j'.
\tag{3.1}
\]
Every q_j is smooth at v=0. The endpoint contribution in the K-step expansion is
\[
-s\sum_{j=0}^{K-1}s^j
\bigl(q_j(v_Y)e^{-2\pi i\lambda v_Y^2}
      -q_j(v_1)e^{-2\pi i\lambda v_1^2}\bigr),
\tag{3.2}
\]
times the common saddle phase \(e^{-2\pi i\sqrt{ck}}\).

For j≥1 these are not literally the q_j functions from LemmaAData.lean: the subtraction of f_j(0) at each step inserts central Taylor-coefficient corrections. However, the correction can be written exactly. For v≠0 define
\[
L f(v)=\left(\frac{f(v)}v\right)'.
\]
Then
\[
Tf=Lf+f(0)v^{-2},\qquad
L^m(v^{-2})=(-1)^m(2m+1)!!\,v^{-2m-2}.
\]
Induction gives
\[
f_j(v)=L^jG(v)+C_j(v),\qquad
C_j(v)=\sum_{\ell=0}^{j-1}
f_\ell(0)(-1)^{j-1-\ell}(2(j-\ell)-1)!!\,v^{-2(j-\ell)}.
\tag{3.3}
\]
Therefore the actual endpoint coefficient splits as
\[
\boxed{
-s^{j+1}q_j(v)
=
\underbrace{-s^{j+1}\frac{L^jG(v)}v}_{B_j(v)}
-\;s^{j+1}\frac{C_j(v)-f_j(0)}v.
}
\tag{3.4}
\]
The first term \(B_j\) is exactly the ordinary j-th Lemma A endpoint coefficient: at j=0 it is \(-sG/v=A/(2\pi iF'_+)\), and the recurrence \(B_{j+1}=-B_j'/(2\pi iF'_v)\) is invariant under the change of variable \(t=X(v)\). Consequently all ordinary \(B_j\) terms at T=Y can be paired with their F_m partners by the cotangent-derivative sums from the WP-B3 audit. The second term in (3.4) is an explicit finite combination of central Taylor coefficients \(f_\ell(0)=G^{(2\ell)}(0)/(2^\ell\ell!)\) divided by odd powers of \(v_T\).

At \(v_T=0\), the two terms on the right of (3.4) are individually singular but their sum is the smooth left-hand side. Thus the ordinary cotangent sum and the central correction must be combined in the resonant boundary band; do not separate them there.

The cost target is:
* at T=Y, combine the ordinary Lemma A terms with their opposite-sign F_m partners by cotangent derivatives, and evaluate the remaining central corrections together with the incomplete Fresnel transition as a smooth endpoint weight;
* at T=1, combine all q_j corrections with the lower Fresnel tail first, then prove the resulting complete lower-endpoint package is \(N^{-A}\) for the chosen smoothing order;
* prove that the endpoint package is evaluable within the finite high-cone block cost. Smoothness alone is not a complexity bound.

Until these are proved, the global remainder exponent from the incomplete-chirp note is conditional and does not yet discharge the hS ledger field.
