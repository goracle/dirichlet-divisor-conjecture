# Endpoint accounting for the cutoff-free chirp recurrence

**Status: exact first-endpoint identity; higher-order cost still open.** This note isolates the true endpoint terms in the divided-difference expansion from notes/old_notes/3-10_incomplete_chirp_expansion.md. The main warning is that its q_0 term is not exactly the standard first Lemma A coefficient: it has an additional central-amplitude correction, which must remain paired with the incomplete Fresnel factor.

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
times the common saddle phase \(e(-2\sqrt{ck})\).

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

For the orders needed by a K=4 expansion, the central corrections in (3.4) are explicitly
\[
\boxed{
R_0(v)=s\frac{G(0)}v,\qquad
R_1(v)=s^2\left(\frac{G''(0)}{2v}-\frac{G(0)}{v^3}\right),\qquad
R_2(v)=s^3\left(\frac{G^{(4)}(0)}{8v}
-\frac{G''(0)}{2v^3}+\frac{3G(0)}{v^5}\right).
}
\tag{3.5}
\]
Here \(-s^{j+1}q_j=B_j+R_j\). These are algebraically explicit, but they are not separate functions to evaluate near resonance: each \(R_j\) must be added to \(B_j\) before taking \(v\to0\). All pieces of the endpoint package have the same original endpoint phase \(e^{-2\pi i c/T}\) when \(T\) is an integer, since
\[
e(-2\sqrt{ck})e^{-2\pi i\lambda v_T^2}
=e^{2\pi iF_+(T)}=e^{-2\pi i c/T}.
\]
Thus the central corrections do not create a new oscillatory phase in k. Their remaining k-dependence is through \(\lambda\), \(v_T\), and \(\alpha\); the block evaluator must accept this as an additional smooth weight, with uniform analytic bounds across \(v_T=0\).

The cost target is:
* at T=Y, combine the ordinary Lemma A terms with their opposite-sign F_m partners by cotangent derivatives, and evaluate the remaining central corrections together with the incomplete Fresnel transition as a smooth endpoint weight;
* at T=1, combine all q_j corrections with the lower Fresnel tail first, then prove the resulting complete lower-endpoint package is \(N^{-A}\) for the chosen smoothing order;
* prove that the endpoint package is evaluable within the finite high-cone block cost. Smoothness alone is not a complexity bound.

Until these are proved, the global remainder exponent from the incomplete-chirp note is conditional and does not yet discharge the hS ledger field.


## 4. Use the existing Hadamard quotient API

There is no need to formalize the divided difference from scratch. In HadamardChain.lean, write
\[
H_a f(v):=\operatorname{hadQ}(a,f,v)
=\int_0^1 t^a f(tv)\,dt.
\]
The existing lemma hadamard_hadQ gives
\[
q_f=H_0(G'),\qquad Tf=H_1(G'').
\]
The differentiation theorem hasDerivAt_hadQ then gives, by induction,
\[
\boxed{
T^K G=H_1H_3\cdots H_{2K-1}\,G^{(2K)},\qquad
q_j=H_0H_2H_4\cdots H_{2j}\,G^{(2j+1)}.
}
\tag{4.1}
\]
This simultaneously proves smooth extension at v=0 and gives a clean Lean implementation using the existing Hadamard quotient definitions.

For every a≥0,
\[
\|H_a f\|_\infty\leq\frac1{a+1}\|f\|_\infty.
\]
The existing HadamardL1.lean theorem integral_norm_hadQ_le gives the L1 analogue for a≥1:
\[
\|H_a f\|_1\leq\frac1a\|f\|_1.
\]
Therefore
\[
\boxed{
\|T^K G\|_1
\leq\left(\prod_{j=1}^K\frac1{2j-1}\right)
\|G^{(2K)}\|_1,
}
\tag{4.2}
\]
which is exactly the bound used in the global incomplete-chirp remainder. Also,
\[
\|q_j^{(s)}\|_\infty
\leq
\left(\prod_{m=0}^j\frac1{s+2m+1}\right)
\|G^{(2j+1+s)}\|_\infty.
\tag{4.3}
\]
The global tail calculation gives the required sup bounds for derivative order at least 3, and the L1 bounds for order at least 4.

## 5. Which endpoint orders must actually be evaluated?

For K=4, the recurrence has endpoint indices j=0,1,2,3. For j≥1, the Hadamard representation in (4.3) and the global derivative supremum bounds give the absolute total over the high cone
\[
r^{2j+1}
\sum_{n\geq1}\frac1{n^2}
\sum_{k\geq Qn}x_0^2\lambda^{-j-1}
\ll
r^{2j+1}N^{\,11/30-19j/30}.
\tag{5.1}
\]
This estimate does **not** apply to j=0: G' grows quadratically at +∞, and q_0(v_Y) contains the corresponding large ordinary endpoint term. That ordinary B_0 piece is paired exactly with the F_m endpoint by the cotangent identity; its central correction \(R_0=sG(0)/v_Y\) must be retained with the incomplete Fresnel transition, without splitting it near v_Y=0.

For the remaining orders:
* j=1 is only \(N^{-4/15+o(1)}\), so q_1 must be evaluated;
* j=2 is only \(N^{-9/10+o(1)}\), still above the \(1/N\) budget, so q_2 must also be evaluated;
* j=3 is \(N^{-23/15+o(1)}\), so q_3 can be absorbed into the error.

The K=4 recurrence has a q_3 endpoint term, but its total is \(O(r^7N^{-23/15})\). The corresponding main coefficient \(s^3f_3(0)\Phi_\lambda(v_1,v_Y)\) is also negligible: using \(|f_3(0)|\ll x_0^2r^6\) and the uniform Fresnel bound \(|\Phi_\lambda(a,b)|\ll\lambda^{-1/2}\), its total is \(O(r^6N^{-73/60})\). Thus the evaluator only needs \(f_0(0),f_1(0),f_2(0)\) and q_0,q_1,q_2 exactly; q_3 and the K=4 integral remainder are below \(1/N\). For q_0,q_1,q_2, the ordinary Lemma A pieces B_0,B_1,B_2 pair with the F_m half by cotangent sums and their derivatives, while the central corrections are exactly R_0,R_1,R_2 from (3.5). Their combined expressions are smooth through v_Y=0 and depend on the saddle derivatives G(0), G''(0), G⁽⁴⁾(0).

At the lower endpoint T=1, do not estimate the Fresnel tail and q_j terms separately. There is an exact interpretation: write \(\Phi_\lambda(-\infty,v_1)=\int_{-\infty}^{v_1}E_\lambda(v)\,dv\). The lower-endpoint package in the finite-interval expansion is
\[
-\Phi_\lambda(-\infty,v_1)\sum_{j<K}s^jf_j(0)
+s\sum_{j<K}s^jq_j(v_1)E_\lambda(v_1).
\tag{5.2}
\]
Applying the same K-step recurrence to \((-\infty,v_1]\) shows that (5.2) equals
\[
-\int_{-\infty}^{v_1}G(v)E_\lambda(v)\,dv
+O\!\left(|s|^K\int_{-\infty}^{v_1}|f_K(v)|\,dv\right).
\tag{5.3}
\]
After multiplying by the common saddle phase and changing back to t, the integral is exactly \(-\int_0^1 A(t)e^{2\pi iF_+(t)}\,dt\). Thus it is enough to bound this *whole original lower tail* in the t-variable; all apparent central \(G(0)/v_1\), \(G''(0)/v_1\), and \(G^{(4)}(0)/v_1\) terms are already included in it.

On the product cutoff \(nk\leq C_0N/h^2\),
\[
x_0^2=\frac{nN}{k}\geq\frac{n^2h^2}{C_0},
\]
so \(k/c=x_0^{-2}\leq C_0/h^2<1/2\) for N large, where \(c=nN\). Hence for \(0<t\leq1\),
\[
F_+'(t)=\frac c{t^2}-k\geq\frac c{2t^2}.
\tag{5.4}
\]
Put \(B=2\pi nh\). Since
\[
A(t)=B^{-r}t^{r+1}\sin^r(B/t),
\]
repeated product/chain differentiation gives, for each fixed m≤J and r≥m,
\[
|A^{(m)}(t)|\leq C_m r^m B^{m-r}t^{r+1-2m}
\qquad(0<t\leq1,\ B\geq1).
\tag{5.5}
\]
Also \(D(t)=1/F_+'(t)=t^2/(c-kt^2)\) satisfies
\[
|D^{(m)}(t)|\leq C_m c^{-1}t^{2-m}
\qquad(0<t\leq1,\ k/c\leq1/2).
\tag{5.6}
\]
For the standard Lemma A chain \(q_0=A/(2\pi iF_+')\), \(q_{j+1}=-q_j'/(2\pi iF_+')\), induction from (5.5)–(5.6) gives
\[
|q_j^{(m)}(t)|
\leq C_{j,m}r^{j+m}B^{j+m-r}c^{-j-1}t^{r+3-2m}.
\tag{5.7}
\]
In particular \(q_j(t)\to0\) at t=0 for r large, and for J=5,
\[
\left|\int_0^1 A(t)e^{2\pi iF_+(t)}\,dt\right|
\leq C r^5c^{-1}B^{-r}
\sum_{j=0}^{5}\left(\frac{rB}{c}\right)^j
\ll r^5(nN)^{-1}(2\pi nh)^{-r},
\tag{5.8}
\]
because \(rB/c=2\pi rh/N=O(N^{-7/10})\) when \(h=N^{3/10}/r\). The right side is super-polynomially small uniformly for n≥1, since h grows like \(N^{3/10}/\log N\) and r is a sufficiently large constant multiple of log N. The product cone contains at most \(O(M_{\\rm prod}\log N)=N^{2/5+o(1)}\) pairs, so the estimate remains negligible after summing all rows with their (n^{-2}) weights. This proves the lower endpoint package is negligible, conditional only on the routine fixed-order derivative inductions (5.5)–(5.7), plus the already-budgeted global K=4 remainder in (5.3).



## 6. The upper Fresnel transition band and off-band cancellation

Put \(k_0=c/Y^2=nN/Y^2=Qn\) and \(u_Y=\sqrt{2\lambda}\,v_Y\). The exact Morse coordinate gives
\[
\boxed{
u_Y=\sqrt{2k_0Y}\left(\sqrt{\frac{k}{k_0}}-1\right)
=\sqrt{2Y}\,(\sqrt{k}-\sqrt{k_0}).
}
\tag{6.1}
\]
The upper main term is governed by the incomplete Gaussian cumulative
\[
\Psi(u)=\int_{-\infty}^{u}e^{-i\pi s^2}\,ds
=e^{-i\pi/4}-\Phi(u)
=\begin{cases}
\Phi(-u),&u<0,\\
e^{-i\pi/4}-\Phi(u),&u>0,
\end{cases}
\tag{6.2}
\]
where \(\Phi(w)=\int_w^\infty e^{-i\pi s^2}\,ds\) for \(w>0\). Thus \(e(-2\sqrt{ck})\Psi(u_Y)/\sqrt{2\lambda}\) is the exact transition: for \(u_Y\gg1\) it contains the complete saddle term \(e(-2\sqrt{ck})e^{-i\pi/4}/\sqrt{2\lambda}\), while for \(u_Y\ll-1\) that term is absent and the saddle-outside contribution tends to zero.

Choose a polynomial transition width
\[
U=N^{1/5}.
\]
The condition \(|u_Y|\leq U\) is equivalent to
\[
|\sqrt{k}-\sqrt{k_0}|\leq\frac{U}{\sqrt{2Y}},
\qquad
|k-k_0|\ll U\sqrt{\frac{k_0}{Y}}+\frac{U^2}{Y}.
\tag{6.3}
\]
The cone has \(k_0=Qn\) and \(n\leq\sqrt{M_{\rm prod}/Q}=N^{1/15+o(1)}\). Since \(Q/Y=N^{-1/10}\), summing (6.3) over n gives
\[
\begin{aligned}
\#\{(n,k):|u_Y|\leq U\}
&\ll N^{1/15}
+U\sqrt{Q/Y}\sum_{n\leq N^{1/15}}\sqrt n
+\frac{U^2}{Y}N^{1/15}\\
&=N^{1/4+o(1)}.
\end{aligned}
\tag{6.4}
\]
So the exact combined Fresnel-plus-q_0,\ldots,q_3 expression can be evaluated directly on the transition band in \(N^{1/4+o(1)}\) work, still below the \(N^{3/10}\) budget.

> **Operating point.** This subsection is the \(K=4\) point: four retained orders
> \(q_0,\ldots,q_3\), width \(U=N^{1/5}\), band \(N^{1/4}\). The synchronized endpoint work
> runs at \(K=8\) and carries \(j\le7\), so there the band must evaluate
> \(q_0,\ldots,q_7\) against the \(K=8\) Fresnel tail, with the \(K\)-matched width. See §23
> of `3-10_endpoint_pairing_all_orders.md` for the reconciliation and the \(K\)/band
> trade-off; \(U=N^{1/5}\) is safe but suboptimal even at \(K=4\).

Outside the band, \(w=|u_Y|\geq U\). Four integrations by parts in the Fresnel tail give
\[
\Phi(w)=e^{-i\pi w^2}
\left(\frac{1}{2\pi i w}+\frac{1}{4\pi^2w^3}
+\frac{3}{(2\pi i)^3w^5}
-\frac{15}{(2\pi i)^4w^7}\right)
+O(w^{-9}).
\tag{6.5}
\]
Equivalently, for \(v\ne0\),
\[
\Phi_\lambda(|v|)
=e^{-2\pi i\lambda v^2}
\left(\frac{s}{|v|}-\frac{s^2}{|v|^3}
+\frac{3s^3}{|v|^5}-\frac{15s^4}{|v|^7}\right)
+O\!\left(\lambda^{-1/2}|u|^{-9}\right),
\quad s=(4\pi i\lambda)^{-1}.
\tag{6.6}
\]
The sign when rewriting in signed v is supplied by the odd powers of \(v^{-1}\). Crucially, after multiplying by the common saddle phase,
\[
e(-2\sqrt{ck})\,e^{-i\pi u_Y^2}
=e^{2\pi iF_+(Y)}
=e(-c/Y),
\tag{6.7}
\]
because Y and k are integers, so every Fresnel-tail term has no k-oscillatory phase.

The inverse-power coefficients in (6.6) cancel the central corrections \(R_j\) algebraically through j=3. For each total order j, group the Fresnel-tail index m and the stationary coefficient index \(\ell\) with \(m+\ell=j\). The coefficient of \(s^{j+1}e^{-2\pi i\lambda v_Y^2}\) in the signed Fresnel tail is \(-R_j(v_Y)\), by the explicit formula (3.4). Adding the boundary coefficient \(B_j+R_j\) therefore leaves exactly the ordinary Lemma A coefficient \(B_j\). Off-band, the complete upper package is consequently:
* the complete-saddle term when \(u_Y>0\), which is the existing interior dual block contribution;
* the ordinary endpoint coefficients \(B_0,B_1,B_2,B_3\), paired with the F_m half by cotangent derivatives;
* the Fresnel-tail remainder from (6.5), plus the already-budgeted K=4 integral remainder.

The Fresnel-tail remainder sums absolutely on both sides of the transition. Put \(w=|u_Y|\). For \(k\in[k_0/2,2k_0]\),
\[
x_0^2\lambda^{-1/2}\ll N^{5/12}n^{-1/2},\qquad
\left|\frac{dk}{du_Y}\right|
=\left|\sqrt{\frac{2k_0}{Y}}+\frac{u_Y}{Y}\right|
\ll\sqrt{\frac{k_0}{Y}}+\frac{w}{Y}.
\]
Consequently, on either side of the band,
\[
\begin{aligned}
\sum_{n\geq1}\frac1{n^2}
\sum_{\substack{k_0/2\leq k\leq2k_0\\w\geq U}}
x_0^2\lambda^{-1/2}w^{-9}
&\ll
\sum_{n\geq1}\frac{N^{5/12}n^{-1/2}}{n^2}
\left(\sqrt{\frac{k_0}{Y}}U^{-8}+\frac{U^{-7}}Y\right)\\
&\ll N^{11/30}U^{-8}
=N^{-37/30}.
\end{aligned}
\tag{6.8}
\]
For the remaining left tail \(1\leq k<k_0/2\), we have \(w\gg\sqrt{Yk_0}\) and
\(x_0^2\lambda^{-1/2}=N^{3/4}n^{3/4}k^{-5/4}\leq N^{3/4}n^{3/4}\). Bounding the number of such k by \(k_0\) gives
\[
\sum_{n\geq1}\frac1{n^2}
\sum_{1\leq k<k_0/2}
x_0^2\lambda^{-1/2}w^{-9}
\ll N^{3/4}(YQ)^{-9/2}Q
\sum_{n\geq1}n^{-19/4}
\ll N^{-11/6}.
\tag{6.9}
\]
The coefficient contributions with \(\ell=1,2,3\) have the extra factor \((r^2/\lambda)^\ell\). Since \(k\geq1\) gives \(\lambda\geq\\sqrt N\), these factors are uniformly at most \(N^{-\ell/2+o(1)}\), including on the far-left tail.

For the ordinary endpoint coefficients \(B_0,\ldots,B_3\), apply the full paired cotangent-derivative HasSum first, then subtract the finitely many terms with \(|u_Y|\leq U\) that were evaluated directly by the transition formula. This prevents double-counting and does not change the \(N^{1/4+o(1)}\) work bound.

For completeness, the omitted complete-saddle coefficient \(s^3f_3(0)\) has total \(O(r^6N^{-73/60})\), and the q_3 endpoint term has total \(O(r^7N^{-23/15})\); both are below \(1/N\). The K=4 whole-interval remainder is \(O(r^8N^{-23/15})\). Hence the transition evaluator may retain q_0,q_1,q_2 (and may include q_3 for convenience), while the off-band ordinary B_0,\ldots,B_3 coefficients are evaluated by cotangent derivatives.

This makes the remaining WP-B5 task quite specific: formalize the four-term Fresnel expansion with its uniform \(O(w^{-9})\) remainder, prove the coefficient cancellation with \(R_0,\ldots,R_3\), and give a certified polylogarithmic evaluation of the combined smooth transition expression on the \(N^{1/4+o(1)}\) band. No singular \(B_j\) or \(R_j\) term is evaluated separately near \(u_Y=0\).
