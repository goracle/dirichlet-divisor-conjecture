# An exact finite-interval chirp expansion without a compact cutoff

**Status: proposed replacement lemma for WP-B4, 2026-12-09.** This is an elementary integration-by-parts identity in the exact Morse coordinate already defined in WindowNormalForm.lean. It avoids differentiating a window cutoff at the stationary scale. The identity is exact; the global remainder bounds and cost integration described below remain to be formalized.

## 1. The one-step identity

Let
\[
E_\lambda(v)=e^{-2\pi i\lambda v^2},\qquad
\Phi_\lambda(a,b)=\int_a^b E_\lambda(v)\,dv,\qquad
s=(4\pi i\lambda)^{-1},\quad \lambda\ne0.
\]
For a smooth function \(f\), define the divided difference
\[
q_f(v)=
\begin{cases}
(f(v)-f(0))/v,&v\ne0,\\
f'(0),&v=0.
\end{cases}
\]
Then \(f(v)=f(0)+v q_f(v)\), and
\[
E_\lambda'(v)=-4\pi i\lambda\,vE_\lambda(v).
\]
Integration by parts on any finite interval \(a\leq b\) gives the exact formula
\[
\boxed{
\int_a^b f(v)E_\lambda(v)\,dv
=f(0)\Phi_\lambda(a,b)
-s\big[q_f(v)E_\lambda(v)\big]_a^b
+s\int_a^b q_f'(v)E_\lambda(v)\,dv.
}
\tag{1.1}
\]
There is no cutoff and no appeal to stationary-phase asymptotics.

## 2. Iterating the identity

Set
\[
f_0=f,\qquad q_j=q_{f_j},\qquad f_{j+1}=q_j'.
\]
Iterating (1.1) exactly K times yields
\[
\boxed{
\begin{aligned}
\int_a^b f(v)E_\lambda(v)\,dv
={}&\Phi_\lambda(a,b)\sum_{j=0}^{K-1}s^j f_j(0)\\
&-s\sum_{j=0}^{K-1}s^j
  \big(q_j(b)E_\lambda(b)-q_j(a)E_\lambda(a)\big)\\
&+s^K\int_a^b f_K(v)E_\lambda(v)\,dv.
\end{aligned}
}
\tag{2.1}
\]
This is uniform in the positions of a and b, including an endpoint exactly at the saddle. The incomplete Fresnel factor is \(\Phi_\lambda(a,b)\); the boundary corrections are explicit q_j values at the *actual* endpoints.

The coefficients at the saddle have the standard even-derivative form
\[
\boxed{f_j(0)=\frac{f^{(2j)}(0)}{2^j j!}.}
\tag{2.2}
\]
Indeed the operator \(T f=((f-f(0))/v)'\) sends \(v^m\) to \((m-1)v^{m-2}\), so only the \(2j\)-th Taylor coefficient contributes to \(T^jf(0)\).

The remainder operator has an integral representation:
\[
Tf(v)=\int_0^1 t f''(tv)\,dt.
\]
Iterating,
\[
T^Kf(v)=
\int_{[0,1]^K}
\left(\prod_{j=1}^K t_j^{2j-1}\right)
f^{(2K)}(v t_1\cdots t_K)\,dt_1\cdots dt_K.
\tag{2.3}
\]
Consequently, on \([-V,V]\),
\[
\boxed{
\sup_{|v|\leq V}|f_K(v)|
\leq \frac1{2^K K!}
\sup_{|v|\leq V}|f^{(2K)}(v)|.
}
\tag{2.4}
\]
This is a direct route to a uniform error bound on a fixed-size v-window.

## 3. Application to the stationary row

For \(c=nN>0\), \(\nu=k>0\), put
\[
x_0=\sqrt{c/\nu},\qquad \lambda=\sqrt{c\nu},\qquad
X(v)=X(x_0,v),\qquad G(v)=A(X(v))X'(v),
\]
where \(A(t)=\operatorname{ampR}(h,r,n,t)\). The exact identity in WindowNormalForm gives
\[
F_{\rm phase}(X(v))=-2\sqrt{c\nu}-\lambda v^2.
\]
Thus, on any finite interval \(v_m\leq v\leq v_Y\) corresponding to \(m\leq t\leq Y\),
\[
\int_m^Y A(t)e(F_{\rm phase}(t))\,dt
=e(-2\sqrt{c\nu})
\int_{v_m}^{v_Y}G(v)E_\lambda(v)\,dv.
\tag{3.1}
\]
When the saddle \(x_0\) belongs to \([m,Y]\), split the t-interval at the fixed relative points
\[
t_-=\max(m,x_0/2),\qquad t_+=\min(Y,2x_0).
\]
The central interval \([t_-,t_+]\) maps into \(|v|\leq1/\sqrt2\) and contains the saddle. Apply (2.1) to this central interval. Apply J-fold Lemma A in the original t-variable to the left and right tails, when present. The incomplete Fresnel factor on the central interval retains the \(a=Y\) transition exactly, even when Y is arbitrarily close to \(x_0\); no narrow boundary band is needed for that transition.

The central formula has endpoint q_j-terms at \(t_-,t_+\). When one of these is an artificial split point \(x_0/2\) or \(2x_0\), keep it explicitly and combine it with the corresponding outer Lemma A endpoint term. Do not silently discard it. Since \(|F'|=3k\) at \(x_0/2\) and \(3k/4\) at \(2x_0\), these are regular explicit row contributions. In fact the phase has the same value at both split points:
\[
F_{\rm phase}(x_0/2)=F_{\rm phase}(2x_0)=-5\lambda/2.
\]
So their combined correction is one smooth coefficient times \(e(-5\lambda/2)\), a fixed rescaling of the same \(\sqrt{nk}\) phase handled by the block evaluator. If \(m=1\) lies inside the central interval, it is an actual endpoint in \(\Phi_\lambda,q_j\) and its contribution still receives the existing sinc-damping bound; if it lies in the left tail, it is handled by the left-tail Lemma A estimate.

For the central interval \(|v|\leq1/\sqrt2\), the true transformed amplitude has the scale
\[
|G^{(j)}(v)|\leq C_jx_0^2r^j
\]
provided the fixed-order amplitude derivative bounds from WP-B3 are proved. This follows from \(|X^{(i)}|\leq C_i x_0\), \(X'(v)\asymp x_0\), and \(|A^{(i)}(t)|\leq C_i r^i t^{1-i}\) for \(t\asymp x_0\). Using (2.4), a central-interval remainder has the scale
\[
\boxed{
E_{\rm central}\ll_K x_0^2r^{2K}\lambda^{-K}.
}
\tag{3.2}
\]
Unlike the compact-window estimate, there is no factor \(\delta^{-2K}\).

The interval \([m,Y]\) can be split at the fixed relative points \(x_0/2\) and \(2x_0\). On the two outer pieces, when present,
\[
|F_{\rm phase}'(t)|=|c/t^2-k|\geq 3k/4.
\]
There the fifth-order Lemma A estimate from WP-B3 applies with denominator \(k^5\). The internal split-point boundary corrections must be retained and matched with the q_j terms from (2.1); they are explicit terms, not discarded errors. This gives a possible decomposition into one incomplete-chirp central piece and two uniformly non-stationary outer pieces, with no narrow cutoff.

## 4. Stronger target: a global L1 bound with no artificial split points

There may be no need even for the fixed relative split in §3. Write
\[
z(v)=\rho(v)^2,\qquad
\alpha=\frac{2\pi nh}{x_0}=2\pi h\sqrt{\frac{nk}{N}}.
\]
Then the *global* transformed amplitude is
\[
G(v)=x_0^2\,g_{\alpha,r}(v),\qquad
g_{\alpha,r}(v)=z(v)z'(v)
  \left(\frac{\sin(\alpha/z(v))}{\alpha/z(v)}\right)^r.
\tag{4.1}
\]
The product-frequency cutoff is \(nk\leq M_{\rm prod}\asymp N/h^2\), so
\[
0<\alpha\leq 2\pi h\sqrt{M_{\rm prod}/N}=O(1).
\tag{4.2}
\]
This compact range for the sinc scale is the key.

The exact identities
\[
\rho'(v)=\frac{\rho(v)}{\sqrt{v^2+4}},\qquad
z'(v)=\frac{2z(v)}{\sqrt{v^2+4}},\qquad
P(v):=z(v)z'(v)=\frac{2z(v)^2}{\sqrt{v^2+4}}
\tag{4.3}
\]
give, with all fixed-order derivatives,
\[
\begin{array}{ll}
z(v)=v^2+2+O_j(v^{-2-j}),&
P(v)=2v^3+4v+O_j(v^{-1-j}),\quad v\to+\infty,\\[2mm]
z^{(j)}(v)=O_j(|v|^{-2-j}),&
P^{(j)}(v)=O_j(|v|^{-5-j}),\quad v\to-\infty.
\end{array}
\tag{4.4}
\]
Here \(O_j\) means the same estimate after any fixed number j of derivatives; these expansions follow by differentiating the convergent binomial expansions of \(\sqrt{v^2+4}\) on each tail.

Put \(S(u)=\sin(u)/u\), with its smooth value 1 at zero, and \(H(v)=S(\alpha/z(v))^r\).
**Throughout, \(r\) is a positive integer and \(r\ge m\).** On the positive tail choose
\(V_C\) so that \(0\leq\alpha/z(v)\leq1\) for \(v\geq V_C\), uniformly for
\(0\leq\alpha\leq C\). Since \(S(u)=1+u^2B(u)\) with B smooth and bounded with all fixed
derivatives on [-1,1], Leibniz and Faà di Bruno give
\[
|(H-1)^{(j)}(v)|\leq C_{j,C}\,r^{\max(1,j)}\alpha^2v^{-4-j}.
\]

**Explicit derivation, with the \(j=0\) factor of \(r\) corrected.** Write \(L(u)=\log S(u)
=u^2B_1(u)\) for \(0\le u\le1\), where \(B_1=\log(1+u^2B)/u^2\) is smooth and bounded with
all fixed derivatives on \([0,1]\) (\(S\ge S(1)=0.841>0\) there, so the logarithm is
harmless). From \(u=\alpha/z\) and \(u'/u=-z'/z=-2/\sqrt{v^2+4}\),
\[
|u^{(j)}(v)|\ll_j u(v)\,|v|^{-j},\qquad
\Big|\frac{d^j}{dv^j}L(u(v))\Big|\ll_j u(v)^2|v|^{-j}\ll_{j,C}\alpha^2v^{-4-j}.
\]
Faà di Bruno on \(H=e^{rL}\) gives \((e^{rL})^{(j)}=e^{rL}\sum_{p\le j}r^p
\sum c\prod_{i}L^{(i)}\) over compositions of \(j\) into \(p\) parts; since \(L\le0\) we
have \(e^{rL}\le1\), and a \(p\)-fold term is \(\ll r^pu^{2p}v^{-j}\le r^pu^2v^{-j}\)
because \(u\le1\). Summing over \(p\le j\) gives the display for \(j\ge1\). For
\(j=0\), \(|H-1|=|e^{rL}-1|\le r|L|\ll r\alpha^2v^{-4}\): **the exponent is
\(r^{\max(1,j)}\), not \(r^j\)** — an earlier version of this note dropped the \(r\) at
\(j=0\). Leibniz against \(P^{(m-i)}=O(v^{3-(m-i)})\) returns
\(r^{\max(1,i)}\alpha^2v^{-1-m}\le r^mv^{-1-m}\) in every term, so the conclusion (4.5)
below is unchanged.
Consequently
\[
g_{\alpha,r}(v)
=2v^3+4v+R_+(v),\qquad
|R_+^{(j)}(v)|\leq C_{j,C}r^jv^{-1-j}.
\tag{4.5}
\]
Thus for m≥4, \(g_{\alpha,r}^{(m)}=R_+^{(m)}\) and is integrable on the positive tail.

**Why the threshold is sharp.** \(\frac{d^4}{dv^4}(2v^3+4v)=0\) annihilates the polynomial
part, whereas \(g'''(v)\to12\ne0\) as \(v\to+\infty\), so \(g'''\notin L^1\): the
restriction \(m\ge4\) in (4.8) is necessary, not a convenience. Verified numerically —
\(g'''(v)=12.000095,\,12.000001,\,12.000000\) at \(v=20,60,200\) — in
[`3-10_endpoint_l1_symbol_closure.md`](3-10_endpoint_l1_symbol_closure.md) §1, together with
\(\int|g^{(m)}|\,dv/r^m\) bounded (indeed decreasing) in \(r\) at \(m=4,6,8\).

On the negative tail write \(R=|v|\) and \(u=\alpha/z(v)\). The geometry gives
\[
|u^{(j)}(v)|\leq C_j uR^{-j}\quad(j\geq1).
\tag{4.6}
\]
If \(u\leq1\), all fixed derivatives of S are bounded on [-1,1]; differentiating \(S(u)^r\) gives \(|H^{(j)}(v)|\leq C_jr^jR^{-j}\). If \(u\geq1\), then
\[
|S^{(j)}(u)|\leq C_j/u\quad(j\geq0),
\]
which follows from \(S^{(a)}(u)=\sum_i\binom ai(\sin u)^{(i)}\big(u^{-1}\big)^{(a-i)}\),
every term being \(\ll_a u^{-(a-i)-1}\ll_a u^{-1}\) for \(u\ge1\).

**The chain-rule exponent count, written out.** Expand
\(\frac{d^\ell}{du^\ell}S(u)^r=\sum_{p\le\ell}(r)_p\sum c\,S^{r-p}\prod_iS^{(j_i)}\)
over compositions \(j_1+\dots+j_p=\ell\) with \(j_i\ge1\). Using \((r)_p\le r^p\),
\(|S|\le u^{-1}\) and \(|S^{(j_i)}|\ll u^{-1}\), each term is
\(\ll r^pu^{-(r-p)}u^{-p}=r^pu^{-r}\), so
\(|\frac{d^\ell}{du^\ell}S(u)^r|\ll_\ell r^\ell u^{-r}\). Composing with \(u(v)\) by
Faà di Bruno: a term with \(\ell\) differentiated \(S\)-factors and total order \(j\)
carries \(\prod_i u^{(j_{s,i})}\), and each **differentiated** factor of order \(j_s\)
contributes \(u^{j_s-1}R^{-j_s}\) while each undifferentiated one contributes \(u^{-1}\);
multiplying, the \(u\)-exponent is \(\ell-r\) and the \(R\)-exponent is \(-j\), i.e. the
term is \(\ll r^jR^{-j}u^{\ell-r}\le C_jr^jR^{-j}\), using \(u\ge1\) and \(r\ge j\ge\ell\).
The exponent \(u^{\ell-r}\le1\) is exactly where the integrality of \(r\) and \(r\ge m\)
are used; no logarithmic derivative appears, so the zeros of \(\sin u\) are harmless. Thus in both regimes
\[
|H^{(j)}(v)|\leq C_jr^jR^{-j},\qquad
|g_{\alpha,r}^{(j)}(v)|\leq C_jr^jR^{-5-j}.
\tag{4.7}
\]
The last expression is integrable. On the remaining compact interval, z is bounded away from zero and all derivatives of S(alpha/z) are uniformly bounded for alpha in [0,C], giving the same \(C_{m,C}r^m\) control. Together, the compact and tail estimates prove the global symbol target (4.8), with an L1 constant uniform in alpha and r≥m, once the stated tail differentiations are written out.

The target global symbol lemma is therefore
\[
\boxed{
\int_{\mathbb R}|g_{\alpha,r}^{(m)}(v)|\,dv
\leq C_{m,C}r^m
\quad(m\geq4,\ r\geq m,\ 0\leq\alpha\leq C).
}
\tag{4.8}
\]
This is a proof obligation, not yet an established theorem. Its tail proof should be made quantitative in the two regimes above; the product cutoff (4.2) is essential.

This L¹ estimate can reuse the quotient API already formalized in HadamardChain.lean and HadamardL1.lean. Write
\[
H_a f(v):=\operatorname{hadQ}(a,f,v)=\int_0^1 t^a f(tv)\,dt.
\]
The existing differentiation theorem hasDerivAt_hadQ and the identity hadamard_hadQ give
\[
q_f=H_0(G'),\qquad Tf=H_1(G'').
\]
Inductively,
\[
T^K G=H_1H_3\cdots H_{2K-1}G^{(2K)}.
\tag{4.9}
\]
The existing integral_norm_hadQ_le theorem gives \(\|H_a f\|_1\leq a^{-1}\|f\|_1\) for every integer a≥1. Applying it successively yields
\[
\|T^K G\|_{L^1(\mathbb R)}
\leq \left(\prod_{j=1}^K\frac1{2j-1}\right)
 \|G^{(2K)}\|_{L^1(\mathbb R)}
\ll_K x_0^2r^{2K}.
\]
This avoids proving a new Fubini theorem in Lean; only the finite composition identity for H_a remains to be formalized.
Thus (2.1) can be applied directly to the *entire* interval \([v_m,v_Y]\), even when it does not contain zero. The remainder is bounded by
\[
\boxed{E_{\rm whole}\ll_K x_0^2r^{2K}\lambda^{-K},}\tag{4.10}
\]
and the only boundary terms are the genuine endpoints \(m,Y\). There are no artificial split points and no \(\chi\)-derivatives. This is the preferred WP-B4 target if (4.8) can be proved.



### 4.1. Possible strengthening: remove the compact bound on alpha

The condition \(0\leq\alpha\leq C\) is enough for the finite product cone, but the global symbol estimate may actually hold uniformly for every \(\alpha\geq0\). For \(\alpha\geq1\), rescale
\[
v=\sqrt{\alpha}\,y,\qquad \epsilon=\alpha^{-1}\in(0,1].
\]
Set
\[
Z_\epsilon(y)=
\left(\frac{y+\sqrt{y^2+4\epsilon}}2\right)^2,\qquad
P_\epsilon(y)=\frac{2Z_\epsilon(y)^2}{\sqrt{y^2+4\epsilon}}.
\]
The inverse-coordinate identities give the exact relation
\[
z(\sqrt{\alpha}\,y)=\alpha Z_\epsilon(y),\qquad
z(\sqrt{\alpha}y)z'(\sqrt{\alpha}y)
=\alpha^{3/2}P_\epsilon(y),
\]
and therefore
\[
g_{\alpha,r}(\sqrt{\alpha}\,y)
=\alpha^{3/2}\widetilde g_{\epsilon,r}(y),\qquad
\widetilde g_{\epsilon,r}(y)
=P_\epsilon(y)\operatorname{sinc}(1/Z_\epsilon(y))^r.
\tag{4.11}
\]
Consequently,
\[
\boxed{
\|g_{\alpha,r}^{(m)}\|_1
=\alpha^{2-m/2}\|\widetilde g_{\epsilon,r}^{(m)}\|_1.
}
\tag{4.12}
\]
Thus for every m≥4, a uniform estimate
\[
\sup_{0<\epsilon\leq1}
\|\widetilde g_{\epsilon,r}^{(m)}\|_1
\leq C_mr^m,\qquad r\geq 2m,
\tag{4.13}
\]
would prove the original symbol bound for all alpha, not merely bounded alpha. The scaling is critical at m=4 and improves for m>4.

The tails of the rescaled profile have the same uniform structure:
\[
P_\epsilon(y)=2y^3+4\epsilon y+O(\epsilon^2y^{-1})
\quad(y\to+\infty),
\]
and
\[
Z_\epsilon(y)=\epsilon^2y^{-2}(1+O(\epsilon y^{-2})),
\qquad
P_\epsilon(y)=2\epsilon^4|y|^{-5}(1+O(\epsilon y^{-2}))
\quad(y\to-\infty).
\]
So four derivatives remove the positive cubic/linear polynomial and leave an integrable \(O(r^m y^{-m-1})\) tail; the negative tail is \(O(r^m\epsilon^4|y|^{-5-m})\). On the compact region, split at \(|y|\asymp\sqrt\epsilon\): near the transition \(Z_\epsilon\asymp\epsilon\), derivatives of the phase argument cost at most \(\epsilon^{-m/2}\) from the scaled coordinate and another \(\epsilon^{-m}\) from differentiating \(1/Z_\epsilon\); the factor
\[
\operatorname{sinc}(1/Z_\epsilon)^r
=Z_\epsilon^r\sin(1/Z_\epsilon)^r
\]
absorbs the inverse powers generated by differentiating \(1/Z_\epsilon\), provided r≥2m; outside it, \(Z_\epsilon\asymp y^2\) for positive y and \(Z_\epsilon\asymp\epsilon^2/y^2\) for negative y. This gives a concrete route to (4.13), but the uniform compact-region derivative induction still needs to be written carefully; the stronger condition r≥2m is harmless for r≈C log N and fixed m.

If (4.13) is proved, the cutoff-free stationary remainder estimate extends to all k without first truncating at \(nk\leq M_{\rm prod}\). The finite product cutoff remains useful for the actual dual evaluator and for the simpler proof of the bounded-alpha lemma; this stronger estimate is not needed to claim the current \(3/10\) conditional balance.

## 5. Conditional summed exponent

Assume the global symbol lemma (4.8) holds uniformly for the stationary rows \(k\geq Qn\), so that the whole-interval remainder (4.10) applies, and the outer weights contribute the existing \(n^{-2}\). Since
\[
x_0^2=\frac{nN}{k},\qquad
\lambda=\sqrt{nNk},
\]
its total is bounded by
\[
\begin{aligned}
\sum_{n\geq1}\frac1{n^2}\sum_{Qn\leq k\leq M_{\rm prod}/n}
 x_0^2\lambda^{-K}r^{2K}
&\ll_K r^{2K}N^{1-K/2}
 \sum_{n\geq1}n^{-2}\,n^{1-K/2}
 \sum_{k\geq Qn}k^{-1-K/2}\\
&\ll_K r^{2K}N^{1-K/2}Q^{-K/2}
 \sum_{n\geq1}n^{-K-1}\\
&=O_K\!\left(r^{2K}N^{\,1-19K/30}\right),
\end{aligned}
\tag{5.1}
\]
because \(Q=N^{4/15}\). **The upper cutoff \(k\le M_{\rm prod}/n\) is required**, since (4.8)
holds only for \(0\le\alpha\le C\) and \(\alpha=2\pi h\sqrt{nk/N}\); the inner sum
\(\sum k^{-1-K/2}\) converges at its *lower* limit, so imposing it only decreases the total and
the exponent is unchanged. At K=4 this is \(N^{-23/15+o(1)}\), which clears the ledger's \(1/N\) budget. The WP-B3 outer-tail remainder with J=5 is separately \(N^{-16/15+o(1)}\).

This exponent calculation is conditional on the global L1 symbol lemma and on the explicit evaluation/accounting of the genuine endpoint q_j terms. It is not yet a proved hS bound.

## 6. Why this is preferable to a narrow compact window

The compact-window route uses \(G=(\chi A)\circ X\cdot X'\). If the cutoff width is \(\Delta=x_0\delta\), its derivatives cost \(\delta^{-j}\). At the current \(\Delta\asymp\operatorname{polylog}/\sqrt{\kappa}\), \(\lambda\delta^2\) is only polylogarithmic, so the normal-form factor \(\lambda^{-K}\) is cancelled by those cutoff derivatives.

The finite-interval identity (2.1) puts the endpoint transition into \(\Phi_\lambda(a,b)\) exactly. It has no rescaled cutoff, and its only remainder is controlled by the derivatives of the true amplitude. The main formalization targets are:

1. Prove smoothness of q_f at zero and the one-step identity (1.1).
2. Prove the K-fold identity (2.1) and coefficient formula (2.2).
3. Prove the integral representation (2.3) and bound (2.4).
4. Prove the global symbol lemma (4.8) for the true transformed amplitude, uniformly on the full product-frequency cutoff.
5. Use the existing hadQ API to express q_j and prove their smoothness; then derive the endpoint package in notes/old_notes/3-10_chirp_endpoint_accounting.md. For K=4, q_0,q_1,q_2 must be evaluated, while q_3 is below 1/N. The lower endpoint q_0,q_1,q_2 must be combined with the lower Fresnel tail before sinc damping; the upper endpoint corrections must fit the finite high-cone evaluator.
6. Prove the whole-interval remainder sum (5.1) and combine it with the J=5 non-stationary half.

This supplies a concrete candidate for a replacement of the narrow compact-window expansion. It does not make the incomplete-Fresnel remainder or the endpoint accounting automatic; those are precisely the remaining proof obligations.
