# WP-B4 audit: the compact-window cutoff consumes the stationary-phase gain

**Status: scale audit, 2026-12-09.** This checks the proposed WP-B4 majorant against the actual definitions in WindowNormalForm.lean, HadamardL1.lean, RowModel.lean, and RowBox.lean. It identifies a quantitative obstruction in the current window-width choice. No Lean source is added: the written ThreeTen modules still have no verified first build.

## 1. What chainMaj actually measures

The existing recurrence is
\[
M_0(k)=\int_{\mathbb R}\|G^{(k)}(v)\|\,dv,\qquad
M_{j+1}(k)=M_j(k+2)+M_j(1)\,\|\psi_0^{(k+2)}\|_1,
\]
where \(M_j(k)=\texttt{chainMaj}(G,j,k)\). Consequently \(M_K(0)\) is a positive finite linear combination of
\[
\int_{\mathbb R}\|G^{(j)}(v)\|\,dv,\qquad 0\leq j\leq 2K.
\]
This validates the roadmap's first step: an induction gives
\[
\texttt{chainMaj}(G,K,0)
\leq C_K\max_{0\leq j\leq2K}\int_{\mathbb R}\|G^{(j)}(v)\|\,dv,
\tag{1.1}
\]
with a constant depending only on fixed K and the Gaussian L1 derivative norms. The normal-form error is exactly
\[
E_{\rm win}\leq (4\pi\lambda)^{-K}\texttt{chainMaj}(G,K,0),
\qquad \lambda=\sqrt{c\nu}.
\tag{1.2}
\]

## 2. The transformed amplitude has an \(x_0^2\) scale

Use the actual inverse coordinate from WindowNormalForm:
\[
X(x_0,v)=x_0\,\rho(v)^2,\qquad
\rho(v)=\frac{v+\sqrt{v^2+4}}2,\qquad
X'(x_0,v)=x_0\,\frac{2\rho(v)^2}{\sqrt{v^2+4}}.
\]
In particular \(X'(x_0,0)=x_0\). Let the original amplitude be \(A(t)=\operatorname{ampR}(h,r,n,t)\), and let
\[
w(t)=\chi(t)A(t),\qquad
G(v)=w(X(x_0,v))X'(x_0,v).
\]
The amplitude has size \(A(x_0)\lesssim x_0\); hence \(G(0)\) has natural size \(x_0^2\), not \(x_0\).

More quantitatively, assume a cutoff supported in
\[
[x_0-\Delta,x_0+\Delta],\qquad \Delta=x_0\delta,\quad 0<\delta\leq\delta_0
\]
for a fixed small \(\delta_0\), with scaled derivative bounds
\[
|\chi^{(\ell)}(t)|\leq C_\ell\Delta^{-\ell}.
\tag{2.1}
\]
The B3 amplitude calculation gives, for every fixed m and r at least m,
\[
|A^{(m)}(t)|\leq C_m r^m t^{1-m}.
\tag{2.2}
\]
On this window, \(t\asymp x_0\), so Leibniz gives
\[
|w^{(m)}(t)|
\leq C_m x_0^{1-m}(r+\delta^{-1})^m.
\tag{2.3}
\]
On bounded v-intervals, every fixed derivative of X is \(O_j(x_0)\); moreover the inverse image of the x-window has v-length \(O(\delta)\). Applying Faà di Bruno to \(w\circ X\), then differentiating the extra Jacobian \(X'\), yields
\[
\boxed{
\sup_v\|G^{(j)}(v)\|
\leq C_jx_0^2(r+\delta^{-1})^j,\qquad
\int_{\mathbb R}\|G^{(j)}(v)\|\,dv
\leq C_jx_0^2\delta(r+\delta^{-1})^j.
}
\tag{2.4}
\]
The factor \(x_0^2\) is forced by the Jacobian: \(w\) has size \(x_0\) and \(X'\) has size \(x_0\). It is not removable from the current definition of windowG. If the roadmap's \(x_0\) prefactor was meant to describe the full majorant rather than just one factor inside “stuff”, that distinction needs to be made explicit.

Combining (1.1) and (2.4), for fixed K and \(r+\delta^{-1}\geq1\),
\[
\boxed{
\texttt{chainMaj}(G,K,0)
\leq C_Kx_0^2\delta(r+\delta^{-1})^{2K}.
}
\tag{2.5}
\]
Thus the concrete window error available from the present normal form is
\[
\boxed{
E_{\rm win}
\leq C_Kx_0^2\delta
\left(\frac{r+\delta^{-1}}{4\pi\lambda}\right)^K
\left(r+\delta^{-1}\right)^K
=
C_Kx_0^2\delta
\left(\frac{(r+\delta^{-1})^2}{4\pi\lambda}\right)^K.
}
\tag{2.6}
\]
Equivalently, when \(\delta^{-1}\gg r\),
\[
E_{\rm win}\ll_K x_0^2\delta\,(\lambda\delta^2)^{-K}.
\tag{2.7}
\]

## 3. The current Δ choice removes the polynomial gain

At the saddle \(x_0=\sqrt{c/\nu}\), with \(\nu=k\),
\[
\kappa=|F''(x_0)|=\frac{2k}{x_0},\qquad
\lambda=\sqrt{c k}=kx_0,\qquad
x_0\sqrt{\kappa}=\sqrt{2\lambda}.
\]
The current B5/window prescription is
\[
\Delta\asymp\frac{\operatorname{polylog}N}{\sqrt{\kappa}},
\qquad
\delta=\frac{\Delta}{x_0}
\asymp\frac{\operatorname{polylog}N}{\sqrt{2\lambda}}.
\]
Therefore
\[
\lambda\delta^2\asymp(\operatorname{polylog}N)^2.
\]
Substitution into (2.7) gives only
\[
E_{\rm win}\ll_K
x_0^2\delta\,(\operatorname{polylog}N)^{-2K},
\tag{3.1}
\]
not a factor \(N^{-19K/60}\) per stationary-phase order. The derivatives of the artificial compact cutoff cost \(\delta^{-2K}\), cancelling the \(N^{-K}\) from \(\lambda^{-K}\) at this window scale.

At the difficult upper edge, \(x_0\asymp Y=N^{11/30}\) and \(k\asymp Qn=N^{4/15}n\). Thus \(\lambda\asymp N^{19/30}n\), and
\[
x_0^2\delta\asymp N^{5/12}n^{-1/2}\operatorname{polylog}N.
\]
Even one such row is nowhere near the ledger's absolute \(1/N\) target after only a fixed polylogarithmic saving. Summing the outer \(n^{-2}\) weights does not fix this: the resulting n-series at this edge is convergent, leaving the \(N^{5/12+o(1)}\) scale. Summing over further k-rows only adds more work; it cannot restore the missing power saving.

This is a genuine gap between the complete-saddle heuristic in 3-10_stationary_phase_order.md and the compactly supported normal-form estimate actually formalized by window_normal_form. The heuristic gain \(g=1/(x_0\sqrt\kappa)\) assumes derivatives of the true amplitude, not derivatives of a cutoff whose scale is \(x_0g\).

## 4. Two possible ways to repair the scale

**A. Enlarge the compact window and pay for a wider boundary band.** If
\[
\Delta=N^\epsilon\frac{\operatorname{polylog}N}{\sqrt\kappa},
\qquad
\delta\asymp\frac{N^\epsilon\operatorname{polylog}N}{\sqrt{2\lambda}},
\]
then \(\lambda\delta^2\asymp N^{2\epsilon}\operatorname{polylog}^2N\), and (2.7) becomes a power-saving bound
\[
E_{\rm win}\ll_K x_0^2\delta\,N^{-2K\epsilon+o(1)}.
\]
At the worst upper edge this is \(N^{5/12-(2K-1)\epsilon+o(1)}\). Hence the window error alone would meet \(1/N\) if
\[
(2K-1)\epsilon\geq\frac{17}{12}.
\tag{4.1}
\]
For example, K=10 and \(\epsilon=3/40\) give exponent \(-121/120\).

The price is a wider endpoint band. Since \(k\sim Qn\), \(x_0\sim Y\), and \(|dk/dx_0|\sim2k/Y\), its row count is heuristically
\[
\sum_{n\leq N^{1/15}}
 O\!\left(1+N^{\epsilon-1/20}n^{1/2}\operatorname{polylog}N\right)
 =N^{\epsilon+1/20+o(1)}.
\tag{4.2}
\]
For K=10, \(\epsilon=3/40\), this is \(N^{1/8+o(1)}\). This count by itself is affordable. It is **not yet a complexity proof**: the present RowBand uses composite trapezoid quadrature, and Quadrature.lean says the number of samples also depends on the requested accuracy \(N^{-A}\) and the phase travel \(V\) (roughly \(N^{2\epsilon}\) here). The certified eEnd cost must be recomputed before accepting this tradeoff.

**B. Exact finite-interval chirp expansion, first with a fixed relative split.** The companion note 3-10_incomplete_chirp_expansion.md gives an elementary recurrence for \(E_\lambda(v)=e^{-2\pi i\lambda v^2}\), using \(q_f=(f-f(0))/v\), \(Tf=q_f'\). It yields all-order coefficients, explicit endpoint terms at the actual interval endpoints, and a remainder controlled by derivatives of the true amplitude. A fallback proof splits the original t-row at \(x_0/2\) and \(2x_0\); the central interval has bounded v-coordinate and the outer pieces satisfy \(|F'|\geq3k/4\), so the WP-B3 J=5 estimate applies. The central remainder sum is conditionally \(O(r^{2K}N^{1-19K/30})\), hence K=4 is enough. The artificial split-point terms must be kept, although their phases coincide at \(-5\lambda/2\).

**C. Preferred stronger target: a global L1 symbol lemma, no split points either.** The latest version of 3-10_incomplete_chirp_expansion.md observes that
\[
G(v)=x_0^2g_{\alpha,r}(v),\quad
g_{\alpha,r}(v)=z(v)z'(v)\operatorname{sinc}(\alpha/z(v))^r,\quad
z(v)=\rho(v)^2,\quad
\alpha=2\pi h\sqrt{nk/N}.
\]
On \(nk\leq M_{\rm prod}\asymp N/h^2\), \(\alpha=O(1)\). At \(+\infty\), \(zz'=2v^3+4v+O(v^{-1})\) and the sinc multiplier is \(1+O(r\alpha^2v^{-4})\), so the only nonintegrable terms are the cubic and linear polynomials; every derivative of order at least four kills them. At \(-\infty\), \(zz'=O(|v|^{-5})\); splitting according to \(\alpha/z\leq1\) or \(\geq1\) gives the target
\[
\int_{\mathbb R}|g_{\alpha,r}^{(m)}(v)|\,dv\leq C_{m,C}r^m
\quad(m\geq4,\ r\geq m,\ 0\leq\alpha\leq C).
\]
If this global symbol lemma is proved, the exact recurrence applies directly to the entire interval \([v_1,v_Y]\). Fubini and the iterated kernel representation give \(\|T^KG\|_1\ll_K x_0^2r^{2K}\); the whole-interval error is \(O_K(x_0^2r^{2K}\lambda^{-K})\), and its total over the cone is \(O_K(r^{2K}N^{1-19K/30})\). K=4 clears the \(1/N\) budget. This avoids both the compact cutoff and the artificial split points.

This is now the preferred WP-B4 direction, but the global symbol lemma is still only an analytic target. In addition, the genuine q_j boundary corrections at t=1,Y must be explicitly evaluated and their total cost charged. The lower endpoint requires the existing sinc-damping estimate; the upper endpoint remains in the incomplete Fresnel factor. Neither endpoint obligation is automatic.

## 5. Lean interface consequences

1. Reuse the existing Hadamard quotient API: write \(H_a f=\texttt{hadQ}(a,f)\). Then \(q_f=H_0G'\), \(Tf=H_1G''\), \(T^KG=H_1H_3\cdots H_{2K-1}G^{(2K)}\), and \(q_j=H_0H_2\cdots H_{2j}G^{(2j+1)}\). The finite composition identities follow from hasDerivAt_hadQ / hadamard_hadQ; the L1 factors follow from integral_norm_hadQ_le in HadamardL1.lean.
2. Important: do **not** call chain_expansion_L1 directly on this G. Its hypotheses ask for G itself to be integrable, but \(G(v)\sim2x_0^2v^3\) as \(v\to+\infty\). The finite-interval recurrence only needs \(G^{(2K)}\in L^1\), which the global symbol lemma supplies for K≥2, plus smoothness and endpoint limits of the q_j.
3. Formalize the global symbol lemma for \(g_{\alpha,r}\), uniformly over the full product cutoff, with derivative order \(m\geq4\) and spline order \(r\geq m\). Its tail calculation also supplies \(\|g^{(m)}\|_\infty\ll r^m\) for \(m\geq3\); this is what controls q_j for j≥1.
4. Use \(\|H_a f\|_1\leq a^{-1}\|f\|_1\) for odd \(a=1,3,\ldots,2K-1\) to prove
   \[
   \|T^KG\|_1\leq\left(\prod_{j=1}^K(2j-1)^{-1}\right)\|G^{(2K)}\|_1.
   \]
   Then derive the whole-interval remainder and sum it over \(k\geq Qn\), obtaining \(O(r^{2K}N^{1-19K/30})\); K=4 clears the \(1/N\) budget.
5. Endpoint obligations are now isolated in notes/old_notes/3-10_chirp_endpoint_accounting.md. For K=4, retain q_0,q_1,q_2; q_3 and the remainder are below \(1/N\). Pair the ordinary B_0,B_1,B_2 pieces with F_m by cotangent derivatives; combine the central corrections R_0,R_1,R_2 with the incomplete Fresnel factor into smooth endpoint weights.
6. The lower endpoint package is exactly the negative of the transformed \(0<t<1\) integral plus the already-budgeted K=4 remainder. On the product cutoff this t-interval is uniformly nonstationary; five Lemma A steps and the \(r\)-fold sinc damping give \(O(r^5(nN)^{-1}(2\pi nh)^{-r})\). This is super-polynomially small even after summing the polynomial number of product-cone rows.
7. The remaining WP-B5 item is a uniform analytic/bit-complexity bound for the combined upper-endpoint q_0,q_1,q_2 weights through \(v_Y=0\), charged to eBproc/eEnd. Smoothness alone is not a cost bound.
8. Keep the compact-window RowBox/RowBand implementation as a fallback until the global symbol and upper-endpoint evaluator lemmas are proved; do not delete existing files prematurely.
