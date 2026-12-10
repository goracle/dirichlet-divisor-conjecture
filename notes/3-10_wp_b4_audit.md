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

**B. Replace the compact cutoff by an exact finite-interval chirp expansion.** The new companion note `3-10_incomplete_chirp_expansion.md` gives an elementary recurrence: for
\[
E_\lambda(v)=e^{-2\pi i\lambda v^2},\qquad
q_f(v)=\frac{f(v)-f(0)}v,\qquad Tf=q_f',
\]
iterate the exact identity
\[
\int_a^b fE_\lambda
=f(0)\Phi_\lambda(a,b)-s[q_fE_\lambda]_a^b+s\int_a^b(Tf)E_\lambda,
\qquad s=(4\pi i\lambda)^{-1}.
\]
This produces all-order coefficients \(f_j(0)=f^{(2j)}(0)/(2^j j!)\), explicit endpoint terms at the actual interval endpoints, and a remainder controlled by the true amplitude's derivatives. Split the original t-row at \(x_0/2\) and \(2x_0\); on the central interval the Morse coordinate lies in \([-1/\sqrt2,1/\sqrt2]\), so the majorant is \(O_K(x_0^2r^{2K}\lambda^{-K})\), with no shrinking-cutoff derivatives. On the outer pieces \(|F'|\geq3k/4\), so the WP-B3 J=5 Lemma A bound applies. The internal split-point phases coincide at \(-5\lambda/2\), so their explicit corrections form one additional smooth \(\sqrt{nk}\)-phase amplitude for the block evaluator. The central remainder sum is conditionally \(O(r^{2K}N^{1-19K/30})\), hence K=4 would clear the \(1/N\) ledger if the transformed-amplitude derivative and endpoint-accounting lemmas are proved. This also removes the need for a narrow upper-endpoint trapezoid band for the stationary half: the incomplete Fresnel factor retains the transition at Y exactly.

This is a much more concrete alternative than the earlier generic incomplete-Fresnel idea, but it is still a proposed lemma. In particular, the split-point q_j corrections must be combined with the outer Lemma A endpoint terms rather than assumed to cancel, and the lower endpoint m=1 still needs its existing sinc-damping treatment.

## 5. Lean interface consequences

1. The first WP-B4 lemma should be the precise chainMaj-to-L1 combination bound (1.1), with the largest derivative index stated as \(2K\).
2. Add a scaled cutoff definition and prove (2.1); RowBox currently assumes an arbitrary smooth χ with plateau/support properties and contains no derivative bounds.
3. Prove the amplitude derivative estimates (2.2) through order \(2K\), then instantiate the coordinate-chain estimate (2.4).
4. Before using the current \(\Delta\asymp\operatorname{polylog}/\sqrt\kappa\) choice, resolve the loss in §3. Either re-budget the widened band and its certified quadrature, or replace the compact cutoff argument by a uniform incomplete-Fresnel remainder.
5. Do not claim that K=5 from the complete-saddle heuristic discharges the present compact-window error. In the current normal form, that conclusion does not follow.

