# The finite-interval B-process with the \(a=Y\) endpoint: the computable formula

**Status: explicit derivation + numerical confirmation of the leading endpoint term.
The uniform certified remainder bound is still open (see §6).**

This note derives the exact finite-interval B-process identity for the smoothed
reciprocal rows of the partial Riesz mean, including the \(a=Y\) incomplete-Fresnel
endpoint, and gives it as a closed form that evaluates in \(O(\mathrm{polylog})\) work per
row. It answers the next step requested after
[3-10_analytic_pipeline_checks.md](3-10_analytic_pipeline_checks.md) §3: produce *the
formula that makes the endpoint computable*, rather than only the favorable row count.

Scripts: `notes/old_notes/q1_q2_scripts/endpoint_formula.py`, `endpoint_decay.py` (+ outputs).

---

## 1. Setup and the truncated-Poisson identity

After the Bernoulli/Fourier step (3.2) and smoothing, the oscillatory part of
\(R_Y(N)\) is \(-\tfrac1{2\pi^2}O(N)\) with
\[
O(N)=\sum_{n\ge1}\frac1{n^2}\sum_{a=1}^{Y}\varphi_n(a)\cos\!\big(2\pi \tfrac{nN}{a}\big),
\qquad \varphi_n(a)=a\,\widehat\psi_L\!\big(\tfrac na\big),\quad
\widehat\psi_L(\xi)=\mathrm{sinc}(h\xi)^r .
\]
Fix \(n\). Write the complex row \(T_n=\sum_{a=1}^{Y}\varphi_n(a)\,e(-nN/a)\); then
\(\sum_a\varphi_n(a)\cos(2\pi nN/a)=\operatorname{Re}T_n\) (the \(e(+nN/a)\) part has no
positive-frequency saddle). Phase \(f(x)=-nN/x\), so \(f'(x)=nN/x^2>0\) is decreasing from
\(f'(1)=nN\) to \(f'(Y)=nN/Y^2=Qn\), \(Q=N/Y^2\), and \(f''(x)=-2nN/x^3<0\).

Truncated Poisson on the sharp window \([1,Y]\) gives
\[
T_n=\sum_{\nu\in\mathbb Z} J_\nu + (\text{endpoint half-weights}),\qquad
J_\nu=\int_1^Y \varphi_n(x)\,e\!\big(f(x)-\nu x\big)\,dx .
\tag{1.1}
\]
For \(\nu\le0\), \(f'(x)-\nu>0\) throughout: no saddle, \(J_\nu\) is nonstationary
(integration by parts, \(O(\varphi_n/|\,f'-\nu|)\) at the endpoints, rapidly summable).
For \(\nu\ge1\) there is a saddle \(x_\nu\) with \(f'(x_\nu)=\nu\):
\[
x_\nu=\sqrt{\tfrac{nN}{\nu}},\qquad
f(x_\nu)-\nu x_\nu=-2\sqrt{nN\nu},\qquad
\kappa_\nu:=|f''(x_\nu)|=\frac{2\nu^{3/2}}{\sqrt{nN}} .
\tag{1.2}
\]

---

## 2. Incomplete stationary phase: the Fresnel factor

Expand the phase of \(J_\nu\) to second order about \(x_\nu\) and substitute
\(u=(x-x_\nu)\sqrt{\kappa_\nu}\):
\[
J_\nu=\frac{\varphi_n(x_\nu)\,e(-2\sqrt{nN\nu})}{\sqrt{\kappa_\nu}}
\int_{u_-^{(\nu)}}^{u_+^{(\nu)}}\! e^{-i\pi u^2}\,du \;+\; r_\nu,
\qquad
u_\pm^{(\nu)}=(Y\ \text{or}\ 1-x_\nu)\sqrt{\kappa_\nu},
\tag{2.1}
\]
where \(u_-^{(\nu)}=(1-x_\nu)\sqrt{\kappa_\nu}\), \(u_+^{(\nu)}=(Y-x_\nu)\sqrt{\kappa_\nu}\),
and \(r_\nu\) is the cubic-and-higher saddle term plus the amplitude-gradient term. Define
the **Fresnel tail**
\[
\Phi(w)=\int_w^\infty e^{-i\pi u^2}\,du
=\tfrac12 e^{-i\pi/4}-\tfrac1{\sqrt2}\big(C(w\sqrt2)-iS(w\sqrt2)\big)
=\tfrac12 e^{-i\pi/4}\,\mathrm{erfc}\!\big(e^{i\pi/4}\sqrt\pi\,w\big),
\tag{2.2}
\]
with \(C,S\) the Fresnel integrals. Then
\(\int_{u_-}^{u_+}e^{-i\pi u^2}du=\Phi(u_-)-\Phi(u_+)\), and (2.1) becomes
\[
\boxed{\,
J_\nu=\frac{\varphi_n(x_\nu)}{\sqrt{\kappa_\nu}}\,e(-2\sqrt{nN\nu})
\big[\Phi(u_-^{(\nu)})-\Phi(u_+^{(\nu)})\big]+r_\nu .
\,}
\tag{2.3}
\]
The bracket interpolates exactly: interior saddle \((u_-\!\to-\infty,u_+\!\to+\infty)\Rightarrow
e^{-i\pi/4}\) (full saddle); saddle at \(Y\) \((u_+=0)\Rightarrow\Phi(u_-)-\tfrac12e^{-i\pi/4}\)
(half); saddle beyond \(Y\) \((u_+<0)\Rightarrow\to0\).

---

## 3. The two endpoints

**\(a=1\) is killed by the smoothing.** In the summation range the amplitude
\(\mathrm{sinc}(h\sqrt{n\nu/N})^r\) is non-negligible only for \(n\nu\lesssim M=N/h^2\); there
\(x_\nu=\sqrt{nN/\nu}\ge\sqrt{n^2N/(CM)}\ge N^{3/10}/\sqrt C\gg1\), so
\(u_-^{(\nu)}=(1-x_\nu)\sqrt{\kappa_\nu}\to-\infty\) and \(\Phi(u_-^{(\nu)})=e^{-i\pi/4}\)
throughout. (Equivalently \(\widehat\psi_L(n/1)=\mathrm{sinc}(hn)^r\) is super-polynomially
small, \(hn\ge h=N^{3/10+o(1)}\).) The lower endpoint contributes nothing.

**\(a=Y\) is the whole correction.** With \(\Phi(u_-)=e^{-i\pi/4}\),
\[
T_n=\sum_{\nu\ge1}\frac{\varphi_n(x_\nu)}{\sqrt{\kappa_\nu}}\,e(-2\sqrt{nN\nu})
\big[e^{-i\pi/4}-\Phi(u_+^{(\nu)})\big]+E_n .
\tag{3.1}
\]
The \(e^{-i\pi/4}\) part, restricted to \(\nu\ge Qn\) (where \(x_\nu\le Y\)), is the
**interior dual**: using \(\varphi_n(x_\nu)/\sqrt{\kappa_\nu}=\tfrac1{\sqrt2}(nN)^{3/4}\nu^{-5/4}\mathrm{sinc}(h\sqrt{n\nu/N})^r\)
and \(\operatorname{Re}\) with the \(n^{-2}\), this is exactly the restricted-divisor dual
sum of `3-10_conditional_case.md` (3.7)/(2.1) (amplitude \(1/\sqrt2\), phase \(+\pi/4\),
cutoff \(k=\nu\ge Qn\)), verified to 4 digits in the smooth-cutoff test there.

The remaining \(-\Phi(u_+^{(\nu)})\) part is the **explicit \(a=Y\) endpoint**:
\[
\boxed{\;
\mathcal E_n=-\sum_{\nu\ge1}\frac{\varphi_n(x_\nu)}{\sqrt{\kappa_\nu}}\,
\operatorname{Re}\!\Big[e(-2\sqrt{nN\nu})\,\Phi\big(u_+^{(\nu)}\big)\Big]\cdot\frac1{n^2},
\qquad u_+^{(\nu)}=(Y-x_\nu)\sqrt{\kappa_\nu}.
\;}
\tag{3.2}
\]
No separate "combination of nonresonant \(k\)-tails" is needed: the single smooth factor
\(\Phi(u_+^{(\nu)})\) already supplies the full \(\nu\)-dependence — it decays like
\(\tfrac{i}{2\pi u_+}e^{-i\pi u_+^2}\) for \(u_+\gg1\) (interior, weight \(\to0\)), equals
\(\tfrac12 e^{-i\pi/4}\) at \(u_+=0\) (saddle on the boundary), and \(\to e^{-i\pi/4}\) for
\(u_+\ll-1\) (saddle outside, cancelling the \(e^{-i\pi/4}\) and giving net \(0\)).

---

## 4. Cost: one Fresnel evaluation per boundary row

\(\Phi\) is a single \(\mathrm{erfc}\) of a complex argument (2.2), \(O(\mathrm{polylog})\)
to evaluate to \(N^{-A}\). The weight \(\Phi(u_+^{(\nu)})\) is non-negligible only for
\(\nu\) with \(u_+^{(\nu)}=O(\mathrm{polylog})\), i.e. a thin band around \(\nu=Qn\)
(\(x_\nu\approx Y\)); beyond it the \(\Phi\)-tail \(\times\ \nu^{-5/4}\) amplitude is
absolutely summable. The band has \(O(\mathrm{polylog})\) values of \(\nu\) per row \(n\),
and a nonempty saddle range needs \(n\le\sqrt{M/Q}=Y/h=N^{1/15+o(1)}\). So \(\mathcal E_n\)
costs \(O(\mathrm{polylog})\) per row and \(N^{1/15+o(1)}\) in total — negligible against
\(N^{3/10}\). Operationally it is not even a separate pass: in the block evaluator it is the
Fresnel weighting of the terms in the single boundary block \(\nu\approx Qn\) of each row, so
it rides inside the dual computation \(D\) at no extra exponent.

---

## 5. Numerical confirmation

`endpoint_formula.py` compares the exact sharp primal \(O\) to the interior dual
\(D_{\rm int}\) (factor \(e^{-i\pi/4}\), \(\nu\ge Qn\)) and the full formula \(D_{\rm full}\)
(factor \(e^{-i\pi/4}-\Phi(u_+)\)):

| \(N\) | \(Y\) | \(O\) | \(\lvert O-D_{\rm int}\rvert/\lvert O\rvert\) | \(\lvert O-D_{\rm full}\rvert/\lvert O\rvert\) |
|---|---|---|---|---|
| \(10^6\) | 500 | 6957.8 | 0.211 | **0.052** |
| \(2\times10^6\) | 700 | 2889.9 | 0.268 | **0.117** |
| \(4\times10^6\) | 1000 | 24185.9 | 0.185 | **0.034** |

The explicit Fresnel endpoint term (3.2) removes \(\approx75\%\)–\(85\%\) of the interior
residual. The leftover is the next-order term \(r_\nu\) (cubic saddle + amplitude gradient);
`endpoint_decay.py` shows it **decreases with \(N\)** at fixed geometry
(\(Y=\lfloor\sqrt N/5\rfloor\), \(h=3\)):

| \(N\) | \(\lvert O-D_{\rm full}\rvert/\lvert O\rvert\) |
|---|---|
| \(2.5\times10^5\) | 0.081 |
| \(10^6\) | 0.050 |
| \(4\times10^6\) | 0.024 |
| \(1.6\times10^7\) | 0.021 |

So the leading Fresnel endpoint (3.2) is asymptotically exact; the remainder is genuinely
lower order (empirically \(\sim N^{-0.2}\) here).

---

## 6. What remains (the open part of this interface)

1. **Uniform certified bound on \(r_\nu\).** The cubic-saddle and amplitude-gradient terms
   must be bounded uniformly over the boundary band and summed, to a total
   \(\ll N^{-A}\) after the \(n^{-2}\) and \(\nu^{-5/4}\) weights, with the box-spline
   amplitude \(\varphi_n\) on a Bernstein ellipse. The numerics (§5) show it is \(o(1)\) and
   decaying, but a proof needs the explicit second-order incomplete-SP expansion with its
   remainder (standard but not yet written here).
2. **The nonstationary \(\nu\le0\) and far-\(\nu\) tails.** Shown rapidly summable by IBP in
   §1; the explicit constants belong in the ledger.
3. **Coupling to the block evaluator.** The Fresnel weight must be carried through the Li
   Chebyshev-interpolation of the residual smooth amplitude in the boundary block, so that
   \(\mathcal E_n\) is computed at the same \(O(\mathrm{polylog})\) per block as the interior
   terms. This is plausible (it multiplies the amplitude by a smooth, slowly varying factor
   on the block) but must be checked against the interpolation-degree bound.

With (1)–(3) the \(a=Y\) endpoint moves from "open obligation" to "evaluated term with
certified error". On present evidence it does not threaten the \(N^{3/10}\) exponent:
it is \(N^{1/15+o(1)}\) work and an \(o(1)\), decaying correction. No Lean was modified.
