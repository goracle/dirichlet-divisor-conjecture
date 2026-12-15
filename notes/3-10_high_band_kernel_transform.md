# Active high-band kernel: exact Fourier reduction

This note records the exact analytic reduction needed to finish the
FrequencyLocalized.BandWeight.highBandKernel theorem. It uses the already-proved
highThetaBand_eq_paramIntegral and the existing negative-exponent estimate
Fs_norm_le_exp2.

## 1. Exact reduction

Write
\[
\Phi(v)=\texttt{highThetaBand}(v),\qquad
\kappa(\xi)=\int_{2/3}^{2}\Phi(v)v^{-2}e^{2\pi i\xi v}\,dv.
\]
(The currently defined highBandKernel is the real part of this complex integral.)

The parameterization theorem gives, for \(v>0\),
\[
\Phi(v)=3v\int_0^1\eta(3vt+3v-5)\,dt
       =3v\int_0^1\eta(3v(1+t)-5)\,dt.
\]
Consequently
\[
\kappa(\xi)=
\int_0^1\int_{2/3}^{2}
\frac{3}{v}\eta(3v(1+t)-5)e^{2\pi i\xi v}\,dv\,dt. \tag{1}
\]
The exchange of integrals is legitimate: the integrand is continuous on the
compact rectangle \([2/3,2]\times[0,1]\). In Lean, use
MeasureTheory.intervalIntegral_intervalIntegral_swap; obtain the
IntegrableOn hypothesis from continuity on the compact rectangle.
For a globally continuous Lean witness for the factor \(3/v\), use
\(3/\max(v,2/3)\); on the rectangle this is exactly \(3/v\).

Fix \(t\in[0,1]\), put
\[
c=\frac{1}{3(1+t)},\qquad
u=3(1+t)v-5,\qquad v=c(u+5).
\]
The interval endpoints transform exactly:
\[
v=\frac23\longleftrightarrow u=2t-3,\qquad
v=2\longleftrightarrow u=1+6t.
\]
Thus the new interval is \([2t-3,1+6t]\), which contains \([-1,1]\).
Since \(\eta(u)=0\) for \(|u|\ge1\), its two outer pieces contribute zero.
The Jacobian and weight simplify as
\[
\frac{3}{v}\,dv
=\frac{3}{u+5}\,du
=\frac35(1+u/5)^{-1}\,du,
\]
and the phase factors as
\[
e^{2\pi i\xi v}
=e^{2\pi i\,5\xi/[3(1+t)]}
 e^{2\pi i(\xi/[3(1+t)])u}.
\]
Therefore the inner integral in (1) is exactly
\[
\frac35 e^{2\pi i\,5\xi/[3(1+t)]}
F_{-1,\,1/5}\!\left(\frac{\xi}{3(1+t)}\right),
\]
where
\[
F_{s,\delta}(\zeta)=
\int_{-1}^{1}\eta(u)(1+\delta u)^s e^{2\pi i\zeta u}\,du
\]
is the existing Fs definition. Taking real parts gives
\[
\boxed{\displaystyle
\kappa(\xi)=\frac35\operatorname{Re}\int_0^1
e^{2\pi i\,5\xi/[3(1+t)]}
F_{-1,\,1/5}\!\left(\frac{\xi}{3(1+t)}\right)\,dt.}
\tag{2}
\]

## 2. Quantitative decay

For \(t\in[0,1]\), \(3(1+t)\le6\), hence
\[
\left|\frac{\xi}{3(1+t)}\right|\ge\frac{|\xi|}{6}.
\]
Apply Fs_norm_le_exp2 with \(s=-1\), \(\delta=1/5\). Since the exponential
phase has norm one, (2) yields
\[
\begin{aligned}
|\kappa(\xi)|
&\le \frac35\int_0^1
\left\|F_{-1,\,1/5}\!\left(\frac{\xi}{3(1+t)}\right)\right\|\,dt\\
&\le \frac35\,2^{20}
\exp\!\left(-2\sqrt{\frac{|\xi|}{6}}\right)\\
&=\frac35\,2^{20}
\exp\!\left(-\frac{2}{\sqrt6}\sqrt{|\xi|}\right).
\end{aligned}
\]
So the spatial-tail constant in the roadmap is \(c_0=2/\sqrt6\), with no
additional loss from the \(t\)-average.

## 3. Lean proof decomposition

Keep the formalization modular.

1. Prove the compact-rectangle Fubini identity for the continuous integrand
   in (1). A max(v, 2/3) extension avoids a removable denominator issue
   outside the rectangle.
2. Prove a fixed-t affine-substitution lemma. Use
   intervalIntegral.integral_comp_mul_add with
   \(c=1/(3(1+t))\), \(d=5c\), and source endpoints
   \(2t-3,1+6t\). Normalize the endpoint equations before simplifying the
   integrand.
3. Split the transformed interval at \(-1\) and \(1\). The outer integrals
   vanish by eta_eq_zero; the middle integral is exactly Fs after
   rewriting the positive power \((1+u/5)^{-1}\).
4. Take real parts using Complex.reCLM.intervalIntegral_comp_comm, then
   prove the norm bound by intervalIntegral.norm_integral_le_integral_norm
   and Fs_norm_le_exp2.

Do not replace the t-dependent frequency by \(\xi/6\) inside the
identity: that lower bound is used only after applying the Fourier decay
estimate. The exact frequency in (2) is \(\xi/[3(1+t)]\).
