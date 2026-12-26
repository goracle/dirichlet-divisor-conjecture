# WP-B1/B2 audit: exact finite-sum and Poisson interfaces

**Status: design-only companion note, 2026-12-09.** This records the exact interfaces and edge cases visible from SmoothSBox.lean, ColumnPoisson.lean, and PoissonInterval.lean. It deliberately adds no Lean source while the newly written ThreeTen modules are awaiting their first build.

## 1. WP-B1: the frequency-regrouping identity

The useful pointwise bridge is the all-frequency identity
\[
 a\,\operatorname{oscInner}(h,r,N,a,n)
 = \frac{1}{n^2}\,gcolR(h,r,N,n,a),
 \tag{1.1}
\]
where 1 / (n : ℝ)^2 is interpreted in ℝ, exactly as in the existing definitions. It holds for every natural n, including zero.

For n ≥ 1, (1.1) is precisely oscInner_eq_gcol followed by cancellation of (n : ℝ)^2 ≠ 0:
\[
 a\bigl(n^2\operatorname{oscInner}(h,r,N,a,n)\bigr)=gcolR(h,r,N,n,a).
\]
For n = 0, both sides of (1.1) vanish because 1 / 0^2 = 0.

**Do not** try to prove gcolR h r N 0 a = 0 in the zero-frequency case. When r = 0, the definition gives gcolR h 0 N 0 a = a (the sinc factor is raised to the zeroth power). The zero is supplied by the separate outer factor 1 / 0^2. This is the only subtlety in the regrouping.

The exact target for the new OscRegroup.lean is:
\[
\begin{aligned}
\operatorname{oscTrunc}(h,r,N,Y,M)
= -\frac{1}{2\pi^2}
\sum_{n\in\operatorname{range}(M+1)}
 \frac{1}{n^2}
 \sum_{a\in Ioc(0,Y)}gcolR(h,r,N,n,a).
\end{aligned}
\tag{1.2}
\]
Here the finset variable a is natural and is coerced to ℝ at the call to gcolR.

Proof skeleton:

1. Unfold oscTrunc.
2. Push the factor (a : ℝ) through the inner finite sum with Finset.mul_sum.
3. Swap the finite sums with Finset.sum_comm.
4. Apply (1.1) pointwise in a and n.
5. Pull 1 / (n : ℝ)^2 outside the inner a-sum with Finset.mul_sum.

There is no convergence or summability argument in WP-B1: both sums are finite. The theorem should take hh : 0 < h so it can reuse the existing oscInner_eq_gcol lemma. No other positivity assumptions on r, N, or Y are needed. For each a ∈ Ioc 0 Y, derive the required ha : 0 < (a : ℝ) from membership. The zero-frequency branch itself does not use hh, but the positive-frequency branch does.

## 2. WP-B2: isolate the first column, then apply Poisson

For 1 ≤ Y, the finite-set partition is
\[
 Ioc(0,Y)=\{1\}\sqcup Ioc(1,Y),
\]
so for n ≥ 1:
\[
\sum_{a\in Ioc(0,Y)}gcol(h,r,N,n,a)
=
gcol(h,r,N,n,1)+
\sum_{a\in Ioc(1,Y)}gcol(h,r,N,n,a).
\tag{2.1}
\]
The complex-valued gcol is the right interface for Poisson; the real-valued gcolR is the right interface for the finite real sum in (1.2).

Now instantiate the existing theorem gcol_poisson hh r N hn 1 Y h1 h1Y. It gives
\[
\begin{aligned}
\operatorname{HasSum}\Bigl(
 k\mapsto 2\int_1^Y
   \operatorname{cosW}(k+1)\,t\,gcol(h,r,N,n,t),\quad
 &\sum_{a\in Ioc(1,Y)}gcol(h,r,N,n,a)\\
 &-\int_1^Y gcol(h,r,N,n,t)\,dt
 -\frac{gcol(h,r,N,n,Y)-gcol(h,r,N,n,1)}2
\Bigr).
\end{aligned}
\tag{2.2}
\]
Combining (2.1) and (2.2), the exact endpoint form is
\[
\sum_{a\in Ioc(0,Y)}gcol(h,r,N,n,a)
=
\int_1^Y gcol(h,r,N,n,t)\,dt
+\frac{gcol(h,r,N,n,1)+gcol(h,r,N,n,Y)}2
+\sum_{k\geq0}^{\!*}2\int_1^Y
 \operatorname{cosW}(k+1)\,t\,gcol(h,r,N,n,t)\,dt,
\tag{2.3}
\]
where the starred sum is represented by the HasSum in (2.2). In particular, after splitting off a = 1, the lower endpoint terms combine to the half-weight gcol(...,1)/2; they do not remain as a full gcol(...,1) plus an independent unpaired boundary term.

## 3. The first-column bound and its parameter dependency

For h > 0, n ≥ 1, and every natural spline order r, the pointwise estimate is
\[
\left|gcolR(h,r,N,n,1)\right|
\leq \left(\frac{1}{2\pi n h}\right)^r.
\tag{3.1}
\]
This follows directly from gcolR, |cos| ≤ 1, and |sin x| ≤ 1; the denominator 2πnh is positive. The estimate is valid at r = 0, where it only says |gcolR| ≤ 1.

To call the term negligible, the parameter choice matters, and there is a factor-of-two naming distinction between the analysis note and Lean. In `3-10_conditional_case.md`, `h_note = 2L/r` is the *full interval width* of the uniform law on `[-h_note/2,h_note/2]`. Lean's `unifH hLean` is uniform on `[-hLean,hLean]`, so the exact identification is `hLean = h_note/2 = L/r`. Then `boxSpline hLean r` has support radius `r*hLean = L`, as required by `ThreeTenLedger.hψ`, and its Fourier multiplier is `sinc(2π hLean ξ)^r = sinc(π h_note ξ)^r`. The pointwise bound (3.1) uses the Lean parameter `hLean`, not `h_note`. Since `hLean = N^(3/10)/r`, the base `1/(2π hLean)` tends to zero while the exponent grows like `log N`, giving super-polynomial decay. The Lean lemma should prove (3.1) independently of this asymptotic parameter substitution; the later parameter lemma should discharge the required 1/N budget.

Since the regrouped Fourier sum also carries 1/n^2, summing the first-column contribution over n ≥ 1 costs at most
\[
\left(\frac1{2\pi h_{\mathrm{Lean}}}\right)^r\sum_{n\geq1}n^{-2},
\]
so no extra factor M is needed.

## 4. Scope boundary

WP-B1 is an exact finite rearrangement. WP-B2 is an exact finite partition plus the already-proved gcol_poisson theorem. The analytic remainder is not discharged by either package: the a = 1 decay must be combined with the actual h,r choice, and the k-row series still needs the endpoint/nonstationary analysis assigned to WP-B3 and later packages.
