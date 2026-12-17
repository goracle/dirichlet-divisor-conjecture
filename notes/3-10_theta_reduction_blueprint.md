# Truncated theta reduction: blueprint for the low/mid evaluator

Status 2026-12-17. `FrequencyLocalized/TruncatedThetaReduction.lean` (awaiting first build) proves the exact
shortening identity for `thetaSum n z τ = ∑_{k<n} e(zk+τk²)`, `τ>0`, for ALL `n,m`:

    thetaSum n z τ = P(z,τ)·thetaSum m (z/(2τ)) (-1/(4τ)) + (B(m,n) − B(0,0)),
    P = e^{πi/4 − πi z²/(2τ)}/√(2τ),   B(m,n) = (i/2)·e(m/2+(n−½)(z+τ(n−½)))·K(z+(2n−1)τ−m+½).

`K(u)=h(u,−2τ)` is abstract; only two difference equations are used (double induction, no integrals):
- `MordellDiff1`: K(u)+K(u+1) = 2/√(2τ)·e(−1/8 − (u+½)²/(4τ))  (Kuznetsov Lemma 1, eq. (8)).
- `MordellDiff2`: K(u+2τ) + e(−(u+τ))K(u) = 2e(−(u+3τ/2)/2)  (eq. (9) + eq. (8) at 1/(2τ)).

Source: Kuznetsov, Math. Comp. 2015 (arXiv 1306.4081), Thm 1. Transcription checked numerically to ~1e-30.

## Next steps
1. DONE (awaiting build): `MordellKernel.lean` defines h and proves D1 (`mordellK_diff1`). Remaining: D2.
   (needs |cosh(πθy)|≥1 for integrability). D2 needs a contour shift (residue at y=θ/2) or the Fourier transform
   of sech. Tau Ceti has no Mordell/sech/contour-shift machinery (audited), so this is a greenfield piece.
2. Rigorous polylog evaluation of `h` to precision δ (Kuznetsov uses Gauss–Laguerre with no rigorous bound):
   the real gap on this route. Candidates: erfc/Faddeeva terms + trapezoid rule with analytic-strip error.
3. Recursion: normalize |z|≤½, |τ|≤¼ (`thetaSum_add_int_*`, `thetaSum_neg`), `n_{j+1}=⌊2n_j τ_j⌋`
   (`dual_length_le_half`: at most log₂ n levels); error amplification telescopes to ≤√(n₀/n_J).
   Weighted sums (k/K)^m are z-derivatives.
4. Cubic (mid band): Hiary arXiv 0711.5005 Thm 2.2 (Phase I van der Corput/Poisson, Phase II quadratic
   algorithm + FFT table). Caveat: §4 assumes c₀ ≤ K^{μ−3}/100, stricter than the theorem; here ≈4 extra halvings
   of the block (constant factor).

## Strategic fork
Kuznetsov's exact identity (clean to formalize, needs rigorous h-evaluator) vs Hiary's rigorous route (heavier).
Decision needed from the user before step 2.

## Tau Ceti map
ExponentialSum/{VanDerCorput,IteratedVanDerCorput,Interval,Quadratic}; Fourier/ZMod/{RadixTwo,BitReversal,Bluestein};
Fourier/StationaryPhase (multi-dim, ∃C); Asymptotics/Sum/EulerMaclaurin; Exp/ImaginaryTaylor; Numerics/Interval/*.


## Progress (Mordell contour)
- `MordellContour.lean` (pole subtraction via `dslope`, `Ht` differentiable on the rectangle) and `MordellContourLimit.lean` (vertical-side decay `mordellVB`, rectangle limit, `κ = θ⁻¹` from `mordellInt_add_one` at σ=1,u=-1/2, `mordellShift_of_pos`, unconditional `mordellK_diff2_of_pos`) written; awaiting build.
- Remaining for mid modes: rigorous evaluator for `h` (trapezoid + sech poles), recursion skeleton, Hiary phases.

## Status 2026-12-17 (later)
- Mordell D1/D2 now proved unconditionally (`mordellK_diff1`, `mordellK_diff2_of_pos`); build green.
- `ThetaRecursion.lean`: `thetaSum_approx_step` (kernel error eps, inner error delta -> outer error delta/sqrt(2 tau) + eps) and `telescope_error` (e_0 <= C (J eps + e_J)).
- Evaluator for h: Kuznetsov Prop. 3 (rigorous, O(ln^2(1/eps)) ops): reduce |u|<=1/2 by D1, expand 1/cosh via his eq. (29) into erfc terms H_K(+-z,tau) plus a finite sum with Euler-number coefficients, explicit tail bound. The Gauss-Laguerre variant (Sec. 3) has no rigorous bound. Alternative we control: trapezoid with analytic-strip error (poles of sech at (k+1/2) theta, so strip half-width c/2 ~ 0.35), error 2M/(e^{2 pi d/delta}-1); needs Poisson + contour-shifted Fourier decay (reuse the rectangle machinery).
- Open: pick the h-evaluator, then renormalization (|z|<=1/2 via thetaSum_add_int_left, |tau|<=1/4 via parity split + conjugation), then Hiary Phase I.

## Mordell evaluator plan (revised; no erfc library needed since sigma = 2*tau <= 1/2)

mordellInt = theta*(H(u)+H(-u)), H(u) = half-line integral (MordellSeries, done).
H(u) = 2 sum_{l<K} (-1)^l E(sigma, u+l+1/2) + (-1)^K R_K  (done, `mordellHalf_expand`).
* E(sigma,v) = int_{y>0} e^{-pi sigma y^2 - 2 pi v theta y}. For v^2 <~ sigma*L (L = ln 1/eps) use the
  ENTIRE series E = sum_n (-2 pi theta v)^n/n! * M_n(sigma), M_n = gaussMoment (closed form +
  recursion, MordellMoments). Extra working precision absorbs cancellation (cost still polylog).
* For v^2 >~ sigma*L use Watson series: expand e^{-pi sigma y^2} in Taylor, int y^j e^{-2 pi v theta y}
  = j!/(2 pi v theta)^{j+1} exactly; asymptotic, min term ~ e^{-v^2/(2 sigma)}.
* R_K: expand e^{-pi sigma y^2}/cosh(pi theta y) in Taylor (Cauchy estimate, radius < 1/2 in y),
  integrate against e^{-2 pi (u+K) theta y} exactly (Gamma = j!); Taylor tail and y>y0 tail are
  O(e^{-c K}), so K ~ L.
* Reduce |u| <= 1/2 first via MordellDiff1.
Remaining lemmas: entire series (interchange sum/integral via hasSum_integral_of_dominated_convergence),
Watson series with remainder, sech Taylor via Cauchy estimates, assembly into `KernelApprox`.
