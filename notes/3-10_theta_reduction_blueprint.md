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
