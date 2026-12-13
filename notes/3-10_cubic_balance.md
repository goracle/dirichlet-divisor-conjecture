# 3/10 from a cubic evaluator for the middle harmonics

Parameters `H=N^η, R=N^r` (block length `K_X = X/R`), `X₀=N^x` (smallest blocked column, also the
direct-sum cutoff), `Y=N^y` (column cutoff). Three harmonic regimes:

* **low** `h ≤ (log N)^C`: the cubic phase is `O(polylog)` over a block, absorbed into the amplitude
  by polynomial approximation; weighted *quadratic* sums only. Cost `~R`.
* **middle** `(log N)^C < h ≤ H`: cubic evaluator (Hiary-type), phase `hN/(B+k)` expanded to degree 3,
  quartic remainder `hNK⁴/X⁵`.
* **high** `h > H`: Poisson in `h` with Gevrey band cutoffs; band `h≍T` costs `Y/T`; total `Y/H`.
* **small columns** `a < X₀`: exact `B₂` sum, cost `X₀`.

Costs (exponents): block queries `η + r`, direct columns `x`, high bands `y − η`, low-side forest
`2/3 − y`. Setting all `= θ` gives `θ = 1/3 − η/2`.

Cubic coefficient range at `(h,X) = (H,X₀)`: `Q₃ ≍ hN/(X R³)`, exponent `η+1−x−3r`; the evaluator
needs `Q₃ ≲ K`, i.e. `η + 1 − x − 3r ≤ x − r`. Tight at the optimum with `x = θ`, `r = θ − η`:
`1 + 3η = 4θ`, so `θ = 1/4 + 3η/4`. Equating: `η = 1/15`, `θ = 3/10`,
`r = 7/30`, `y = 11/30`.

Checks: quartic remainder exponent `η+1−x−4r = −1/6` (small); `Q₃` exponent `1/15`
(`=H`, `K_{X₀} ≍ H`); precomputation `Q₃⁴ = N^{4/15} < N^{3/10}`; block queries `HR = N^{3/10}`.
(`cubic_balance_exponents` in `CubicBalance.lean` checks the arithmetic.) A numerical LP over
`(θ,y,η)` with this cost model returns `0.2997 ≈ 3/10`; the same model with the quadratic table gives
`≈ 0.306 ≈ 11/36`.

What carries over unchanged from the quadratic 11/36 work: the whole high-frequency side (`BandPoisson`,
`BandKernel`, `BandWeight`, `DualSumBound`, `DualBandTail`) — only `H` changes (`N^{1/15}`).
What must be redone for cubic: the block factorization (`reciprocalPhase_cubic_split` is the new exact
identity), the residual-envelope Taylor estimate with the quartic remainder, and the pointwise/aggregate
ledger with `R = N^{7/30}`, `K_X = ⌊X/R⌋`. The cubic evaluator's cost bound (precomputation `~(1+Q₃)⁴`,
polylog queries, applicability to our coefficient ranges/weights/precision) is an external input that
must be checked against Hiary's Theorem 2.2; it is not proved in the repo.
