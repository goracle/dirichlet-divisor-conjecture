# How many stationary-phase orders the `3/10` dual needs (a gap in `hS`)

**Status: an estimate, flagging an obligation that the earlier notes leave implicit. Nothing
here changes the `N^{3/10}` exponent. It does change what "the dual sum" has to mean before
the Lean field `ThreeTenLedger.hS` can be discharged.**

## 1. The ledger asks for absolute accuracy, not relative

`ThreeTen/Ledger.lean` closes the rounding with every error source `≤ 1/N` (total
`13/N < 1/4`). The evaluator rounds `Â = 2(cS − cCorr) − Box + cMid`, so `Osc`, and with it
every dual term, has to be computed to **absolute** error `O(1/N)`.

The numerical checks so far are **relative**:
* the interior dual (3.7) matches to about 4 digits (`3-10_conditional_case.md`);
* with the explicit Fresnel endpoint the leftover is `≈ 2–5%`, decaying like `N^{-0.2}`
  (`3-10_finite_interval_bprocess.md` §5).

Those numbers confirm the leading-order structure. They do not reach `1/N`.

## 2. The gain per order

On a row `n`, the phase is `F(x) = −nN/x − νx`. At the saddle `x_ν = √(nN/ν)`:
* `κ = |F''| = 2ν^{3/2}/√(nN)`;
* `F'''/F'' ≍ 1/x`, and the amplitude `φ_n(x) = x·ψ̂(n/x)` has `φ'/φ ≍ 1/x`.

So every correction in the incomplete stationary-phase expansion (cubic and higher phase
terms, amplitude gradient) gains a factor

  `g = 1/(x_ν √κ_ν) = 1/(√2 (nN)^{1/4} ν^{1/4})`.

On the restricted cone `ν ≥ Qn` with `Q = N^{4/15}`, this gain is worst on the boundary
band `x_ν ≈ Y`, which also covers the `a = Y` endpoint:

  `g ≤ 1/(√(2n) N^{1/4 + 1/15}) = N^{-19/60}/√(2n)`.

So the gain is at least `N^{-19/60} ≈ N^{-0.317}`, uniformly over every saddle the
algorithm uses, both interior ones and the endpoint.

## 3. Size of what has to be corrected

A boundary-band term is `φ_n(x_ν)/√κ_ν · n^{-2} ≍ Y · N^{1/20} · n^{-2} = N^{5/12} n^{-2}`.
There are `O(polylog)` band terms per row and `n ≤ Y/h = N^{1/15}`, so the endpoint is
`≍ N^{5/12}` in absolute size. The interior dual has the same per-term ceiling at its
worst `ν`.

Truncating after `K` correction orders leaves `≍ N^{5/12} · N^{-19K/60}`. Making that
`≤ N^{-1}` needs `19K/60 ≥ 17/12`, i.e.

  **`K ≥ 5`**: the leading term plus five correction orders, for the interior dual
  terms as well as the Fresnel endpoint.

The decisive step is going from leading order (`K = 0`) to `K = 5`. Taking `K` larger buys
a margin. The relative error `≈ N^{-0.2}` measured at `N ≤ 1.6·10^7` is the `K = 0`
regime.

## 4. Why the exponent survives

* **Interior saddles:** the complete stationary-phase expansion has explicit coefficients,
  polynomials in derivatives of `φ_n` and `F` at `x_ν`. They multiply the dual amplitude by
  `1 + c₁g² + c₂g⁴ + …`, and only even orders survive for a complete saddle. This is a
  smooth, slowly varying factor on each Chebyshev block, so the block evaluator's cost is
  unchanged up to polylog (Li's interpolation-degree bound applies to the corrected
  amplitude).
* **Endpoint band:** the incomplete integrals `∫_{u_-}^{u_+} u^j e^{-iπu²} du` reduce, by
  parts in steps of `j − 2`, to the Fresnel tail `Φ` and elementary terms. That is
  `O(polylog)` per band term, and the band is `N^{1/15+o(1)}` work in total, as before.
* **Alternative:** compute the exact Fourier integrals `J_ν` instead of an expansion. The
  cost per term is again polylog, provided the quadrature is set up with a certified error.

## 5. What this means for the Lean side

`ThreeTenLedger.hS` should eventually be discharged by:
1. **(exact)** the Euler–Maclaurin / truncated-Poisson identity in `a`
   (`ThreeTen/EulerMaclaurin.lean`, proved) and the Fourier form of `Osc`
   (`ThreeTen/FourierB2.lean`, proved);
2. **(open)** a `K`-th order incomplete stationary-phase lemma with an explicit remainder
   `≪ g^{K+1}` times the amplitude, uniform in the endpoint position;
3. **(open)** a non-stationary integration-by-parts bound for `ν ≤ 0` and the far tails.

Item 2 is the next thing to write on paper: the statement, the remainder constant and the
uniformity in `u_±`. It is a prerequisite for a faithful Lean statement. The repo
convention allows classical inputs to be assumed, but an incomplete stationary-phase lemma
with explicit constants at this uniformity is not a citable textbook statement, so it
should be proved rather than assumed.
