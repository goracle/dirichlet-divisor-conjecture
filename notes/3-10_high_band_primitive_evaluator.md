# High-band primitive evaluator: spectral construction plan

Status: design checkpoint with an initial source layer, not yet
build-validated. `HighBandEtaFourierCoefficients.lean` now defines the
period-2 eta periodization, proves
`c[n]=(1/2) Fs(0,0,-n/2)`, derives the explicit Gevrey coefficient decay,
and proves absolute summability. It is not imported by the FrequencyLocalized
umbrella and was added after the last user-confirmed green build. The source
baseline through `41301721` remains the last explicitly confirmed build.
This note identifies the remaining high-band numerical layer without
reopening the analytic trapezoid or factorization-machine proofs.

## 1. Target and exact reduction

The active cutoff is already represented exactly by the normalized bump
primitive:
```
P(x) = ∫ u in (-1)..x, eta u
highThetaBand(v) = P(6*v - 5) - P(3*v - 5)
```
For `v ∈ [2/3,2]`, the two endpoints lie in `[-3,1]` and `[-1,7]`.
Clamp an endpoint to `[-1,1]` before numerical evaluation. Since `eta`
vanishes outside `[-1,1]`, `P(x)=0` for `x≤-1` and `P(x)=1` for
`x≥1`; the latter uses the normalization `∫[-1,1] eta = 1`.

The existing `highThetaBand_primitiveApprox_error` and
`highBandKernelWeightFromPrimitive_error` then give the full real kernel
weight error `≤ 9*eps/2` from a uniform primitive error `eps`. The
newer `highBandKernelFixedPointTrapezoid_total_error_of_primitive`
composes this endpoint-weight certificate with fixed-point phase and
sample multiplication. This is still an adapter: the hypothesis
`primitiveApprox` must be replaced by a concrete finite evaluator.

## 2. Period-2 Fourier representation of eta

Periodize `eta` on the circle of length 2. Its Fourier coefficients, in
the convention
```
eta(x) = Σ n : ℤ, c[n] * exp(π * I * n * x),
c[n] = (1/2) * ∫[-1,1] eta(u) * exp(-π * I * n * u) du,
```
satisfy the exact identity
```
c[n] = (1/2) * Fs(0, 0, -(n : ℝ) / 2).
```
Here `fc(0,0)=eta`, and `Fs_eq_hk0` identifies the integral with the
existing oscillatory transform. Therefore `Fs_norm_le_exp` yields
```
‖c[n]‖ ≤ 2^15 * exp(-sqrt(2 * |n|)).
```
The endpoint values are zero, so the periodization is continuous; the
displayed bound also gives absolute summability and uniform convergence of
the Fourier series.

For `x ∈ [-1,1]`, integrate the finite Fourier series explicitly:
```
P_K(x) = c[0] * (x + 1)
       + Σ 0<|n|≤K, c[n] *
           (exp(π * I * n * x) - (-1)^n) / (π * I * n).
```
Since `c[0]=1/2`, the zero mode is exact. The uniform truncation error is
```
|P(x) - P_K(x)| ≤ 2 * Σ |n|>K ‖c[n]‖.
```
An integral-test bound for the right side is
`O((1+sqrt(K))*exp(-sqrt(2*K)))`. Thus `K=C*(log N)^2`, with a
sufficiently large fixed C, makes the primitive truncation error
`N^(-A)` for any selected constant A.

## 3. Recover the low Fourier coefficients from certified dyadic samples

Choose an even power of two `M_eta=2^(r+1)` with
`M_eta ≥ 4*K`, and use
```
t[j] = -1 + 2*j/M_eta = (j - 2^r) / 2^r,
0 ≤ j < M_eta.
```
These are exactly dyadic inputs. The bump evaluator's coordinate precision
`p_arg` must still be about `log N`, not merely
`r=O(log log N)`. Choose `p_arg ≥ r` and pass the rescaled integer
`U_arg[j]=(j-2^r)*2^(p_arg-r)`, so
`t[j]=U_arg[j]/2^p_arg). For `j>0`, it satisfies
`U_arg[j]^2 < 2^(2*p_arg)`; the endpoint `j=0` is handled by the exact
value `eta(-1)=0). Apply
`highBandKernelFixedPointEtaDyadic_error p_arg q U_arg[j] massInv`.
Its output is at fixed-point scale `q`, distinct from the argument
denominator precision `p_arg`.

Define the discrete coefficient
```
d_M[n] = (1/M_eta) * Σ j in range(M_eta),
           eta(t[j]) * exp(-π * I * n * t[j]).
```
Because M_eta is even, the finite geometric sum gives the exact alias
identity
```
d_M[n] = Σ ell : ℤ, c[n + ell*M_eta].
```
For `|n|≤K≤M_eta/4`, every noncentral alias obeys
`|n+ell*M_eta| ≥ (3/4)*|ell|*M_eta`. The coefficient decay above
therefore bounds the DFT alias error by
```
|d_M[n] - c[n]| ≤
  2^16 * Σ ell≥1 exp(-sqrt(3*ell*M_eta/2)),
```
which is exponentially small in `sqrt(M_eta)`, up to a reciprocal-
polynomial factor. This is again `N^(-A)` for
`M_eta=C'(log N)^2`.

A direct DFT costs `O(K*M_eta)=O(log^4 N)` sample/coefficient products.
The phases are evaluated by the existing fixed-point exponential routine;
charging `O(log N)` work per character gives the conservative
`O(log^5 N)` operation count. The normalization by `M_eta=2^(r+1)`
is an exact binary shift.

## 4. Normalization constant is a real implementation dependency

The current dyadic `eta)-sample theorem assumes a certified
`massInv ≈ bumpMass^(-1)`. The repository now has an unvalidated
standalone module, `FixedPointBumpMass.lean`, that supplies the finite
fixed-point sum and the reciprocal rounding theorem. It separates three
parameters:

- `r): grid exponent, with `M_eta=2^(r+1)` samples;
- `p_arg): dyadic argument denominator precision, about `2 log2 N);
- `q): fixed-point output scale, with `q=5*p_arg+O(log p_arg)`.

Thus the fixed-point mass sum costs only `O(M_eta)=O(log^2 N)`
bump evaluations while retaining `O(log N))-bit coordinate accuracy.
The module's `bumpMassFixed_error_of_riemann` theorem transfers sample,
summation, and multiplication rounding errors, but its hypothesis
`hRiemann` is still the analytic left-Riemann-sum estimate. The module is
not yet imported by the FrequencyLocalized umbrella, and neither it nor
the later source additions have a newer user-confirmed full build.

The new `HighBandEtaFourierCoefficients.lean` is the first formal
piece of this route: it supplies the periodized continuous function, exact
coefficient identity, explicit stretched-exponential coefficient bound,
absolute summability, and a Fourier reconstruction theorem conditional on
that summability. The remaining missing theorem is the discrete grid
character average and its zero-frequency alias estimate, followed by
connecting the periodized grid sum to `bumpMassGridFixed`.

The missing `hRiemann` estimate should come from the same period-2
Fourier series of `eta`, not from a generic Lipschitz bound. Since
`bump=bumpMass*eta), `∫[-1,1] eta=1`, and
`M_eta=2^(r+1)) is even, the exact zero-frequency grid alias identity is
```
(1/M_eta) * Σ j eta(t[j]) = Σ ell : ℤ, c[ell*M_eta],
(2/M_eta) * Σ j bump(t[j]) - bumpMass
  = 2*bumpMass * Σ ell ≠ 0, c[ell*M_eta].
```
The `ell=0` term is exact because `c[0]=1/2`. Pairing positive and
negative aliases and using `bumpMass≤2) gives the explicit bound
```
|mass_M - bumpMass| ≤ 2^18 *
  Σ ell≥1 exp(-sqrt(2*ell*M_eta)).
```
This is `N^(-A)) for `M_eta=C'(log N)^2`, and completes the analytic
input to `bumpMassFixed_error_of_riemann`. Once the resulting mass
approximation error is at most `1/8`, the reciprocal theorem uses
`bumpMass≥1/4) and rounded integer division to give error at most
`32*eps_mass + 1/(2*2^q)`.

This is the first dependency to close before using
`highBandKernelFixedPointEtaDyadic_error` as an actual algorithm rather
than an evaluator with a supplied `massInv) certificate.

## 5. Fixed-point phase and endpoint details

There are three phases to certify: the DFT characters
`exp(-π*I*n*t[j])`, the primitive endpoint characters
`exp(π*I*n*x)`, and the outer kernel oscillation
`exp(2π*I*xi*v)`.

Keep the argument of `expIwide` in its supported interval. This is easy
with exact modular reduction:

- For a dyadic `x=U/2^p`, reduce `n*U` modulo `2^(p+1)` to a
  signed residue in `[-2^p,2^p]`. This preserves
  `exp(π*I*n*x)` and leaves its angle in `[-π,π]`.
- For the DFT grid, apply the same reduction to `n*U[j]`.
- For the outer kernel phase, reduce the rational number `xi*v` modulo
  1 to `[-1/2,1/2]`; its angle is then in `[-π,π]`.

Use `FixedPointPi.piFx_error` to approximate pi and then the existing
`expIwide`/phase wrapper at output scale `q`. For a non-dyadic kernel
quadrature endpoint, round the clamped endpoint to the nearest dyadic
point with denominator `2^p_arg` first. Since `0≤eta≤4`, the exact
primitive is 4-Lipschitz, so endpoint rounding by
`2^(-p_arg-1)` costs at most `2^(1-p_arg)` in the primitive. Evaluate
the finite Fourier primitive at that same rounded point, with its phase
arithmetic error charged separately.

The product error lemma currently hard-codes a real-weight bound of
`9/4`, appropriate to `highThetaBand(v)*v^(-2)`. For the eta DFT table,
either prove the same product estimate with the bound `4`, or generalize
that helper to an arbitrary nonnegative weight bound.

## 6. Precision and global error budget

The existing pair-set transfer theorem multiplies a uniform kernel error
by
`J * |P_common| * (Y/H)`, and the green pair-budget theorem bounds this
factor by `N`. Therefore target a uniform numerical kernel error
`eps_kernel ≤ N^(-2)`; its total contribution is then at most `1/N`.

Use two precision parameters. Take the bump argument denominator
precision `p_arg ≥ 2*log2(N) + O(log log N)`, and choose the
fixed-point output scale `q = 5*p_arg + O(log p_arg)`. The bump
evaluator's condition with `k=2*p_arg`,
```
4^(2*p_arg) * (2*(q+4)+1) ≤ 2^q / 2^p_arg,
```
is then satisfied. Both parameters are `O(log N)`. The eta samples and
all DFT/primitive/phase values live at scale `q`; therefore instantiate
the outer `highBandKernelFixedPointTrapezoid_total_error_of_primitive`
with its fixed-point parameter equal to `q`. The grid denominator
`M_eta=2^r` is independent and only needs `r=O(log log N)`.
Choose the Fourier cutoff and DFT grid constants so their two stretched-
exponential tails are also below a separately allocated `N^(-A)` budget.
Use the existing sample-product, normalized-mean, and kernel-pair transfer
lemmas to add the rounding, phase, primitive, and alias errors without
introducing an M factor into a normalized mean.

## 7. Bit-time accounting and proposed Lean file order

With `K,M_eta=O(log^2 N)`, the coefficient table has
`O(log^4 N)` sample/coefficient products by a direct DFT. If each
character is evaluated independently by the current Horner exponential,
allow another `O(log N)` operations per character, giving the safe
`O(log^5 N)` fixed-point-operation bound. A recurrence for powers of a
single reduced root can lower this, but is not needed for the exponent.
Each primitive evaluation uses `O(K)` terms and `O(log N)`-bit phase
work per term; the high-band quadrature has `O(log^2 N)` nodes, again
giving a safe `O(log^5 N)` operation bound. Each fixed-point word has
`O(log N)` bits; schoolbook multiplication therefore makes the total
bit cost at most another quadratic logarithmic factor, still polylogarithmic
(e.g. `O(log^7 N)`). The complete evaluator is absorbable in the existing
`N^(3/10+o(1))` high-band arithmetic ledger. The coefficient table is
constructed once per input precision and reused across all product pairs
and dyadic bands.

Suggested implementation sequence:

1. `HighBandEtaFourierCoefficients.lean`: period-2 periodization,
   coefficient identity `c[n]=(1/2)*Fs(0,0,-n/2)`, and stretched-
   exponential coefficient bound.
2. `HighBandEtaFourierTail.lean`: explicit absolute coefficient tails
   and the exact dyadic-grid DFT alias identity/bound.
3. `HighBandEtaMassFixedPoint.lean`: compute `bumpMass` and its
   reciprocal certificate from the unnormalized dyadic bump samples.
4. `HighBandEtaFixedPointDFT.lean`: construct the fixed-point low
   coefficient table, including character and multiplication errors.
5. `HighBandEtaPrimitive.lean`: define `P_K`, prove its uniform error,
   and handle endpoint clamping/rounding.
6. `HighBandKernelFixedPointEvaluator.lean`: instantiate actual weight
   and phase tables at kernel nodes and invoke
   `highBandKernelFixedPointTrapezoid_total_error_of_primitive` and
   `highBandDyadicInteriorPairSet_fixedPointKernel_sum_error`.
7. `FixedPointBitCost.lean` and a high-band cost wrapper: count the
   DFT, primitive, phase, and product operations in bits and feed the
   result into the existing once-per-product ledger.

The high-risk proof obligations are now explicit: the period-2 Fourier
coefficient/alias formalization, construction of `bumpMass^(-1)`, and
fixed-point phase/bit-cost bookkeeping. No part of this note is being
claimed as build-validated Lean code.
