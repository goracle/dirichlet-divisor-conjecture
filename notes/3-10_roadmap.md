## 2026-12-23 low-mode: polynomial table bound propagated through full Wrem

Added `mordellRemainderFullPolynomialTableWorkspaceBitBudget` and
`mordellRemainderFullRdivFullyReducedWorkspaceBitBudget_le_polynomialTable`
to `MordellRemainderTablePolynomialEnvelope.lean`.

This substitutes the concrete polynomial table envelope into the
fully-reduced complete remainder workspace. The bound explicitly carries
the factorial-reduced reciprocal-rate weight stream, the final raw
rounded Gaussian multiplication, and the outer sum-prefix width
`mordellNatBitWidth Jr`. Thus the recursive coefficient-table budget
has been removed from the complete source-derived Wrem envelope.

The result is not yet a closed polynomial in the original analytic
parameters: the H/G rational-input width and factorial/rate stream
expressions are still present as explicit sub-budgets. Next reduce those
remaining sub-budgets to the selected low-mode parameter schedule, then
simplify the resulting full expression.

**Validation:** source theorem and roadmap update are committed to
`main`; the user's green build validates the preceding concrete-table
polynomial bridge. The newly added full-Wrem theorem still needs a
targeted build and full `lake build`.

## 2026-12-23 low-mode: concrete remainder-table polynomial bridge

The full table envelope is now propagated to the actual H/G rational
coefficient-table constructor. The theorem
`mordellRemainderConcreteCoefficientTableRdivFullyReducedWorkspaceBitBudget_le_polynomial`
instantiates the polynomial table bound at the common fully reduced
H/G input width, so the concrete persistent table no longer carries the
recursive table-workspace budget.

The remaining step in this branch is to propagate this concrete table
polynomial through the factorial/rate weight stream, the final rounded
Gaussian product, and the outer accumulation in the complete Wrem
workspace. The current result is a polynomial bound for the table
contribution only, not yet for the complete remainder.

## 2026-12-23 low-mode: full coefficient-table polynomial workspace

Extended `MordellRemainderTablePolynomialEnvelope.lean` with a closed
polynomial envelope for the complete persistent coefficient-table
workspace, not just the recurrence's final entry width.

The new bound propagates the quadratic coefficient-width envelope through
the literal `GFx.mulR` raw-temporary workspace and the row's partial
`sumFx` accumulator. It retains the exact dyadic operand widths and gives
`mordellRemainderCoefficientTableFullWorkspaceBitBudget_le_polynomial`,
covering input coordinates, all retained table entries, all eleven raw
rounded-multiplication temporaries, and every row-sum prefix.

The explicit full-workspace envelope is
`mordellRemainderCoefficientTablePolynomialFullWorkspaceBitBudget`.
This closes the polynomialization of the persistent table layer. Next,
substitute this bound into the fully reduced H/G constructor envelope and
propagate it through the weighted remainder multiplication workspace.

**Validation:** source and theorem are committed to `main`; run the
targeted Lake build and full `lake build`. Compilation is not claimed
until the user's local build confirms it.

## 2026-12-23 low-mode: persistent-table polynomial envelope

Added `MordellRemainderTablePolynomialEnvelope.lean` and registered it
in `FrequencyLocalized.lean`.

The persistent coefficient-table recurrence adds
`H + mordellNatBitWidth (n+1) + 2` bits at stage (n+1).
Using `Nat.log_le_self`, the increment is at most (H+n+3).
Summing this coarse bound through cutoff (J_r) gives the explicit
quadratic envelope
`G + Jr * (H + Jr + 3)`, formalized by
`mordellRemainderCoefficientTableBitBudget_le_polynomial`.

This is deliberately a coarse polynomial bound, not yet the sharp
(J_r(H+\log J_r)) estimate. Its purpose is to replace the recursive
table-width budget by a closed expression that can be substituted into
the table's raw multiplication and row-sum workspace envelopes. Next,
propagate this polynomial envelope through the full table workspace
and then the weighted remainder workspace.

**Validation:** source and umbrella import are committed to `main`;
run the targeted Lake build and full `lake build`.
## 2026-12-23 low-mode: H-input workspace range reduction

Added `MordellRemainderHInputWorkspaceReduction.lean` and registered
it in `FrequencyLocalized.lean`.

For the literal even-cosh rational input, the numerator is
`piFx(P)^j` and the denominator is `2^(P*j) * j!`. The module
reuses the existing pi-power and factorial-prefix bounds, proves a
product-width bound for the denominator, and combines the numerator
with the exact (2^p) scale. Applying the exact rounded-division
workspace formula yields a uniform H-side rdiv envelope.

The finite maxima for the H numerator, H denominator, scaled H
numerator, and H rounded-division workspace are all bounded by explicit
width budgets. The reduced H envelope is propagated through the common
H/G input, persistent coefficient table, and complete weighted
remainder workspace. The endpoint is
`mordellRemainderFullWorkspaceBitBudget_le_rdivFullyReduced`.

Together with the prior G-input reduction, the H/G coefficient-input
layer now has no remaining finite range maxima in either rational
constructor. This is still a workspace-envelope result; the asymptotic
collapse of the resulting expressions and the full low-mode evaluator
schedule remain separate obligations.

**Validation:** source and umbrella import are committed to `main`.
Run a targeted Lake build and full `lake build`; compilation is not
claimed in this workflow.

## 2026-12-23 low-mode: Gaussian rounded-division workspace reduction

Added `MordellRemainderGRdivWorkspaceReduction.lean` and registered
it in `FrequencyLocalized.lean`.

The literal rounded-division workspace is
`max (A + 1) B + 1`, where A and B are the numerator and denominator
bit widths. The scaled-numerator reduction supplies a uniform A bound,
and the product-reduced denominator theorem supplies a uniform B bound.
The new pointwise theorem therefore bounds every Gaussian rdiv workspace
by one explicit max of those two factorized envelopes. Its finite-range
corollary removes the final `mordellRemainderNatRangeMax` from the
Gaussian coefficient-input workspace.

That reduction is propagated through the common H/G coefficient input,
the persistent coefficient table, and the complete weighted remainder
workspace. The new endpoint is
`mordellRemainderFullWorkspaceBitBudget_le_rdivReduced`. Thus the
Gaussian G-input layer now has no remaining finite range maxima for its
scaled numerator or rounded-division workspace. This is a workspace
envelope reduction, not yet the final asymptotic bound for Wrem.

**Validation:** source and umbrella import are committed to `main`.
The new module needs a targeted Lake build and full `lake build`;
compilation is not claimed in this workflow.

## 2026-12-23 low-mode: scaled Gaussian numerator workspace reduction

Added `MordellRemainderGScaledNumeratorReduction.lean` and registered
it in `FrequencyLocalized.lean`.

The G-input constructor multiplies its already factor-reduced Gaussian
numerator by (2^p) before rounded division. The new pointwise width
lemma combines the numerator envelope with the exact (p+1)-bit scale
using the signed-integer multiplication fit theorem. Its finite-maximum
corollary removes the scaled-numerator range maximum from the G-input
workspace. The smaller envelope is propagated through the common H/G
input, persistent coefficient table, and complete weighted remainder
workspace. The endpoint is
`mordellRemainderFullWorkspaceBitBudget_le_scaledNumeratorReduced`.

The rounded-division workspace range maximum is now the remaining
explicit range maximum in this G-input layer. This module does not yet
supply its uniform bound or an asymptotic estimate for the complete
remainder workspace.

**Validation:** source and umbrella import are committed to `main`.
The new module needs a targeted Lake build and full `lake build`;
compilation is not claimed in this workflow.

# Roadmap: deterministic $N^{3/10+o(1)}$ divisor-sum algorithm

> **Authoritative status (2026-12-20).** The user has confirmed a full
> repository build green through the Fourier bump-mass alias proof, normalized
> eta-sample/primitive interface, generated rational-node weights and phases,
> arbitrary-real floor-grid evaluator, once-per-product pair-ledger bridge,
> complete timed decoded-factorization machine, and machine-to-window bridge.
> `FixedPointBumpMass.lean` is imported transitively through
> `FixedPointBumpMassFourier.lean`; its older abstract Riemann-error interface
> is bypassed by the concrete Fourier-alias theorem. The post-baseline spectral source delta adds
> `HighBandEtaSpectralPrimitive.lean`, `HighBandEtaSpectralDFT.lean`,
> and `HighBandEtaSpectralFixedPoint.lean`, all imported by the umbrella.
> The user subsequently confirmed a full build green through the
> two-sided coefficient-tail sum bound, exact finite-DFT alias identity,
> dyadic eta-sample identification, fixed-point phase evaluator and
> unnormalized finite-DFT error ledger. The post-green source delta now adds
> a rounded reciprocal-M scale, a normalized fixed-point DFT coefficient,
> an explicit-parameter specialization to the eta/phase evaluators, a
> uniform noncentral-alias estimate and a direct fixed-point approximation
> theorem for each low continuous Fourier coefficient. It also adds
> `HighBandEtaSpectralPrimitiveSeries.lean`: using coefficient summability
> as a uniform majorant, this proves that the exact eta primitive is the sum
> of the interval integrals of its Fourier modes. The newest source additions
> further give closed-form antiderivatives for each Fourier mode, a uniform
> two-sided integrated-tail estimate
> (2^{17}e^{-\sqrt L}\sum_{k\ge0}(k+1)^{-2}), and an exact decomposition
> of the primitive into its symmetric finite Fourier truncation plus that
> tail. The resulting uniform finite-truncation error theorem is now present.
> The newest source delta additionally takes the real part, proves the exact
> saturated values of the anchored primitive outside [-1,1], and defines a
> support-clamped finite spectral primitive. It transfers that approximation
> to the complete high-band Poisson weight with the existing 9/2 factor.
> It also defines L=max(L₀,ceil(9(log N)^2)) and proves, at theorem level,
> uniform primitive error ≤N^(-2) and Poisson-weight error ≤(9/2)N^(-2)
> for sufficiently large N. The new
> The new
> `HighBandEtaSpectralPrimitiveFixedPoint.lean` defines the actual finite
> fixed-point primitive table: a zero mode, positive/negative
> coefficient-times-integration-factor-times-endpoint-phase terms, rational
> endpoint offsets, a coordinate-wise finite accumulator, and support
> clamping. It constructs 1/(πm) from the fixed-point Machin π table and
> `GFx.recip`, and constructs arbitrary rational endpoint phases from
> integer division plus range-reduced exponentiation. The new per-mode
> arithmetic ledger charges both rounded multiplications, coefficient
> error, reciprocal/π error, and both endpoint phase errors; exact identities
> match those products to the analytic Fourier antiderivative modes.
>
> The Bernoulli small-column evaluator now has a finite-prefix tail
bound. After the user-confirmed green build for the pointwise reciprocal-square
Fourier tail theorem, commit d418a92 adds
`highBand_reciprocal_fourier_partial_tail_small_columns_le`: summing the
pointwise 1/M Fourier-tail estimate with column weights a≤A gives an
aggregate error at most A²/M for the weighted Bernoulli small-column block.
This source addition awaits the user's next local full-build confirmation.
It closes the quantitative finite-tail step, but does not yet identify the
finite Bernoulli prefix with the higher-spline evaluator or discharge the
lens-cap obligation.

The latest high-band bit-cost refinement separates the factorial-backed
> Taylor coefficient table from the linear-width fixed-point word model.
> `highBandEtaSpectralTaylorCoefficientBitCost` charges one coefficient
> construction at its proved 5000*S^2-bit intermediate width, and
> `highBandEtaSpectralTaylorCoefficientTableBitCost_le` proves that
> constructing all q+5 coefficients once costs at most
> 1,775,000,000*Cwide*S^5 when q≤66S. This is an explicit O(S^5) setup
> charge, not an assertion that factorial intermediates fit the ordinary
> W*S word width. Commit 060cf1c adds this separation, and commit 1f3886d
> packages it with the ordinary cached-setup theorem in
> `highBandEtaSpectralSetupPlusTaylorTableBitCost_le_of_width`. The user has now confirmed a green full repository build for the Taylor-table
> split and the composed cached-setup cost theorem. The next source addition,
> commit f72c757, introduces
> `highBandEtaSpectralKernelNodeWeightOperationalWidthLedger` and its
> eventual theorem. It packages the complete per-node raw arithmetic ledger
> (including both endpoint phase tables and both complete finite-sum ledgers)
> together with the explicit W*S storage-width theorem for the upper and lower
> clamped primitive accumulators. The user has confirmed a green full build
> through this ledger. Commit 2ddacf4 adds
> `highBandEtaSpectralScheduledSetupAndQueryBitCost_le_of_width`, which
> instantiates cached setup, one-query operation counts, and the one-time
> factorial-backed Taylor table at the concrete grid-size, cutoff, outer-node,
> and precision schedules. Its bound is an O(S^7) cached-setup term plus two
> O(S^5) terms (one query and one Taylor-table construction), with
> S=⌈log₂N⌉+1 and absolute dimension constant B. The user has now confirmed a
> green full build through this scheduled cost theorem as well. Commit 9fb9f25
> adds `highBandEtaSpectralCertifiedSetupAndQueryBitCost_eventually`, a
> single eventual theorem that pairs the uniform per-node operational-width
> ledger with the scheduled setup/query/Taylor schoolbook bit-cost bound,
> instantiating W with the actual proved
> `highBandEtaSpectralWordWidthConstant`. The ordinary-width contract is
> therefore no longer a free parameter in this combined certificate. The
> raw ledger still exposes factorial-backed Taylor intermediates at their
> genuine O(S^2) width, charged separately; the next refinement is to audit
> and tighten the remaining operation-level accounting (especially the
> distinction between cached one-time setup and repeated per-node/query work),
> rather than claiming an unproved uniform bound for every raw Taylor
> intermediate. The first split was insufficient: after moving the final certificate theorem
> out, the user still observed OOM while compiling
> `HighBandEtaSpectralBitCost.lean`. Inspection showed that the scheduled
> instantiation theorem `highBandEtaSpectralScheduledSetupAndQueryBitCost_le_of_width`
> was still in that same core module. Commits 585b690 and d36387d now move that
> theorem into the dedicated `HighBandEtaSpectralBitCostSchedule.lean` module;
> the final broad `omega` call in its proof is replaced by associative/
> commutative addition normalization. Commit 22b41de further removes seven
> unfold-heavy `simpa [S, B]` steps in favor of direct projections from the
> already-proved schedule dimension/precision bounds. Commits 4ca7ffe and
> ca9dc32 update the certified-module and umbrella import chain. A further
> dependency audit found that `HighBandEtaSpectralBitCostOps.lean` used only
> generic Nat arithmetic plus `ring`/`nlinarith`, but publicly imported the
> 2,589-line `HighBandEtaSpectralBitCostDimension.lean`. Commit 2f78382
> replaces that oversized import with direct `Mathlib.Tactic.Linarith` and
> `Mathlib.Tactic.Ring` imports; cf98b25 gives the core its own ring import.
> A further extraction isolates the 257-line schedule/parameter section in
> `HighBandEtaSpectralBitCostParameters.lean` (commit 0d8a616). Commit 8bd0098
> makes the 2,348-line operational-width ledger module import those parameters;
> 5a55608 makes the scheduled-cost theorem import only the lightweight
> parameter module, while 7b78858 adds the large ledger explicitly to the
> final certified theorem, which is the only cost layer that needs it. Thus
> neither the generic cost core nor the schedule theorem imports the
> operational-width ledger. The core file is now 119 lines and contains only
> the generic word-cost and Taylor-table bounds. The schedule module contains
> the concrete schedule instantiation, and the final certificate remains in
> its own module. The first local build after the split reported maximum recursion depth at
> line 95 of the schedule module: the final AC-only `simpa` was recursively
> normalizing the full cost expression. Commit e636224 replaces that broad
> simplification with `omega`, which only needs to normalize the additive
> rearrangement of the already-established inequalities. This is a narrow
> proof-closure change; the module still awaits a fresh local build. Do not
> mark the OOM resolved until the user confirms that the full `lake build`
> passes.
>
> The common retained-band contract now derives uniform coefficient and
> rational-phase errors from one parameter bundle. The explicit schedule
> uses `λ=Nat.clog 2 N`, `pArg=6λ`, `p0=30λ`, `k=8λ+12`, and
> `q=38λ+14`. The primitive cutoff is the maximum of the fixed analytic
> threshold and `ceil(9(log(N^100))^2)`; its DFT exponent is the ceiling-log
> of the retained cutoff plus the alias gap
> `2^20+ceil(9(log(N^100))^2)`. The source proves the combined grid target
> is eventually at most `N^6`, the retained-mode range/angle/alias
> conditions, the fixed-point Taylor arithmetic budget, and Fourier
> bump-mass grid error ≤1/8. Consequently
> `highBandEtaSpectralPrimitiveScheduledError` gives the concrete
> support-clamped integer evaluator an eventual N-dependent error theorem.
>
> The kernel bridge now also provides signed-frequency rational-node phases
> and a matching signed-frequency trapezoid theorem. The outer schedule uses
> `s=4λ` and phase cutoff
> `2*(ceil(9(log N)^2*2^s)+1)`, and proves range-reduction and small-angle
> hypotheses for every signed dyadic frequency in the active window. The
> theorem `highBandEtaSpectralKernelTrapezoidScheduledError` combines this
> with the common primitive precision contract and the existing canonical
> `ceil(256 log^2 N)` kernel node count.
>
> The subsequent `HighBandEtaSpectralFloorGrid.lean` source delta now
> supplies the arbitrary-real-to-signed-dyadic floor-grid evaluator, its
> one-mesh-width Lipschitz transfer, an explicit alias/arithmetic remainder,
> an eventual O(N^(-3)) kernel-error bound, and an O(N^(-2)) dyadic-interior
> pair-sum replacement using the common once-per-product budget. The user's next local build exposed five remaining proof obligations in
> the floor-grid module. Commits `6a280f3` and `67010d9` patch the
> common-denominator comparison, a local parameter-name slip, the missing
> nonnegativity witness in the primitive coefficient estimate, the
> specialization of the zero/mode bounds to the expanded output precision,
> and the final (4/3\le2) remainder-factor step. A duplicate local
> declaration introduced during the first repair was removed in the second
> commit. Commit `bfefd8a` additionally normalizes the two outer mode-error
> inequalities at their use sites. **The user confirmed a full repository
> build green after these repairs (2026-12-21).** Thus the arbitrary-real
> floor-grid evaluator, eventual O(N^(-3)) uniform kernel remainder, and
> O(N^(-2)) once-per-product pair-sum replacement are now in the validated
> chain. GitHub has no reported CI status checks or push-triggered workflow
> runs; validation is the user's local full build. A new
> `HighBandEtaSpectralBitCost.lean` module now gives a scheduled
> O((log N)^2) bound for the primitive cutoff, DFT grid and outer node count,
> an explicit cached-table word-operation model, and conditional schoolbook
> bit-cost bounds. This module is imported by the umbrella but is
> **awaiting local build validation**. Since the first cost-model
> checkpoint, the module has gained source-level coordinate-growth bounds
> for rounded fixed-point division and multiplication, the real/imaginary
> exponential Horner tables, every repeated-squaring stage in the dyadic
> bump, the bump-mass sum and reciprocal, normalized eta samples, the
> unnormalized and normalized DFT, scheduled rational phases, integration
> scalars, and each positive/negative primitive-mode product. It now gives
> an eventual coordinate bound for the complete support-clamped finite
> primitive, linear in the retained mode count L. These additions remain
> **uncompiled and build-pending**. The user's next full build log showed
> genuine errors in the separate Hiary `QuadFresnelTail.lean` module and a
> terminated compiler process while building `HighBandEtaSpectralBitCost`;
> it did not produce a Lean diagnostic from the bit-cost source before the
> process was killed. To reduce per-process elaboration memory and make the
> source dependency order explicit, commit `55f9328` splits the former
> 2,768-line bit-cost module into a four-module chain:
> `HighBandEtaSpectralBitCostArithmetic.lean` (coordinate arithmetic and
> generic sum bounds), `HighBandEtaSpectralBitCostDFT.lean` (DFT and phase
> coordinate bounds), `HighBandEtaSpectralBitCostPrimitive.lean` (mode and
> primitive-term bounds), and the smaller `HighBandEtaSpectralBitCost.lean`
> (schedule and operation/bit-cost bounds). It also moves the addition,
> range-sum, and term-sum lemmas before their first uses, removing four
> forward references in the previous file. This is a structural mitigation,
> **not yet build-validated**. The compiler log after the first source
> repair exposed the concrete remaining errors in
> `HighBandEtaSpectralBitCostArithmetic.lean`, alongside independent
> failures in the Hiary-owned `QuadFresnelTail.lean`. Commit `4e97f1e`
> added the direct Fourier-certified eta import and the first arithmetic
> proof corrections. Follow-up commit `cc7ca0e` addresses the diagnostics
> from that build: coordinate subtraction triangle proofs, real-cast
> alignment in the finite-sum estimate, explicitly typed three-point
> absolute-value inequalities for raw multiplication numerators, the
> malformed real cast in the dyadic denominator lemma, factorial quotient
> ordering, the Horner growth step, the reciprocal norm estimate, and the
> eta-constructor namespace. These remain source-level repairs only: the
> commit has no GitHub status checks, and no local Lake build is available
> here to verify it. Keep the Fresnel errors separate from the high-mode cost
> chain. The next isolated check remains a serial build of
> `DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralBitCostArithmetic`.
> The user has now confirmed a full repository build green (2026-12-21)
> after the preceding high-band arithmetic repairs, including the fixes in
> commit `6968936`. This supersedes the earlier build-pending note for that
> baseline. The following post-green source delta begins the explicit
> integer-width proof layer and is **awaiting local Lake validation**:
>
> - Commit `fd1eceb` introduces the signed-integer bit-length measure
>   `Nat.log 2 x.natAbs + 1), proves its power-of-two magnitude certificate,
>   converts coordinate magnitude bounds into explicit widths, and bounds the
>   raw numerator/denominator temporaries in both dyadic `rdiv` and rational
>   `rdivG`.
> - Commits `221b805`, `1974369`, and `5980a0e` compose those lemmas with
>   the actual `GFx.mulR) implementation: four coordinate products, the two
>   Gaussian sum/difference numerators, both rounding-bias numerators, the
>   shared dyadic denominator, and both rounded output coordinates now have
>   explicit bit-width bounds. The two follow-up commits normalize the
>   dyadic exponent identity in the generic product proof.
> - Commit `3f6c6fc` adds the one-unit rounding allowance needed to turn the
>   stored multiplication coordinate envelope into an integer-width bound.
> - Commit `971c7d4` propagates the bit-width ledger through DFT summands,
>   the unnormalized sample accumulator, the normalized DFT coefficient, and
>   scheduled Fourier-character/rational-endpoint phase words. The accumulator
>   width explicitly records the `77·2^(r+1)` sample-growth factor; the
>   normalized coefficient uses the 309-coordinate envelope.
> - Commit `a50d0c1` adds the generic two-rounded-product ledger and applies
>   it to both signs of the primitive-mode terms. Commits `55786aa`,
>   `9bdaead`, and `8d15dcc` add raw zero-mode multiplication bounds,
>   finite-primitive accumulator widths, and an eventual width bound for the
>   actual support-clamped primitive.
> - Commit `8cce45c` proves that the *stored clamped primitive output*
>   fits in `W₀·S` bits for an absolute `W₀`, where
>   `S=highBandEtaSpectralScaleParameter N`. This does not yet bound every
>   internal arithmetic temporary.
> - Commit `c7d62ba` adds exact integer addition/subtraction width
>   propagation. Commit `a260d69` bounds every raw multiplication/division
>   temporary in the `2p` repeated squarings of the actual dyadic bump.
>   Commit `0739ff6` gives the corresponding generic Horner-step ledger.
> - Commit `c27f9e4` exposes an important implementation detail:
>   `GFx.expCoeff p k` divides by `k!`. For the actual Taylor range
>   `k≤p+4`, the raw factorial, biased numerator, and doubled denominator
>   have explicit `O((p+4)^2)`-bit bounds. Thus the *global* arithmetic
>   temporary width is not honestly `O(S)`; the schoolbook cost should use
>   a width envelope `O(S^2)` (equivalently, set the current cost parameter
>   `W=O(S)`), still yielding a polylogarithmic multiplier.
> - Commit `c5c53a9` connects those raw Horner-stage bounds to both real and
>   imaginary-axis exponential initializers and adds explicit output-word
>   widths.
> - The DFT normalization ledger now also charges the actual reciprocal-grid
>   `rdivG` numerator and doubled denominator, then the rounded
>   multiplication of that reciprocal by the unnormalized DFT accumulator.
>   It uses the `77·2^(r+1)` accumulator envelope, and retains the sharper
>   309-coordinate bound for the normalized coefficient.
> - Commits `1d3ca62`, `c62d52e`, and `ecc65b5` bound the DFT phase
>   numerator construction: `piFx` is bounded by `24·2^p` from its
>   existing Machin error theorem; the two products with the retained
>   frequency and grid numerator, the `rdivG` biased numerator and doubled
>   denominator, and the returned phase integer all receive signed-width
>   bounds. The final theorem instantiates these bounds using the existing
>   retained-mode precision contract for every scheduled grid point and mode.
> - Commits `786db2d`, `edce49c`, `9f900d6`, and `38acf86` add the raw
>   Machin-series width ledger. For each `k<P` in both actual arctangent
>   series (`m=5,239`), it bounds the odd factor, `m^(2k+1)`, the full
>   denominator `(2k+1)m^(2k+1)`, the `2^P` numerator, quotient, and signed
>   summand. The denominator is at most `2^(18P+9)`, so it needs at most
>   `18P+10` signed bits. Each P-term accumulator is bounded by `2^(2P)`,
>   and the final Machin `piFx P` word by `2^(2P+5)` (at most `2P+6` bits).
>   Commit `e29ea1f` connects this Machin ledger to the scheduled phase
>   numerator theorem, so the phase proof includes the arithmetic used to
>   generate its pi input rather than treating that integer as opaque.
>   These additions, like all source changes after the user-confirmed green
>   baseline, are **awaiting local Lake validation**.
>
> No GitHub CI checks are reported, and these post-green additions have not
> yet been locally compiled. Keep Claude's independent `QuadFresnelTail.lean`
> errors separate from this high-mode lane. The raw temporary chains now
> covered include Horner coefficient division, Horner multiply/add steps,
> repeated squaring, DFT character numerators and normalization, Machin pi,
> and the integration scalar. The real-axis reciprocal ledger follows the
> exact `GFx.recip` implementation: it bounds both powers of the fixed-point
> scale, their product, the `m·piFx` numerator, its square-norm denominator,
> and both `rdivG` biased numerators and doubled denominators. The
> `highBandEtaSpectralModeScalarRawBitLengths_le_of_schedule` theorem then
> composes that ledger with the reciprocal approximation bound and charges
> the final positive/negative unit-imaginary `mulR` products.
> These newest scalar additions are also **awaiting local Lake validation**.
> Remaining work is the outer rational-node weight/phase table internals
> (especially their raw rational-coordinate temporaries), followed by
> assembly of the explicit scheduled maximum word width into the existing
> schoolbook setup/query cost theorems and global regime runtime.

> **Closed green analytic chain at the confirmed baseline:** the Fourier
> coefficient/summability and alias-tail chain; the current source's
> `ceil(64 log^2 N)` periodic trapezoid rule; the shared once-per-product
> pair budget and analytic `1/N` dyadic-interior quadrature bound; the
> fixed-point real exponential on nonpositive dyadic arguments; the dyadic
> Gevrey-bump evaluator with explicit rounding/repeated-squaring error; and
> normalized dyadic `eta`-sample certificates. The exact primitive
> representation `highThetaBand(v)=P(6v-5)-P(3v-5)` and its
> `9/2`-factor weight transfer are also present.

> **High-mode bump-mass Fourier completion (user-confirmed build-green 2026-12-20):** `FixedPointBumpMassFourier.lean` is imported
> by `FrequencyLocalized.lean`. It identifies the translated period-two
> eta-circle grid with the actual `bumpMassGridPoint` samples (including
> the identified endpoint), proves the finite-character divisibility filter,
> reindexes the exact sample mean as integer Fourier aliases, and cancels
> the translation phase for the even grid sizes used by the mass evaluator.
> The eta coefficient estimate gives the explicit pair bound
> `2^16 * exp(-sqrt(2M)/2) * (n+1)^(-2)`; the summed alias tail is therefore
> `2^16 * exp(-sqrt(2M)/2) * Σ_(n≥0) (n+1)^(-2)`.
>
> The new theorem `bumpMassGridRiemann_error_le_aliasPairSeries` transfers
> this Fourier tail into the actual dyadic left-Riemann sum for `bumpMass`.
> The theorem `bumpMassFixed_error_of_fourier_alias` then composes that
> analytic estimate with the existing fixed-point sample, summation, and
> reciprocal arithmetic ledger. Its fully explicit variant,
> `bumpMassFixed_error_of_fourier_alias_explicit`, replaces the Riemann
> hypothesis by the displayed stretched-exponential alias majorant.
>
> The next bridges are now present too:
> `bumpMassInvFixed_error_of_fourier_alias_explicit` instantiates the
> reciprocal-normalization theorem, and
> `highBandKernelFixedPointEtaDyadic_error_of_fourier_alias_explicit`
> feeds that certified reciprocal directly into the existing normalized
> dyadic eta-sample evaluator. Thus a single dyadic eta sample no longer
> takes an independent mass-inverse certificate.
>
> The dyadic samples now construct the primitive itself. The source proves
> `eta_deriv_abs_le_eight`, hence an 8-Lipschitz bound for `eta`, and
> `highBandEtaPrimitiveDyadicLeftSum_error` gives analytic left-sum error
> at most (16\cdot2^{-r}). The endpoint-aware fixed-point sample table
> adds at most (2E_\eta), with (E_\eta) the explicit Fourier-derived
> normalized-sample error. Finally,
> `highBandEtaPrimitiveFourierDyadicApproxAt_error` extends the dyadic
> table to every real input by clamping outside the bump support and taking
> the preceding grid point; its uniform error is
> (20\cdot2^{-r}+2E_\eta).
>
> The theorem
> `highBandKernelFixedPointTrapezoid_total_error_of_fourier_primitive`
> first composed the concrete primitive with the actual-circle-node
> trapezoid certificate. That step has now been strengthened: the source
> derives each trapezoid node's exact rational coordinate
> `highBandKernelGridNodeNumerator/(3*M)`, constructs its reciprocal-square
> by one rounded integer division, and builds the high-band weight from two
> fixed-point primitive values and that reciprocal-square. The theorem
> `highBandKernelFixedPointTrapezoid_total_error_of_fourier_weights`
> therefore no longer needs an externally supplied per-node weight table.
>
> The last numerical table was constructed first for dyadic-rational
> frequencies. `highBandKernelGridPhaseNumerator` forms the rounded
> rational node angle using the fixed-point Machin approximation to pi;
> `highBandKernelFixedPointPhaseFromDyadicFrequency` evaluates a
> range-reduced angle and applies repeated fixed-point squaring. Its error
> theorem includes the pi-series remainder, rounded-division ulp, and
> accumulated square error. The composite
> `highBandKernelFixedPointTrapezoid_total_error_of_fourier_weights_and_dyadic_frequency`
> feeds both generated weight and phase tables into the actual trapezoid
> ledger for `xi = X/2^s`, under explicit range and precision hypotheses.
>
> **Arbitrary-frequency and pair-ledger bridge (user-confirmed build-green 2026-12-20):** the actual frequencies in the
> high-band pair sum are arbitrary reals, but
> `HighBandKernelGridApproximation.lean` already provides the canonical
> floor grid with mesh (1/q) and kernel error (12\pi/q). The new
> `highBandKernelFixedPointDyadicFloorGridValue` chooses (q=2^s), so
> every floor-grid point is exactly a dyadic rational and can use the
> generated phase table. Its frequency magnitude is bounded by
> (U+2^{-s}), which is carried into both the alias separation and the
> phase-angle range conditions. The theorem
> `highBandKernelFixedPointDyadicFloorGrid_uniform_error` gives a
> frequency-independent error bound for every real (|\xi|\le U), adding
> the (12\pi 2^{-s}) interpolation error to the Fourier alias, weight,
> primitive, and phase arithmetic errors.
>
> The theorem
> `highBandDyadicInteriorPairSet_fourierFixedPoint_sum_error` now
> propagates this generated evaluator through the actual dyadic interior
> product-fiber sums, charging the common once-per-product pair set once.
> Thus the high-band numerical evaluator is now connected to the analytic
> pair ledger at the source-theorem level. The user's green build includes
> this entire correctness and analytic-error chain. The remaining numerical
> work is to choose `r,pArg,p0,k,s,q` explicitly as functions of (N) to meet
> the (N^{-2}) kernel-error target with the actual pair multiplier, and to
> prove the bit-cost ledger for integer divisions, fixed-point pi, bump and
> primitive tables, reciprocal-squares, exponential initialization, and
> repeated squaring.
>
> **Earlier high-mode frontier snapshot (superseded by the 2026-12-20
> Fourier/primitive/weight/phase additions above):** the prior snapshot still
> treated the bump-mass Riemann error and the fixed-point primitive/weight/
> phase tables as open abstract inputs. Those statements are no longer the
> current source state. The new declarations above now supply the Fourier
> bump-mass alias error, normalized eta sample bridge, concrete primitive
> table, generated rational-node weights, generated dyadic-rational phases,
> arbitrary-real floor-grid wrapper, and pair-ledger propagation. These
> declarations were subsequently included in the user's full green build.
>
> **Primitive-grid complexity audit:** the concrete primitive accumulator
> currently uses a first-order left-grid rule. Its analytic error contains
> (20\cdot2^{-r}), and its sample count is (2^{r+1}). The theorem
> `highBandEtaPrimitiveGridSamples_lower_bound` proves that requiring only
> (20\cdot2^{-r}\le N^{-2}) forces at least (40N^2) grid samples.
> Therefore this implementation closes the correctness and pair-ledger
> interface, but it does **not** yet furnish a polylogarithmic primitive
> evaluator. Do not claim an (N^{-2}) parameter specialization with this
> first-order table.
>
> **Spectral primitive route (active).** The existing eta Fourier coefficient
> estimate is ( |c_n|\le2^{15}e^{-\sqrt{2|n|}} ). Integrating a nonzero
> Fourier mode divides by (\pi i n), so an (L=O(\log^2N)) truncation has a
> stretched-exponential tail (e^{-c\sqrt L}). The new
> `HighBandEtaSpectralPrimitive.lean` proves the exponent split
> (\sqrt{2n}\ge\sqrt L+\sqrt n/3) and, for both positive and negative
> frequencies, an eventual coefficient majorant
> (2^{15}e^{-\sqrt L}n^{-2}) above the cutoff. The theorem
> `highBandEtaFourierCoeff_twoSided_tail_sum_bound` sums both sides of the
> spectrum and bounds the complete coefficient tail by
> (2^{16}e^{-\sqrt L}\sum_{k\ge0}(k+1)^{-2}) for every cutoff above a fixed
> threshold. The new `HighBandEtaSpectralDFT.lean` defines the normalized
> finite DFT coefficient on the same translated dyadic eta grid and proves
> the exact alias formula
> (\widetilde c_m=\sum_{k\in\mathbb Z}c_{m+kM}) for even grid size M, with
> the translation phase canceled exactly. In particular the DFT's continuous
> target is now explicit, not an informal sampling proposal. The theorem
> `highBandEtaSpectralGridCoefficient_eq_dyadic_eta_sum` further identifies
> this DFT with the exact `bumpMassGridPoint` eta samples on the power-of-two
> grid already used by the fixed-point evaluator. The new
> `highBandEtaSpectralFixedPointPhase` uses the same grid's integer numerator,
> fixed-point pi and range-reduced exponential; its error theorem is stated
> directly against the `AddCircle.fourier` character. The new
> `highBandEtaSpectralFixedPointDFTSum` and its error theorem assemble the
> unnormalized DFT numerator; the theorem charges
> (2^{r+1})(2^{-q}+ε_η(1+ε_χ)+Hε_χ). The existing global eta bound
> `highBandEta_le_four` supplies H=4. The reciprocal-M fixed-point scale and
> normalized DFT coefficient are now present, with a specialized arithmetic
> error theorem using the actual eta and phase evaluators.
>
> The new uniform coefficient-tail theorem gives
> (\|c_n\|≤2^{15}e^{-\sqrt R}(j+1)^{-2}) whenever
> (|n|≥R+j+1) for R above a fixed threshold. It feeds
> `highBandEtaSpectralGridCoefficient_noncentral_alias_bound`: for
> (|m|≤L) and (M>L), the DFT's noncentral aliases contribute at most
> (2^{16}e^{-\sqrt{M-L-1}}\sum_{j≥0}(j+1)^{-2}).
> Consequently
> `highBandEtaSpectralFixedPointFourierCoeff_error_of_fourier_samples`
> directly approximates the continuous coefficient c_m by the fixed-point
> DFT coefficient, with explicit DFT arithmetic and alias errors.
>
> Finally, `HighBandEtaSpectralPrimitiveSeries.lean` uses coefficient
> summability as a constant integrable majorant and proves
> `GFx.highBandEtaPrimitive_eq_tsum_integrated_fourier`: on [-1,1], the
> normalized eta primitive is exactly the sum of interval integrals of its
> continuous Fourier modes. The newest source delta adds
> `highBandEtaSpectralPrimitiveMode` and
> `highBandEtaFourierTerm_integral_eq_primitiveMode`, giving a closed form
> for every integrated mode (the zero mode separately, and nonzero modes via
> the Fourier derivative theorem). The latest source delta adds
> `highBandEtaFourierTerm_intervalIntegral_norm_bound` and
> `highBandEtaSpectralIntegratedTail_norm_tsum_bound`: the two-sided
> integrated primitive tail is at most
> (2^{17}e^{-\sqrt L}\sum_{k\ge0}(k+1)^{-2}), uniformly for x∈[-1,1].
> The new `highBandEtaSpectralPrimitiveFiniteSum`,
> `highBandEtaPrimitive_eq_finite_spectral_sum_add_tail`, and
> `highBandEtaSpectralPrimitiveFiniteSum_error` give an exact decomposition
> into the symmetric finite Fourier sum and a uniform truncation-error bound.
> These additions are source-committed but have not yet been included in a
> user-confirmed green build. Still open: combine the finite low-mode
> coefficient and phase approximations into a fixed-point primitive sum,
> charge its finite-mode arithmetic, and choose (L,M,r,pArg,p0,k) as
> functions of N so the total primitive error and bit cost are polylogarithmic.
>
> The repeated-factorization TM2 is user-confirmed green through the complete
> timed public-input-to-halt chain, decoded-factor/product correctness, and
> the machine-to-window bridge, conditional on the external single-call
> `Nat.minFac` time hypothesis. The remaining factoring qualification is
> that external premise and its provenance/audit, not a missing local
> repeated-call wrapper or divisor-generation cost model.

> Historical independent status snapshot (2026-12-17; about 48%): `notes/3-10_status_report_2026-12-17.md`. The current 2026-12-20 effort-weighted estimate below supersedes that snapshot.

> **Hiary feasibility assessment (2026-12-17 night): see `notes/3-10_hiary_feasibility_assessment.md`.** Findings: (1) the
> `|q3| <= K` concern (R1) is closed: Hiary's Theorem 2.2 needs `c in [0,K^(mu-3)]` with `mu <= 1`, the proved `|q3| <= 2K` is repaired by the
> ceil/floor half split already in the repo (de4decf, `CubicHalfRecombine`), nothing further to do. (2) A faithful formalization of
> Sections 4-5 (Lemmas 5.3-5.6, saddle-point sums, Airy-type integrals, six-variable FFT table, plus lemmas of the companion paper [Hi]) is
> research-paper-sized and partly sketched in the source; treat as high-risk, long-horizon, mid-band progress about 10%, not 15% (**superseded 2026-12-21: ~35-45%, see the milestone table**). (3) New,
> unverified: an elementary fallback (finer subblock splitting of the low-band Taylor absorption, no Hiary) costs `H^(4/3)(N/X0)^(1/3)` in the mid band
> (`N^(29/90)` at current parameters, too slow) but re-balances to the exponent `11/36 ~ 0.3056` with `H=N^(1/18)`, `X0=N^(11/36)`, `Y=N^(13/36)`.
> Decision: the target stays 3/10; the elementary route is insurance only.

> **Current analytic implementation checkpoint (2026-12-20; user-confirmed full build-green):** use
> `notes/3-10_hiary_formalization_plan.md` §9.5 rather than this older
> feasibility snapshot for the live Lemma 5.4-5.6 status. The source additions
> include a uniform-in-`alpha` Fresnel bound for the quadratic integral and a
> corresponding outer-`y` estimate, plus endpoint/far-stationary-region
> bounds in `QuadFresnel.lean` and `QuadAssemble.lean`.
> The user subsequently confirmed a full repository build green after
> the repeated-factorization machine-to-window bridge, low-band additions,
> and the first high-mode numerical foundations were integrated. The
> green high-mode set includes `highBand_tm2_factorization_work_rpow_envelope`,
> `HighBandKernelRegularity.lean`, `HighBandKernelGridApproximation.lean`,
> and `HighBandKernelComplexDecay.lean`.
>
> The post-confirmation source batch is now the Fourier/quadrature chain:
> `HighBandKernelFourierCoefficients.lean`,
> `HighBandKernelFourierSummability.lean`,
> `HighBandKernelAliasTail.lean`,
> `HighBandKernelTrapezoid.lean`,
> `HighBandKernelTrapezoidError.lean`, and
> `HighBandKernelQuadraturePairBudget.lean`. It adds the periodic
> Fourier-coefficient identity, absolute summability, exact finite-sample
> alias filter, the `ceil(256 log^2 N)` node rule, and the shared-pair
> `1/N` dyadic interior error theorem. These are imported by the umbrella
> but still await the next full local build.
>
> **Effort-weighted assessment (2026-12-20):** the repeated-factorization
> TM2 is about 90-95% complete under the explicit external single-call
> minFac hypothesis: public-input execution, halting, canonical decoded
> output/product correctness, timed-output packaging, and its machine-to-
> window bridge are build-green. The high-band analytic/arithmetic path is
> about 90-95% complete, with certified fixed-point sample evaluation and
> bit-cost accounting now the main high-mode implementation gap. The
> complete 3/10 formalization remains about 50-55% overall: the actual
> middle-band Hiary evaluator and final all-regime error/runtime assembly
> remain major independent work packages. These are effort estimates, not
> theorem-coverage percentages.

## Authoritative live checkpoint (2026-12-20; timed public-input-to-halt build-green)

This section supersedes older progress snapshots and stale "awaiting
validation" statements below. Historical sections remain useful for design
rationale; the live machine status is summarized here.

**User-confirmed green baseline:** the combined finite TM2 table, initial
public-input copy/restore, first factor round, actual minFac execution over
live wrapper stacks, full factor/division/dispatch path, all-sixteen-stack
quotient reset, embedded-minFac stack reset, even/odd restart reload,
strong-induction termination, accumulator decoder/product correctness, and
the complete timed public-input-to-halt chain are build-validated. In
particular, `quotientInitialFactorization_halts_evalsInTime` gives one
`EvalsToInTime` witness from the genuine public `Turing.initList` input to a
halted configuration for every positive input. The older
`highBandMinFacQuotient_halts` remains the untimed single-table termination
result.

- The combined table contains the external single-call minFac machine, the
  persistent controller, the compiled quotient syntax tree, and finite
  setup/return/cleanup labels.
- The source quotient program has exact restoring-division semantics,
  canonical `encodeNat` output under divisibility, and source-cost bound
  `n(14w+21)+7w+7`. The syntax-tree compiler, finite table construction,
  source simulation, and base-preserving quotient trace are user-build-green.
- The initial controller now derives the first `QuotientMinFacCallStart`
  contract from the actual finite-machine `initList` configuration.
- A nonterminal factor round exposes the canonical quotient encoding, resets
  all 16 quotient work stacks and every original minFac stack, preserves the
  persistent controller buffers, and loads the quotient back as the next
  minFac input.
- `HighBandBinaryQuotientTM2Halting` proves termination by strong induction
  on the pending cofactor (q): after each nonterminal round the pending
  value becomes (q/\operatorname{minFac}(q)<q).

**Accumulator correctness (user-confirmed green):**
`HighBandBinaryQuotientTM2AccumulatorCorrectness.lean` formalizes the
delimiter parser for the actual `Option (Option Γ)` accumulator alphabet.
The halted stack decodes to `quotientMinFacFactorSequence n`: for (n=1),
the machine stores the terminal factor 1; for (n>1), it stores the reverse
of Mathlib's `Nat.primeFactorsList n`, reflecting newest-factor-first stack
order. The module proves the decoded factors' product is exactly (n), and
packages the parser, factor-list representation, and product theorem into
`highBandMinFacQuotient_halts_with_decoded_factors`. The user has now
confirmed the full repository build green through the accumulator parser
fixes in commit `3240131`.

**Exact compiled quotient time (user-confirmed green):**
`HighBandBinaryQuotientTM2CompileTime.lean` strengthens the untimed
source-to-TM2 simulation to an exact `StateTransition.EvalsTo` step-count
witness. Its `compiledCost` counts the compiler control transitions too:
each source `seq` contributes its own extra jump, and even a source
`skip` consumes one TM2 transition. The user has confirmed the build green
for this exact count theorem.

**Timed wrapper lift and numerical quotient bound (user-confirmed green):**
`HighBandBinaryQuotientTM2CompileTimeLift.lean` lifts the actual
`EvalsTo` witness into the combined minFac/quotient table over an arbitrary
live wrapper stack family. It preserves the exact transition count and
leaves the persistent cofactor, factor accumulator, and embedded minFac
stacks unchanged.

`HighBandBinaryQuotientTM2CompileTimeBound.lean` and
`HighBandBinaryQuotientTM2CompileTimeCost.lean` formalize the relationship
between source-program cost and actual compiled TM2 transitions. The
generic majorant is
`compiledCost(p,S) ≤ syntaxSize(p) * (Prog.cost(p,S) + 1)`.
For the fixed quotient syntax tree this yields the concrete transition
bound
`C_syntax * (n * (14*w + 21) + 7*w + 8)`, where
`C_syntax = syntaxSize(binaryQuotientProgram)`. The Cost module also
packages this as a timed subroutine theorem over arbitrary live wrapper
stacks. The user subsequently confirmed a full repository build green with both
modules and their umbrella imports. The exact compiled quotient transition
majorant is now part of the validated baseline.

**Controller-loop transition counts (user-confirmed green):**
`HighBandBinaryQuotientTM2ControllerTime.lean` applies the reusable
`bits.length + 1` timing lemma to factor capture, dividend preparation,
factor-to-divisor transfer, quotient-output streaming, cofactor restoration,
and generic quotient-stack cleanup. The cleanup theorem is parameterized by
the selected quotient stack and the finite statement table, so it covers
each cleanup phase without reproving its list induction.

The same module now counts the two setup loops whose costs are easy to
overlook:
- divisor alignment: exactly `w + 1` transitions for a width of `w`,
  including the final empty-width test, whether each position matches a
  factor marker or adds a zero;
- width restoration: exactly `w + 1` transitions for the `w` stashed
  markers, including the final transition into divisor transfer.

The user has now confirmed the full repository build green with these
declarations and their aggregator import. The exact transition counts in
this section are therefore build-validated.

**Persistent input-transfer timings (user-confirmed green):**
`HighBandBinaryQuotientTM2InitialInputTime.lean` adds exact
`StateTransition.EvalsTo` counts in the combined table for:
- initial public-input copy to scratch: `bits.length + 1`;
- scratch restoration to both the embedded minFac input and persistent
  cofactor: `bits.length + 1`;
- restart next-input buffer reload to the embedded minFac input:
  `bits.length + 1`.

These are actual persistent-controller transitions lifted through the
combined finite table, not abstract list-operation counts. The user has confirmed the full repository build green with this module
imported. These three transfer counts are now build-validated.

**Exact public-input prelude (user-confirmed green, 2026-12-19):**
`HighBandBinaryQuotientTM2InitialPreludeTime.lean` composes the two
initial-controller timing results into one exact `EvalsTo` witness from the
actual finite-machine `Turing.initList` configuration. For public word
length L, the complete copy-and-restore prelude costs exactly `2*L + 2`
transitions. Its endpoint retains the input, creates the persistent cofactor,
empties copy scratch and next-input buffers, preserves the initially empty
factor accumulator, and leaves every non-input minFac stack empty. This
module is included in the user's green baseline.

**Timed first minFac-call composition (user-confirmed green, 2026-12-20):**
`HighBandBinaryQuotientTM2InitialCallTime.lean` generalizes the dividend
preparation timing lemma to the actual global state emitted by the public
prelude. This matters because the first dividend pop overwrites that state;
the quotient-local state assumption of the older timed lemma is not valid at
the public entry boundary. The theorem
`quotientInitialToMinFacReturn_evalsInTime` composes:
- the exact public prelude cost `2*L + 2`;
- exact dividend preparation cost `L + 1`;
- the actual minFac machine's supplied single-call time bound.

It reaches the real combined-table minFac-return configuration with total
time at most `M.machine.time L + 3*L + 3`, where
`L = (Computability.encodeNat n).length`. The module is imported by
`FrequencyLocalized.lean`, and the user has now confirmed the full build green.
The strengthened theorem also exposes the exact
`HighBandBinaryQuotientSetupStart` contract at that same minFac-return
snapshot, conditional on positive input; the user has since confirmed that
extension green as part of the full timed public-input-to-halt build.

**Timed factor setup and compiled quotient (user-confirmed green, 2026-12-20):**
`HighBandBinaryQuotientTM2FactorRoundTime.lean` adds the global-state timing
bridge for factor capture: just like dividend preparation, factor-save's first
pop overwrites the external minFac state, so its timed theorem starts from the
actual minFac-return state. It composes the four setup loops: factor-save
`e+1`, divisor alignment `w+1`, width restoration `w+1`, and divisor
transfer `e+1`. Thus setup costs exactly `2*e+2*w+4`. The module then
invokes the live-wrapper compiled quotient timer, preserving the real factor
accumulator and controller stacks. The combined setup-plus-division bound is
`2*e+2*w+4 + C_syntax*(w*(14*w+21)+7*w+8)`, with `w=L+1`,
`e=|encodeNat(minFac n)|`, and
`C_syntax=progNodeCount(binaryQuotientProgram)`. The user confirmed the full
repository build green after this module was added and imported.

**Public input through the first compiled quotient (user-confirmed green, 2026-12-20):**
`HighBandBinaryQuotientTM2InitialCallTime.lean` now exposes the setup
contract from the actual public-input path and composes it with
`quotientSetupAndDivision_evalsInTime`. The new theorem
`quotientInitialToDivisionReturn_evalsInTime` starts at the genuine
`Turing.initList` configuration, executes the public copy/restore prelude,
dividend preparation, the supplied minFac call, factor capture and divisor
setup, and the compiled binary quotient. It ends at the real combined-table
division-return port. For (L=|encodeNat(n)|), (e=|encodeNat(minFac(n))|),
(w=L+1), and (C=progNodeCount(binaryQuotientProgram)), its explicit
allowance is
`M.machine.time(L) + 3*L + 3 + (2*e + 2*w + 4)
  + C*(w*(14*w + 21) + 7*w + 8)`.
The setup contract is derived from the actual first-call stack snapshot,
not assumed as an independent precondition. This intermediate theorem stops at the division-return port; the later
timed branch theorem and strong induction now complete the public-input-to-
halt chain. The user has confirmed the entire dependency chain and umbrella
imports green.

**Timed public-input first round and repeated factorization (user-confirmed green, 2026-12-20):**
`HighBandBinaryQuotientTM2InitialFactorizationTime.lean` now appends
the actual quotient-one/even/odd dispatcher suffix to the timed public
first-division theorem. The first-round theorem
`quotientInitialFactorRound_successor_evalsInTime` starts at the genuine
finite-machine `initList` configuration. It returns either the halted
quotient-one endpoint, or a normalized restart endpoint for
`q' = n / Nat.minFac n > 1`: every quotient work stack and every
original minFac stack is empty, the next-input buffer contains the reverse
encoding of `q'`, and the persistent cofactor contains its canonical
encoding. The first-round allowance is the explicit division bound plus
the actual number of dispatcher/cleanup transitions.

The theorem `quotientInitialFactorization_halts_evalsInTime` then
composes this first public round with
`quotientRestartFactorization_halts_evalsInTime`. It provides one
`EvalsToInTime` witness from the public `initList` input to a halted
configuration for every positive input. This is a finite-time theorem, not
yet the desired uniform asymptotic theorem: the later-round allowance is
still an existential sum of actual per-round costs, and the user has since confirmed the complete module and dependency chain
green. The extension also does not replace the
separate accumulator/product correctness theorem.

**Timed nonterminal stream and cofactor restoration (user-confirmed green, 2026-12-20):**
`HighBandBinaryQuotientTM2NonterminalTime.lean` composes the two existing
`bits.length+1` loop timers into one exact `EvalsTo` witness at the actual
combined-table labels. For a remaining quotient suffix `bits` and dispatcher
seed `seedScratch`, streaming costs `|bits|+1`, and restoring the scratch
word `bits.reverse ++ seedScratch` costs `|bits|+|seedScratch|+1`.
The theorem ends at the real five-stack restart-cleanup entry and retains the
live wrapper stack snapshot. The user has confirmed the full repository build
green with the theorem and its aggregator import.

**Timed complete nonterminal restart suffix (user-confirmed green, 2026-12-20):**
`HighBandBinaryQuotientTM2NonterminalCleanupTime.lean` composes all five
restart-clearing loops using the generic exact stack-clear timer. Each loop
costs the actual corresponding stack length plus one, including its empty
test. The module then composes those five loops with the streaming and
cofactor-restoration timer, yielding one exact `EvalsTo` witness from the
post-dispatch streaming label to the persistent restart port. Its cost is
`|bits|+1` for output streaming, `|bits|+|seedScratch|+1` for cofactor
restoration, plus the five actual cleanup stack lengths and five final tests.
The user has confirmed the full repository build green with this theorem
and its aggregator import.

**Timed even/odd nonterminal dispatch (user-confirmed green, 2026-12-20):**
`HighBandBinaryQuotientTM2DispatchTime.lean` proves that both the even and
odd quotient output-dispatch statements execute in exactly one TM2
transition. It also composes each one-step prefix with the exact timed
nonterminal stream/restore/five-stack-cleanup suffix, returning prefix,
suffix, and whole-run witnesses with the additive step-count identity.
The two branches differ in their scratch seed (`[false]` versus
`[bit,true]`) but use the same timed suffix. The user has confirmed the
full repository build green with this module and its umbrella import.

**Timed restart-loader bridge (user-confirmed green, 2026-12-20):**
`HighBandBinaryQuotientTM2RestartLoadTime.lean` upgrades the existing
persistent-loader timer to start from the actual quotient-local global state
at the restart port. It recovers the persistent-controller stack family from
the live combined stack snapshot and uses the all-sixteen-stacks-empty
hypothesis to prove that re-embedding those stacks reconstructs the exact
combined snapshot. The result is one exact
`|quotientNextWord(bits)|+1` `EvalsTo` witness, ending at the real
dividend-preparation entry with the persistent input restored and the
next-input buffer drained. The user has confirmed the full repository build
green with this theorem and its aggregator import.

**Timed restart-to-dividend-preparation composition (user-confirmed green, 2026-12-20):**
`HighBandBinaryQuotientTM2RestartPrepareTime.lean` composes the live
restart loader with the global-state dividend-preparation timer. It transports
the persistent cofactor unchanged through the input reload, then ends at the
actual minFac-main configuration with the dividend and width markers built.
The exact bound is
`|quotientNextWord(loadBits)| + |cofactorBits| + 2`. The user has confirmed
the full repository build green with this theorem and its aggregator import.

**Timed complete restart factor-round bridge (user-confirmed green, 2026-12-20):**
`HighBandBinaryQuotientTM2RestartFactorRoundTime.lean` composes the live
restart/preparation trace, the supplied minFac machine's actual time bound,
and the existing timed factor-save/alignment/restore/divisor-transfer plus
compiled quotient execution. It constructs the minFac return stack snapshot
directly over the prepared auxiliary-stack family, so the minFac timer and
factor-round timer meet at the same concrete configuration. The bound is the
sum of restart loading/preparation, `M.machine.time (encodeNat q).length`,
and the existing factor-round setup/compiler majorant. Its endpoint is the
compiled quotient-program return configuration. The theorem now also exposes
the exact `HighBandBinaryQuotientSetupStart` contract for that same return
snapshot, allowing the post-division arithmetic proof to consume precisely
the stacks that were timed. The user has confirmed the base theorem and the follow-up exact setup
contract green in the full timed factorization build.

**Timed complete factor round plus post-division dispatch (user-confirmed green, 2026-12-20):**
`HighBandBinaryQuotientTM2RestartFactorRoundDispatchTime.lean` composes
restart loading/preparation, the actual minFac runtime, factor capture and
compiled restoring division, then the real quotient-one/even/odd branch.
A subsequent source extension strengthens its result with the complete
restart-state contract: all quotient/minFac work stacks are empty, the
reduced quotient is encoded on both persistent buffers, the restart state is
normalized, and the factor accumulator records the extracted minFac. The
base timed branch-composition theorem was user-build-confirmed green; the stronger endpoint-contract extension is now user-build-confirmed green.

**Well-founded repeated-round timing (user-confirmed green, 2026-12-20):**
`HighBandBinaryQuotientTM2RestartFactorizationTime.lean` packages the clean
restart snapshot as `QuotientRestartStateInvariant`, proves one timed round
either halts or returns the same invariant for `q / Nat.minFac q`, and
uses `Nat.minFac_prime` plus strict decrease of the quotient to compose the
rounds by strong induction. The current theorem proves finite-time
termination for an arbitrary clean restart snapshot, with an existential
sum of the per-round timing allowances. The separate
`HighBandBinaryQuotientTM2InitialFactorizationTime.lean` theorem now composes
the actual public-input initialization with that restart induction and is
also user-build-confirmed green. Neither theorem yet proves an explicit
uniform asymptotic bound for the accumulated sum. The module and umbrella
import are user-build-confirmed green.

**Full public-input subpower runtime (user-confirmed build-green 2026-12-20):**
`HighBandBinaryQuotientTM2TotalTime.lean` proves a uniform real-power
bound for the complete repeated-factorization controller:
`quotientInitialFactorization_halts_evalsInTime_rpow_envelope` gives one
public-input-to-halt execution bounded by `C_epsilon * n^(2*epsilon)`
from the actual finite-machine `Turing.initList` state. Its proof uses:
- the exact recurrence for the number of repeated minimum-factor calls;
- a real-power envelope for the square of the binary input length;
- a restart-round allowance bounded by the single-call minFac time plus
  `400*(progNodeCount(binaryQuotientProgram)+1)*(L+1)^2`;
- the matching first-public-round allowance, including input prelude,
  first minFac call, compiled restoring division, and dispatcher suffix;
- a real-valued strong-induction composition of the initial round and all
  subsequent clean-restart rounds.

**Timed decoded-output correctness (user-confirmed build-green 2026-12-20):**
`HighBandBinaryQuotientTM2TimedCorrectness.lean` combines the complete timed
execution with the independent accumulator parser/product theorem. A
uniqueness-of-halted-endpoint proof identifies the exact final configuration.
The resulting theorem gives, together, the timed halt, decoded canonical
factor sequence, product equal to the input, and the `C_epsilon*n^(2*epsilon)`
runtime allowance.

**Timed canonical output packaging (user-confirmed build-green 2026-12-20):**
`HighBandBinaryQuotientTM2TerminalFinalStacks.lean` factors the terminal
seven-write cleanup into update-chain lemmas. The public and restart
termination theorems now carry the halt label, the exact combined-machine
initial state, all sixteen quotient stacks empty, every embedded minFac
stack empty, and the persistent next-input, cofactor, and copy-scratch
stacks empty. The factor accumulator is the only nonempty output stack.
`quotientInitialFactorization_TM2OutputsInTime` proves that the final
configuration is exactly Mathlib's `Turing.haltList` for that accumulator.
Thus this is a genuine timed-output witness, not merely a halted-state trace.

**Stack-growth and cleanup bounds (user-confirmed build-green 2026-12-20):**
`HighBandBinaryQuotientProgStackBounds.lean` proves that each source-program
stack grows by at most the initial stack length plus source cost. For the
fixed quotient routine this is
`initialStackLength + n*(14*w+21) + 7*w + 7`. The new
`HighBandBinaryQuotientTM2CleanupLengthBound.lean` transfers this to the five
retained work stacks at cleanup entry, with
`B(w)=14*w^2+29*w+7`, and proves that streaming/cofactor restoration
preserve those stacks. These bounds close the uniform quadratic
dispatcher-suffix budget used by the complete time theorem.

**Validation boundary:** the user has now confirmed the full repository
build green for the quantitative total-time theorem, timed decoded-output
correctness, canonical `TM2OutputsInTime` packaging, source stack-growth
bound, and cleanup-length/suffix bounds. This supersedes the earlier
source-added/unbuilt labels in the December 20 checkpoint.

**Conditional external premise:** the external SubexponentialDeterministicFactoring
result supplies one fixed TM2 machine computing `Nat.minFac`, with binary
`encodeNat` input/output, finite stack alphabets, and
`time(L) <= C_k * 2^(floor(L/k))` for every `k >= 1`.
This matches the local `HighBandMinFacMachine` /
`HighBandSubexponentialBitTime` interface. The local repository deliberately
does not import the external 36k-line proof; it remains an explicit
conditional machine hypothesis.

**Machine-to-window bridge (user-confirmed build-green 2026-12-20):**
`HighBandFactorizationMachineBridge.lean` feeds the whole repeated-
factorization TM2 time bound directly into the once-per-product high-band
window ledger. Its per-product charge is the actual factorization-machine
time envelope plus the proved schoolbook divisor-expansion bit-cost; active-
band divisor enumeration is covered by the divisor-function envelope. The
same theorem carries a genuine timed-output witness, canonical decoded
factors, and product correctness. The user has confirmed the full repository
build green with this bridge imported into `FrequencyLocalized.lean`.

**Clean asymptotic high-band work theorem (user-confirmed build-green):**
`highBand_tm2_factorization_work_rpow_envelope` absorbs the explicit
finite-band count and outer logarithmic factors into an arbitrary
additional power. Under the same external minFac hypothesis, it states a
uniform `C_eta * N^(3/10+eta)` bound for the repeated-factorization
runtime proxy plus divisor-generation bit cost and active-band bookkeeping.

**High-mode kernel regularity and transform decay (user-confirmed build-green):**
`HighBandKernelRegularity.lean` proves
`|highBandKernel(xi)-highBandKernel(zeta)| <= 12*pi*|xi-zeta|`,
evenness, and `|highBandKernel xi| <= 3`.
`HighBandKernelGridApproximation.lean` carries this error through actual
band-interior divisor-pair sums and the full dyadic family, reusing the
common once-per-product pair set. It also supplies a deterministic rational
floor-grid/index-range and entrywise table-error interface.
`HighBandKernelComplexDecay.lean` keeps the full complex Fourier integral
and proves
`norm(K_complex(xi)) <= (3/5)*2^20*exp(-(2/sqrt 6)*sqrt(abs xi))`.
This was the most recent high-mode numerical foundation covered by the
user-confirmed green build.

**Periodic trapezoidal kernel evaluator (source-added after that green
build; awaiting validation):** `HighBandKernelFourierCoefficients.lean`
proves the exact periodized coefficient formula
`c_n(xi)=(3/4)*K_complex(xi-3*n/4)`. Its finite-sample theorem states
that averaging M equally spaced samples selects precisely the Fourier
coefficients at indices divisible by M. `HighBandKernelFourierSummability.lean`
proves absolute summability from the complex stretched-exponential decay.
`HighBandKernelAliasTail.lean` bounds the noncentral aliases by a
square-root exponential times a reciprocal-square series.
`HighBandKernelTrapezoid.lean` and
`HighBandKernelTrapezoidError.lean` combine the exact sampling identity
and alias tail into a real-kernel quadrature error, then propagate it over
the actual dyadic interiors with the shared once-per-product pair set.

**Shared pair budget and total quadrature error (source-added after that
green build; awaiting validation):** `HighBandKernelQuadraturePairBudget.lean`
uses the balanced common-window count, Y/H <= N^(3/10), the divisor
function N^(1/20) envelope, and logarithmic absorption to prove
`J*|P_common|*(Y/H) <= N` for all sufficiently large balanced inputs.
Combining this with the canonical node count
`M=ceil(256*(log N)^2)` gives a complete dyadic interior discretization
error <= 1/N. The retained end-to-end theorem explicitly takes the maximum
of the pair-budget threshold and the trapezoid numerical threshold.

**Remaining high-mode work:** build-validate the Fourier/quadrature/pair-

**Certified real-exponential primitive (source-added after the latest green build; awaiting validation):** FixedPointRealExp.lean now reuses the rounded Horner chain to evaluate real exp on [-1,1], and extends it to nonpositive dyadic exponents by repeated squaring. The error recurrence is explicit, and expRealWide_error_le gives a final 2^-p accuracy guarantee under the working-precision budget 4^k*(2(q+4)+1) <= 2^q/2^p. This is the first arithmetic evaluator primitive aimed directly at the Gevrey bump rather than the Mordell transform. It still needs to be connected to the rational reciprocal 1/(1-u^2), the normalization bumpMass, and the remaining phase/weight operations.
budget modules, then construct certified fixed-point values for the
periodized Gevrey integrand at the M=O((log N)^2) sample points and charge
their bit-time across all actual pair evaluations. Finally combine this
numerical cost and the <=1/N interior quadrature error with the already
green <=1/N signed tail and the other frequency regimes. The external
single-call minFac theorem remains an explicit conditional premise.

**Timed quotient-one terminal branch (user-confirmed green, 2026-12-20):**
`HighBandBinaryQuotientTM2TerminalTime.lean` adds the generic dependent-
alphabet stack-loop timer for the temporary next-input buffer, then composes
the six quotient-stack clearing loops and the final buffer drain. It also
times the one-transition quotient-one dispatcher prefix. The terminal suffix
therefore has an exact cost of
`1 + (|sNR|+1) + (|sW|+1) + (|sD|+1) + (|sR|+1) + (|sSEEN|+1) + 2 + 2`,
where the last two terms are the singleton `sQ` clear and singleton
next-input drain, respectively. The endpoint is the actual halted global
configuration and preserves the factor accumulator. The user has confirmed
the full repository build green with this module and its umbrella import.
**Build-validated arithmetic bridge:** `HighBandBinaryQuotientFactorFit`
proves that if `Nat.minFac n ≤ n`, then the factor's canonical `encodeNat`
word fits in the cofactor's prepared dividend width. This is the exact
length inequality needed to rule out the alignment overflow branch.

**Divisor-alignment refactor (2026-12-17; user-build-green):**
The user confirmed the monolithic `HighBandBinaryQuotientTM2ControllerAlignRun`
implementation green. To keep controller files maintainable, the same proof
has been separated into `...AlignStacks` (typed stack snapshots and disjointness),
`...AlignSteps` (one-step TM2 equations), and `...AlignTrace` (recursive
marker-count invariants and configuration-level reachability). The original
`...AlignRun` path remains a small compatibility import facade, so existing
imports are unchanged. The user has confirmed the split full build green. The split preserves the theorem-level claim: for
`e ≤ w`, alignment consumes `w` width markers and `e` factor-length
markers, places exactly `w-e` zeroes on `sD`, stashes exactly `w` width
markers on `sNT`, and reaches width restoration. This is configuration-level
`Reaches`, not a time bound.

**Width restoration (2026-12-17; user-build-green):**
`HighBandBinaryQuotientTM2ControllerRestoreWidthSteps` proves each local
pop/push transition, while `...RestoreWidthTrace` proves arbitrary-length
reachability. Given `w` true markers on `sNT`, it empties `sNT`, restores
exactly `w` markers to `sW`, and reaches the divisor-transfer label.

**Factor-buffer-to-divisor transfer (2026-12-17; user-build-green):**
`HighBandBinaryQuotientTM2ControllerTransferDivisorSteps` proves the local
pop/push transition, and `...TransferDivisorTrace` proves arbitrary-length
reachability. For an MSB-first word `word` on `sQ`, the loop empties `sQ`,
prepends `word.reverse` to `sD`, and enters the quotient syntax-tree root.
The factor-specific corollary converts factor-save's `factorBits.reverse`
buffer back to canonical LSB-first `factorBits`, ahead of the high-order
zero padding established by alignment. The user has confirmed the full
import chain green, including the follow-up trace/update fixes. The
`...TransferDivisorRun` path remains a compatibility import facade.

The three setup phases—alignment, width restoration, and divisor transfer—are
now individually build-validated configuration-level reachability results.
They still do not supply a transition-time bound or a single composed
factor-round theorem.

**Remaining factoring-machine obligations:** the complete compiled quotient
`Reaches` simulation and its base-preserving lift are now build-validated.
`HighBandBinaryQuotientTM2PostDivision` composes that trace with all three
controller branches and is user-build-green. The core
`HighBandBinaryQuotientTM2PostDivisionArithmetic` dispatcher corollary is
also user-build-green: it derives the terminal / even / odd output cases
from the exact `encodeNat(dividend/divisor)` arithmetic theorem and proves
that quotient scratch `sQ` is empty, under the prepared source-input
contract, divisibility, a positive quotient, and an empty next-input buffer.

The prepared-word arithmetic and
`HighBandBinaryQuotientTM2SetupSourceInput` snapshot were subsequently
composed with the real setup reachability traces, actual finite minFac
execution, and arithmetic dispatcher. These modules are included in the
user-confirmed green build. The public-input theorem starts from the real
finite-machine `initList`, not a synthetic stack family.

The repeated-round loop is now closed at the configuration/reachability
level: the dispatcher exports the canonical quotient encoding, the
next-input/cofactor buffers have exact contents and orientations, all 16
quotient work stacks and every original minFac stack are reset, and the
persistent controller reloads the quotient as the next minFac input.
Strong induction then proves that the fixed combined table halts on every
positive input.

The remaining factoring obligations are the accumulator/product invariant,
canonical final output, a single-run `TM2OutputsInTime` result, and the
combined finite-TM2 transition-overhead bound. Source `Prog.cost`, the
separate restarted-call trace, and the combined transition count remain
distinct.

**Source stack invariant (2026-12-17; user-build-green):**
`HighBandBinaryQuotientTM2SourceInvariant` proves that any source
`Prog` which does not mention a stack index leaves that stack unchanged,
including across nested reads, sequences, and loops. It also derives the
loop-body non-use condition from the source `WF` predicate. This is the
controller-preservation fact needed to show that a compiled loop consumes
exactly the word specified by `Prog.loopExec`.

**Compiled-label context (2026-12-17; user-build-green):**
`HighBandBinaryQuotientTM2CompileContext` records, inductively, how each
read/sequence/loop subtree is embedded into the complete quotient syntax-tree
label type and which static continuation its exit uses. Its lookup theorem
identifies the actual global table entry with the subtree's `compileAt`
statement; the accompanying step theorem lifts the existing local
`compileAt_entry_step` to every recorded subtree occurrence. This removes
the label-table identification gap before proving whole-program
configuration-level `Reaches`.

**Loop trace composition (2026-12-17; user-build-green):**
`HighBandBinaryQuotientTM2CompileLoopTrace` proves that, assuming the
recursive true/false body traces return to the parent loop label, the actual
compiled loop consumes any finite controller word and reaches its static
exit with exactly the source `Prog.loopExec` stack result. The proof uses
`Prog.WF` to derive that each body preserves the unconsumed controller
suffix.

**Complete source-execution simulation (2026-12-17; user-build-green):**
`HighBandBinaryQuotientTM2CompileTrace` proves, by structural recursion,
that every well-formed source subtree in a valid compile context is simulated
by the *actual global quotient TM2 table*: it reaches the source
`Prog.exec` stack result at the subtree's static exit. Read branches and
sequences compose their child traces; loops use the preceding controller
trace theorem. It also specializes to `binaryQuotientProgram` at the root.
This is configuration-level reflexive-transitive reachability, not a timed
simulation, and it does not yet prove the arithmetic correctness of
`Prog.exec` or the combined factor-round machine.

**Combined-wrapper quotient trace (2026-12-17; user-build-green):**
`HighBandBinaryQuotientTM2LiftTrace` transports each source TM2 transition
through the disjoint-stack/state/label embedding into the single combined
minFac/quotient table. Its root theorem reaches the wrapper's division-return
port after the complete compiled quotient execution. This isolated-run
embedding fills all non-quotient stacks with empty words; it validates the
table/statement correspondence but does not preserve a live factor
accumulator or persistent cofactor.

**Base-preserving quotient trace (2026-12-17; user-build-green):**
`HighBandBinaryQuotientTM2LiftOver` installs the sixteen source stacks over
an arbitrary combined-machine base stack family, retaining the minFac and
four controller stacks. Its structural `stepAux` theorem proves that each
quotient instruction changes only the reserved quotient region.
`HighBandBinaryQuotientTM2LiftTraceOver` lifts the complete compiled quotient
`Reaches` trace while preserving the base stacks, and maps source halt to
the division-return port. This is the trace interface needed to compose a
quotient call inside a live factorization round. It remains untimed and does
not yet prove the factor-product/cofactor invariant or wrapper transition
overhead.

**Post-division controller composition (2026-12-17; user-build-green):**
`HighBandBinaryQuotientTM2PostDivision` composes the base-preserving
complete quotient trace with the actual terminal, even-restart, and
odd-restart controller traces. The real wrapper return state is carried
through the trace, and the non-quotient base stacks remain live.

**Arithmetic post-division dispatch (2026-12-17; user-build-green):**
`HighBandBinaryQuotientTM2PostDivisionArithmetic` derives the output
shape from the exact source arithmetic theorem under the prepared-input
contract and divisibility. A companion theorem proves that trimming empties
`sQ`. Positivity of the quotient makes the three dispatcher cases
exhaustive: `[true]`, `false :: bits`, or
`true :: bit :: bits`. The user confirmed this arithmetic-to-controller
composition green. The newer prepared-word and live setup-snapshot modules
are separate additions and still await local validation.

**Post-division state normalization (2026-12-17; user-build-green):**
The dispatcher entry traces have been generalized to arbitrary incoming
wrapper-local state. The first output-stack pop overwrites that state before
the terminal/parity test, so the real quotient return state can flow directly
into the existing terminal and nonterminal branch traces.

**Full quotient-to-dispatch composition (2026-12-17; user-build-green):**
`HighBandBinaryQuotientTM2PostDivision` composes the entire base-preserving
compiled quotient trace with the existing terminal, even-restart, and
odd-restart branch traces. Under explicit source-output shape hypotheses, it
proves a single combined-table reachability theorem from quotient entry to
halt or to the persistent restart label; the user has confirmed the full
module build green. The hypotheses also require the
next-input buffer to be empty at quotient entry and the source quotient
scratch stack to be empty at exit. This is a control-flow composition
milestone, not yet the arithmetic proof that the source output is the
canonical quotient, nor the induction establishing the factor-product/
cofactor invariant across rounds.

**Other live blockers:** the one-call minFac theorem remains a conditional
external input (machine-checked but AI-generated and not human-audited).
The high-band arithmetic/divisor-generation/quotient-update ledger is
formalized conditional on its per-call time envelope. Low/mid paper-form
accuracy adapters and aggregate error ledgers are in Lean; the actual Hiary
evaluator, cubic universal-table/precomputation cost proof, and certified
real/complex arithmetic-to-bit-operation translation are not completed.
Final global error/runtime assembly across all five regimes and the axiom
audit remain open.

**Effort-weighted progress estimate: about 49% (47–51% range).** The
analytic reduction and arithmetic ledgers are substantially more mature
than the complete executable proof. The one-table repeated-factor machine now has a halting proof; its
accumulator/product and timed-run layers remain open. The dominant remaining
engineering blocks are the concrete Hiary evaluator and global error/runtime
assembly. This is an estimate of
remaining proof effort, not a count of files or declarations.

**Status & architecture update (2026-12-16).** This roadmap supersedes the earlier lens-transfer (`hMid` / `R2`) and quartic-dual-table (`N^{5/14}`) plans. Those routes are retired: the lens identity `hMid` and `R2` cut-to-dual identification are mathematically false (`R2_high_cut_to_dual_audit.md`), the dual support cap is refuted, and the high-side Farey subtree count is $\Omega(N^{1/3})$.

**Lean module organization:** the active direct-frequency components are grouped under `DirichletDivisor/FrequencyLocalized/`; see its `README.md` for the exact module inventory and compatibility-import policy. The older `ThreeTen/` and root-level module paths now remain only for shared prerequisites and legacy analytic material.

The active $N^{3/10+o(1)}$ architecture operates directly on the column-harmonic expansion and splits harmonics $h$ into **three regimes**—**low**, **middle**, and **high**—paired with a direct evaluation for small columns and the low-side Sladkey forest for large columns (`3-10_cubic_balance.md`).

**High-band cutoff, kernel, lattice, and finite assembly (2026-12-16).** The active cutoff is `Φ(v)=Θ(v/2)-Θ(v)`, where `Θ(v)=thetaCut(3v-1)` and the support is `[2/3,2]`; the exact dyadic telescoping identity is proved. `BandWeight` proves the active Poisson identity, the exact `Fs (-1) (1/5)` transform-average identity, and `|κ(ξ)|≤(3/5)·2²⁰·exp(-(2/√6)√|ξ|)`. `BandTail` connects the actual Poisson series to the full integer lattice, specializes to column fractions `{N/a}`, identifies both rays with `κ((T/a)(N-ab))`, and translates the tail cutoff to `aU/T≤|N-ab|`. `HighBandTailRate` and `HighBandWindowCost.highBand_arithmetic_actual_columns_tail_le_inv` bound the sum of absolute omitted arithmetic tails, including the exact `a/T` prefactors, by `1/N` for all sufficiently large `N`. `HighBandWindowCost` now also proves the exact finite interior-to-ray correspondence, one-band and all-band product-fiber identities, and the full finite harmonic-side decomposition into the shared once-per-product interior sum plus signed arithmetic tails. The user has locally build-validated these additions.

---

## 1. Operating Parameters & Exponent Balance

Set the target complexity exponent $\theta = 3/10$ and choose parameters:
* **Harmonic cutoff:** $H = N^{\eta}$ with $\eta = 1/15$.
* **Block-count parameter:** $R = N^{r}$ with $r = 7/30$, giving dyadic-shell block length $K_X = \lfloor X / R \rfloor$ for $X \le a < 2X$.
* **Small-column cutoff:** $X_0 = N^{x}$ with $x = 3/10$.
* **Column / forest cutoff:** $Y = N^{y}$ with $y = 11/30$.

Every component balances at $N^{3/10+o(1)}$:

| Component | Regime / Domain | Evaluation Method | Complexity |
| :--- | :--- | :--- | :--- |
| **Low-side forest** | Columns $a > Y = N^{11/30}$ | Sladkey / Farey recursion ($m_{\text{tree}} \le P \asymp N/Y^2 = N^{4/15}$) | $N^{2/3 - y + o(1)} = N^{3/10+o(1)}$ |
| **Small columns** | $1 \le a < X_0 = N^{3/10}$ | Exact $B_2(\{N/a\})$ evaluation in $O(\log N)$ per column | $X_0 N^{o(1)} = N^{3/10+o(1)}$ |
| **Low harmonics** | $1 \le h \le (\log N)^C$, $X_0 \le a \le Y$ | Direct frequency-space summation (or quadratic polynomial absorption on length-$K_X$ blocks) | $R \cdot N^{o(1)} = N^{7/30+o(1)}$ |
| **Middle harmonics** | $(\log N)^C < h \le 2H$, with $H=N^{1/15}$, $X_0 \le a \le Y$ | Cubic Taylor split + Hiary cubic exponential-sum evaluator | $2H R \cdot N^{o(1)} = N^{3/10+o(1)}$ |
| **High harmonics** | $h > H = N^{1/15}$, $X_0 \le a \le Y$ | Smooth dyadic Poisson summation + spatial geometric series around $ab \approx N$ | $(Y/H) N^{o(1)} = N^{3/10+o(1)}$ |

---

## 2. Mathematical Specification of the Three Regimes

To prevent boundary discontinuities in Poisson summation (`3-10_band_identity_plan.md`), partition the harmonic axis $(0, \infty)$ using a smooth Gevrey partition of unity:
$$
1 = \psi_{\text{low}}(h) + \psi_{\text{mid}}(h) + \sum_{j \ge 1} \phi_j(h),
$$
where:
1. $\psi_{\text{low}}$ is supported on $[1, 2(\log N)^C]$;
2. $\psi_{\text{mid}}$ is supported on $[(\log N)^C, 2H]$;
3. Let $\Theta(v)=\texttt{thetaCut}(3v-1)$, which is $1$ for $v\le 2/3$ and $0$ for $v\ge1$, and set $\Phi(v)=\Theta(v/2)-\Theta(v)$. Then $\Phi$ is supported on $[2/3,2]$ and, for $J$ with $h\le H2^J$, $\sum_{j=1}^{J}\Phi(h/(H2^j))=1-\Theta(h/(2H))$. The residual cutoff $\Theta(h/(2H))$ is divided into the low and middle pieces.

### A. Low Modes (\(h \le L\), with \(L=(\log N)^C\)): Table-free Taylor absorption
The low-mode route is now formalized through the per-sample and per-block layer in `LowMode.lean`, `LowModeEnvelope.lean`, and `LowModeBlockLedger.lean`. For a shell block with \(K\le X/R\), \(X\ge N^{3/10}\), and \(X\le B\), the source proves
\[
\frac{hNK^3}{B^4}\le L,\qquad
\frac{hNK^4}{B^5}\le L N^{-7/30}.
\]
The cubic phase is therefore absorbed directly into a Taylor polynomial of order
\[
D_{\rm low}=56L+2(\lfloor\log_2 N\rfloor+1)=O(L+\log N),
\]
with phase-factor error at most \(2/N^2\). Crucially, the cubic table key is fixed at \(q_3=0\): the raw cubic coefficient is part of the smooth residual, so there is **no cubic rounding table and no external Hiary-style evaluator in the low regime**.

`LowModeEnvelope` extends the weighted Taylor-envelope estimate to the raw bound \(|\delta_3|\le L\). `LowModeBlockLedger` then proves the same pointwise transfer bound as the middle-band prototype,
\[
\|S_{h,B,k}-\widetilde S_{h,B,k}\|
\le \frac{4\pi+2}{N^2}(B+k),
\]
and sums it over any block prefix. The call-count estimate `low_mode_calls_le` gives
\(L\cdot\#\text{blocks}\le 3L(\log_2Y+1)N^{7/30}\), hence \(N^{7/30+o(1)}\) for polylogarithmic \(L\). This is below the target exponent.

**Low regime status (2026-12-15).** The aggregate summed-over-calls ledger (`LowModeAggregateLedger`) and its integration into the call count (`LowModeTotalCalls`) are in source. `LowModeMomentBlock` adds the exact moment expansion `lowShellTaylorBlock = e(hN/B)·∑_{m≤D} c_m μ_m(K,s;q₁,q₂,0)` with `D+1 = 672L+24\log_2N+6734`, the oracle transfer (extra error `ε·∑‖c_m‖`), and the weighted aggregate `2·#blocks·ε·Cc ≤ 1/N` under the precision budget `ε·Cc·6(\log_2Y+1)R ≤ 1/N`.

**Still open in the low regime:** (i) the low band is table-free and cubic-primitive-free, but it is *not* evaluator-free: each block still needs the quadratic prefix moments `μ_m`, `m≤D`, in polylog time (the `q₃=0` case of the middle-band cubic contract, or a classical quadratic Gauss-sum evaluator), supplied here only as the hypothesis `eval`; (ii) ~~a proof that `∑‖c_m‖ ≤ Cc`~~ — closed by `ExpTaylorMass`/`CoeffMass`/`OraclePrecision`. **Progress (2026-12-17):** `TruncatedThetaReduction.lean` proves the exact quadratic shortening identity from two Mordell difference equations; see `notes/3-10_theta_reduction_blueprint.md`.

**Low-mode completion estimate (2026-12-23): approximately 65% overall** (rough remaining-effort estimate, not a file/LOC count). The low-band analytic reduction, Taylor absorption, coefficient-mass and precision ledgers, quadratic shortening identity, concrete E/kernel/remainder approximation interfaces, normalized boundary caps, recursive theta error ledger, and division-free geometric leaf are present. The main unfinished third is the executable bit-cost closure: integer/rational input construction and operand widths, exact division/square-root costs, the complete E-stream and signed-shift kernel cost, a retained-table implementation matching the triangular coefficient ledger, and the small-τ application bound.

MordellEFixedPointCost.lean now records structural GFx.mulR counts for the actual E branches (Watson at most N²+1, entire fallback at most K²) and for the intended row-by-row coefficient/remainder-weight construction (at most 2J_r²+2J_r). The counts intentionally exclude integer arithmetic and bit widths; the coefficient-table count assumes rows are materialized once and retained. This new cost module is source-added and umbrella-registered, but awaits the user's next local build.

MordellEIntegerBitWidth.lean adds a generic natural-number binary-width calculus and derives explicit operand-width budgets for both cross-multiplication operands in the Watson selector, the numerator/denominator of the entire cutoff quotient, and the final quotient-plus-one-plus-tail cutoff. The quotient is proved no wider than its numerator. This is still a bit-width certificate, not a bit-operation-time theorem; the module is umbrella-registered and awaits local build validation.
### B. Middle Modes ($(\log N)^C < h \le 2H$): Cubic Phase Split & Hiary Evaluator
On each dyadic column shell $X \le a < 2X$ ($X_0 \le X \le Y$), partition columns into blocks $a = B + k$ of length $K_X = \lfloor X/R \rfloor$. Expand the reciprocal phase around $B$:
$$
\frac{hN}{B+k} = \frac{hN}{B} - \frac{hNK_X}{B^2} t + \frac{hNK_X^2}{B^3} t^2 - \frac{hNK_X^3}{B^4} t^3 + \mathcal{R}_4(t), \qquad t = \frac{k}{K_X} \in [0, 1).
$$
1. **Quartic remainder bound:** Since $X \ge X_0 = N^{3/10}$ and $R = N^{7/30}$, the quartic tail satisfies
   $$
   |\mathcal{R}_4(t)| \le \frac{h N K_X^4}{B^4(B + K_X t)} \ll \frac{H N}{X R^4} \le \frac{N^{1/15} \cdot N}{N^{3/10} \cdot N^{14/15}} = N^{-1/6}.
   $$
   On the Bernstein ellipse $\mathcal{E}_2$, the residual envelope $(B + K_X t) e(\mathcal{R}_4(t))$ is approximated to error $O(N^{-2})$ by a polynomial of degree $D = O(\log N)$ (`ReciprocalTaylorTail` methodology, upgraded from quadratic to cubic split).
2. **Cubic coefficient range & query budget:** Rounding the cubic coefficient $q_3 = \left\lfloor -\frac{hNK_X^3}{B^4} + \frac{1}{2} \right\rfloor$ leaves an $O(1/B)$ fractional error absorbed into the smooth weight. The magnitude of $q_3$ satisfies
   $$
   |q_3| \ll \frac{H N}{X_0 R^3} = \frac{N^{1/15} \cdot N}{N^{3/10} \cdot N^{7/10}} = N^{1/15} = H,
   $$
   and at $X = X_0$ the block length is $K_{X_0} \asymp H$. The proved uniform statement is the conservative bound $|q_3|\le 2K_X$, not the exact $|q_3|\le K_X$ required by Hiary at $\mu=1$; see R1 in `3-10_low_mid_evaluator_contract.md`.
3. **Hiary cubic evaluation (external analytic input):** `CubicShellMomentBlock` now proves the exact prefix-moment expansion of each middle Taylor block, with `D+1 = 24 log₂ N + 7694` moment queries, and proves the oracle-accuracy transfer plus its `≤ 1/N` weighted precision ledger under explicit hypotheses `eval` and `Cc`. These are interface results, not an implementation of the evaluator. The intended external primitive is Hiary's cubic exponential-sum algorithm (Theorem 2.2): an incomplete cubic sum $\sum_{k=0}^{K-1} t^r e(q_1 t + q_2 t^2 + q_3 t^3)$ with $|q_3| \lesssim K$ is evaluated to precision $2^{-p}$ in $(p + \log K)^{O(1)}$ time after an optional precomputation of size $O((1 + |q_3|)^4) = O(H^4) = O(N^{4/15}) \ll N^{3/10}$ (or directly in polylog time per query without a global table).
4. **Total middle-mode cost:** There are $\le 2H$ harmonics and $\sum_{\text{shells}} \lceil X / K_X \rceil = O(R \log N)$ blocks. At polylog time per block, the query cost is
   $$
   O\bigl(2H R (\log N)^{O(1)}\bigr) = O\bigl(N^{1/15 + 7/30} (\log N)^{O(1)}\bigr) = N^{3/10 + o(1)}.
   $$

### C. High Modes ($h > H$): Smooth Poisson Summation & Spatial Geometric Series
For each dyadic band $T = H \cdot 2^j$ ($j \ge 1$) with smooth Gevrey weight $w_T(t) = \Phi(t/T) t^{-2}$, Poisson summation in the harmonic variable $h$ gives (`3-10_band_identity_plan.md` §2 & §5):
$$
a \sum_{h \ge 1} w_T(h) \cos\!\left(\frac{2\pi h N}{a}\right)
= \sum_{b \in \mathbb{Z}} \frac{a}{T} \kappa\!\left(\frac{T(N - ab)}{a}\right),
\qquad \kappa(\xi) = \int \Phi(v) v^{-2} \cos(2\pi \xi v)\,dv.
$$
The active kernel decay is now proved in `BandWeight`: the exact average transform through \(F_{-1,1/5}\) gives
\[
|\kappa(\xi)|\le \frac35 2^{20}\exp\!\left(-\frac{2}{\sqrt6}\sqrt{|\xi|}\right).
\]
This removes the former kernel-decay bottleneck. `BandTail` proves the actual `poisson_highBandWeight`-to-full-integer-lattice identity, including the zero-argument translate exactly once, and the floor-centered two-ray tail decomposition in arithmetic `N-ab` coordinates. `HighBandWindowCost` carries this decomposition through the finite interior product fibers and signed tails across all columns and finite dyadic bands; these identities have passed the user's local build.

**Filling the spatial window and tail (with two corrections).**
1. **Central diagonal ($ab=N$):** The user has build-validated `poisson_highBandWeight_integer_lattice`, which recovers the entire integer lattice and includes the zero-argument translate exactly once. The finite interior-to-ray image and product-fiber identities preserve the central point in the ordinary product `m=N` fiber: each eligible divisor pair contributes `(a/T)κ(0)` once per band. Do not add a separately computed primal diagonal sum.
2. **Interior (including the central point $m=N$):** For each band $T\ge H$, a pair with $|N-ab|<aU/T$ has $m=ab$ in the common integer window $|N-m|\le YU/H$. There are $O(YU/H)=N^{3/10}(\log N)^2$ such integers. Factor each $m$ once, enumerate its divisors, and retain only $X_0\le a\le Y$ and the band condition $|N-ab|<aU/T$. The arithmetic design targets all retained $(a,b,T)$ in $N^{3/10+o(1)}$ time, conditional on both accepting the October 29, 2026 machine-checked result for a *single* `Nat.minFac` call and formalizing the repeated-extraction TM wrapper. The external result is [Isaac Rudich and Louis-Martin Rousseau's formalization](https://github.com/IsaacRudich/SubexponentialDeterministicFactoring) and [preprint](https://hexagonmath.org/2610.00600v1). It proves one deterministic machine for `Nat.minFac`; its README explicitly says that the complete-factorization wrapper is not formalized. In this repository, The user has build-validated the complete arithmetic cost-model additions through commit 33111e3. This includes repeated minimum-factor extraction, with loop setup/termination bounded by the divisor count; the exact Mathlib primeFactorsList recurrence and its prime-entry, product, sortedness, output-length, and divisor-cardinality contracts; divisor-expansion tree operations bounded by τ(m)(Ω(m)+1); a schoolbook O((log m)^2) bit charge for each partial product; one schoolbook binary quotient update per repeated Nat.minFac call; and the band-filtering charge. These pieces are integrated into highBand_factorization_work_eventually_balanced_log_count_of_minFac_quotient_and_divisor_bit_envelope. The user confirmed the complete repository build is green after these additions. Thus divisor-list generation and quotient-update arithmetic/bit costs are no longer open ledger items. The theorem remains conditional on a per-call Nat.minFac time envelope, and the external machine still needs to be composed with the repeated-extraction/output wrapper. The external repository proves one TM for Nat.minFac, not full factorization; its README explicitly identifies the repeated-call wrapper as unformalized. The external formalization is machine-checked but AI-generated and not human-audited: treat it as a conditional input, not an established consensus result. The prior deterministic $N^{1/5+o(1)}$ factorization bounds are not yet superseded: that comparison becomes meaningful only after the repeated-call TM composition and its time bound are formalized.
3. **Tail ($|N-ab|\ge aU/T$):** The omitted rays are expressed in exact arithmetic coordinates, and `highBandColumnBandArithmeticTail` includes the Poisson prefactor `a/T`. `HighBandWindowCost.highBand_arithmetic_actual_columns_tail_le_inv` proves that, for `U=9(log N)^2`, the sum over all columns `a≤Y` and any finite number of active dyadic bands of the *absolute values of the omitted terms* is `≤1/N` once `N≥N₀`, under `Y^30≤N^11` and `H≥N^(1/15)`. The proof uses the conservative `U/2` loss in the square-root exponent, giving the decay exponent `N^(2/3-√3+o(1))=o(N^-1)`. A sharper monotone-integral bound is optional, not a blocker. This absolute majorant is now transferred to the absolute value of the aggregate signed tail by `highBand_all_columns_arithmetic_tail_abs_le_inv`; `highBand_all_columns_harmonic_eq_product_fibers_error_le_inv` consequently gives the finite high-mode harmonic sum as the shared product-fiber sum plus an error of magnitude `≤1/N` for sufficiently large `N`.
4. **Total high-mode interior cost:** The common window count is $O(YU/H)=N^{11/30-1/15+o(1)}=N^{3/10+o(1)}$. Each integer is factored once; its $N^{o(1)}$ divisors and the $O(\log N)$ active bands per divisor leave the same exponent.
3. **Total high-mode cost:** Summing the interior windows across all dyadic scales $T_j = H \cdot 2^j$ gives a geometric series in $2^{-j}$:
   $$
   \sum_{j \ge 1} 2 L_{T_j} = \frac{Y (c' \ln N)^2}{2H} \sum_{j \ge 1} 2^{-j} = \frac{Y (c' \ln N)^2}{2H} = O\bigl(N^{11/30 - 1/15} (\log N)^2\bigr) = N^{3/10 + o(1)}.
   $$

---

## Spectral-table operation and integer-width ledger (2026-12-21; source-added, awaiting build)

`HighBandEtaSpectralBitCost.lean` now separates (i) one-time bump and
normalization samples plus the ((2L+1)\times M) signed DFT, (ii) the
(J) rational-node primitive weight table, and (iii) each new outer
frequency query. The schedule bounds (L,M,J=O((\log N)^2)) and all
precision parameters by (O(\log N)). The explicit operation model gives
cached setup (O((\log N)^5)) word operations and one new frequency
(O((\log N)^3)) word operations. Conditional on all raw integer
intermediates having (O(\log N)) bits, schoolbook bit costs are
(O((\log N)^7)) setup and (O((\log N)^5)) per query.

The module now adds actual stored-word coordinate bounds: rounded GFx
multiplication and division; exponential Horner prefixes; every real
exponential squaring prefix used by the bump; dyadic bump samples; the
bump-mass sum and reciprocal; normalized eta samples; DFT summands,
accumulators and normalized coefficients; retained Fourier and rational
endpoint phases; integration scalars; positive/negative mode products; and
the full finite support-clamped primitive accumulator. In particular, the
complete finite primitive output has coordinate magnitude at most
[
(1855+19794L)2^q,
]
under the common schedule hypotheses, and those precision hypotheses are
now discharged eventually using
`highBandEtaSpectralCompletePrimitivePrecisionContract_eventually`.

This is substantial source-level progress, but **not yet an unconditional
bit-complexity theorem**. The new module remains build-pending. The remaining
width work must bound raw numerator and denominator temporaries inside
`rdivG`, fixed-point pi/reciprocal construction, range-reduction integer
division, and outer kernel node weights/phases; turn the coordinate bounds
into explicit integer bit-length bounds; and connect cached setup and
per-query costs to the once-per-product execution count.

## Progress estimate (2026-12-21; effort-weighted refresh)

The best current estimate is **about 57–62% (central estimate 60%; refreshed 2026-12-21 evening) of
the complete self-contained deterministic N^(3/10+o(1)) formalization**.
This is an effort-weighted engineering estimate, not a theorem-coverage
statistic. The floor-grid correctness/error chain is now user-build-green;
the uncertainty is increasingly concentrated in the constructive Hiary
evaluator, the still-open bit-operation realization of the spectral tables,
and final all-regime error/runtime assembly.

| Milestone | Current estimate | What remains |
|---|---:|---|
| Analytic reduction, frequency split, small columns, low-side forest, high-band kernel/Poisson identities and arithmetic regrouping | 85–90% | Final global error/runtime assembly, evaluator interfaces, and any remaining small-column details. |
| High-band analytic/kernel, once-per-product arithmetic, and standalone certificate | **Certificate complete; subexponential minFac theorem already proved externally** | User-build-green at `c902e13`: exact small-column Bernoulli plus restricted large-column spectral pair sum, error `≤2/N`, actual repeated-factorization TM2 witness, once-per-product work, and dual-cache schoolbook bit-cost envelope `O(N^(3/10+eta))`. The companion `IsaacRudich/SubexponentialDeterministicFactoring` repository proves `Factoring.subexponentialRate`, which supplies the required one-call finite-alphabet `Nat.minFac` machine and all-`k` time bounds. The only remaining factoring task is to import/port that already-proved result into this repository's Lean 4.37 / Mathlib b19a33d build (the companion project is Lean/Mathlib 4.35). Follow-up `67a96e8` / `1209d4e` / `7eefdb5` makes one canonical materialized cache an explicit argument to the entire restricted pair batch; this follow-up is awaiting the next full build. This is the high-mode subproblem, not the global low/mid/high theorem. |
| Repeated-factorization TM2, conditional on the external single-call minFac machine | 95% | Public-input execution, halting, factor/product correctness, canonical output and C*n^(2*epsilon) timed-output theorem are build-green. The remaining factoring dependency is the explicit external minFac premise, not a local wrapper gap. |
| Low-band evaluator | **~65% overall (rough estimate); analytic/accuracy layer complete, bit-cost closure incomplete** | Close integer/rational constructor costs and operand widths, full E-stream and signed-shift kernel costs, persistent coefficient-table execution, and the small-τ application bound. MordellEFixedPointCost.lean starts the structural rounded-product ledger; it awaits local build validation. |
| Middle-band Hiary evaluator | ~52–58% (I1 branch reduced 2026-12-22; re-audited 2026-12-21 evening; rough effort estimate, not a line count) | **Done (0 `sorry`, user-build-green unless noted):** Lemmas 5.1-5.4 end to end (Euler-Maclaurin, `CubicContourShift`); Lemma 5.3 accuracy; Lemma 5.5 as bounds in every regime (`QuadAssemble`, `QuadSmallBeta`, `QuadFresnel`, `QuadCentral`: small/large beta, far, negative alpha, central/stationary-crossing); cubic saddle total error (`CubicSaddle*`); table size, off-grid Taylor interpolation, query cost, radix-two FFT row (`CubicTableSixGrid`/`Interp`/`Query`/`FFTRow`); per-block and aggregate error ledgers; the q3 half-split; weighted quadratic prefix moments from the theta evaluator (`QuadraticPrefixMoment`). **Added 2026-12-21 (source-complete, pending user build):** `QuadFresnelExact`, `QuadFresnelLinear`, `QuadOuterEval` give the exact half-line value `quadHalfLineValue alpha beta` of `int_0^inf e(alpha x - beta x^2) dx`, a finite-interval error `C/(2 beta K - alpha)`, and the replacement of the inner `x`-integral by that exact value on outer `y`-pieces (`quadOuter_replace_inner'`); details in `3-10_lemma55_evaluation_plan.md`. **Added 2026-12-21 evening (source-complete, build-green except the last few files pending a build):** the outer-piece analysis for Lemma 5.5 is structurally complete: `QuadOuterLeadingPos`/`SmoothBound`/`PosAssemble`/`NegAssemble`/`TrivialBound` (pos/neg/trivial pieces), `QuadOuterThreePiece` and `QuadOuterLinearSplit` (three-piece split at `(alpha∓g)/theta`), `QuadOuterSplitBudget` (clean budget `2K^j rate K + K^j(4/sqrt beta)(2g/|theta|)`, rate `<= 1/g` for `g^2>=beta`, balanced `g` and the final `eps/K^2` condition), `QuadOuterMainTerm` (main term `= 2 F_inf *` the (5.27) integral), `QuadAiryRecentre`, and `QuadAirySaddleBridge` (real saddle existence for positive discriminant, binomial expansion into `saddleIntegrand`s, and `airy_saddle_total`, an explicit approximation and error sum from `saddle_two_sided_error`). **Added 2026-12-22 (source-complete, pending build):** (5.27) is now an evaluation/bound lemma in all three discriminant regimes: real saddle `airy_eval_real_saddle` (`QuadAiryTails`, asymmetric three-piece with explicit `eps`, tails via `airy_tail_budget`, saddle error via `SaddleErrBudget.saddleTotalErr_le_sixth` and its piece lemmas), no real saddle `airy_no_real_saddle_bound_cut`, double root `airy_dr_three_piece`; plus `QuadOuterReflect` (substitution for `I2`). **Added 2026-12-22 later (source-complete, pending build):** the `beta <= L`, `y in I1` branch is reduced to (5.27): `QuadIbp` (IBP expansion of the inner `x`-integral in odd powers `1/D^(2r+1)` with explicit remainder `||c_R|| w / delta^(2R)`, boundary bounds, growth `||c_R|| <= (2R|beta|/pi)^R`, choice of `R`), `QuadAiryPolyWeight` (Taylor reduction of `y^j (alpha - theta y)^-r` to `int airyPhaseTerm`), and `QuadI1Assemble` (`quad_I1_full'`, `quad_I1_eps`: the weighted I1 integral equals a finite combination of (5.27) integrals up to `2 eps`, all integrability discharged). Remaining for I1 is only matching `alpha1`, `Y`, `delta` to the paper's `I1` range. **Open:** (0) feed `airy_saddle_total` the actual Lemma 5.5 parameters (`R,K,T,T',n,nE`, the `|c|R <= beta/3` regime), the no-real-saddle case (discriminant `<= 0`), and the I2 cross-term Taylor and `beta >= L` (`I4`-`I7`) branches; (1) **Lemma 5.5 is an evaluation lemma, not a bound** (read from the paper PDF 2026-12-21: arXiv 0711.5005v4 p.42-46): it says the double integral (5.21) can be *computed* to `+-A nu^k K^-2 eps`. The absolute-value files (`QuadFresnel`, `QuadCentral`, `QuadAssemble` bounds) only discard negligible regions; they do not prove Lemma 5.5. The paper's proof reduces every regime to the Airy-type integrals (5.27) `int_0^D y^u e(c y^3 + eta4 y^2 + eta3 y) dy` (then evaluated as in section 4.3, which is what `CubicSaddle*` / `saddle_total_error` appear to cover): case `beta <= L` by Taylor in `x^2` and the sets `I1`/`I2` of (5.23); case `beta >= L` by splitting `y` into `I4` (stationary point in `[0,w]`) and `I5 = I6 u I7`, rotating the `x`-contour by `pi/4`. None of that reduction is formalized yet; (2) Lemma 5.6 tail assembly (`quad_tail_le` exists, the `x -> infinity` incomplete-Gamma/Fresnel step and its reduction to `O(nu)` quadratic sums do not); (3) the end-to-end Theorem 2.2 statement tying the lemmas into one evaluator with error `2^-p`; (4) correctness of the table entries at grid points and certified fixed-point arithmetic; (5) bit-cost proof (the cubic cost model is still a hypothesis in `CubicBalance`). The earlier 10-15% figure undercounted work done since 2026-12-17. |
| End-to-end theorem and axiom audit | 10–15% | Combine small columns, low/mid/high modes and the Sladkey forest into one error budget and runtime theorem; audit all remaining paper-form and external hypotheses. |

The repeated-factorization machine is essentially complete under its
explicit external single-call minFac premise. Its public input, termination,
decoded output, product correctness, timed-output theorem, and direct
machine-to-window bridge are green. The analytic Fourier/trapezoid/pair-budget
and arbitrary-real spectral floor-grid/error chain are now user-build-green,
including the O(N^(-3)) uniform kernel remainder and O(N^(-2))
dyadic-interior replacement. The principal high-mode gaps are to validate the new operation-count
module, prove the binary bit-width contract for every integer intermediate,
and connect the amortized DFT/reciprocal/phase-table and per-query costs to
the global regime runtime.

Thus the mathematical reduction and high-band arithmetic accounting are
much further along than the entire executable proof. The dominant remaining
risk is the actual Hiary evaluator; global regime assembly is the other
large cross-cutting task. Tau Ceti may reduce implementation effort, but
does not make the evaluator a small final patch.

**Progress-denominator warning:** the repository contains many finished
shared prerequisites and retired routes. Percentages above estimate the
remaining proof/engineering effort for the stated N^(3/10+o(1)) target,
not the fraction of source files, lines, or declarations completed.

## 3. Lean Formalization Status: What Carries Over vs. What Changes

### Build-Validated Core (Keep & Reuse Directly)
* **Arithmetic, $B_2$ Fourier, & Smoothing Core (`Hyperbola.lean`, `FourierB2.lean`, `BoxSplineFourier.lean`):** Exact first-Riesz-mean reduction, $B_2$ expansion for $a < X_0$, and frequency-space grouping (`OscRegroup.oscTrunc_regroup`) are green and unchanged.
* **Low-Side Forest (`Sladkey/*`, 217 modules):** Validated for $m_{\text{tree}} \le P$. With $P = \lfloor N / Y^2 \rfloor = N^{4/15}$, the low-side forest runs in $N^{1/6}\sqrt{P} N^{o(1)} = N^{3/10+o(1)}$ and requires **no** `R2` cut-cell transfer.
* **Position-Window & Cost Accounting (`CorrWindow.lean`, `CostPlan.lean`, `Exponents.lean`):** `CorrWindow` already formalizes divisor summation over $|N - m| < L$ with cardinality $\le 2L + 1$. `CubicBalance.lean` (`cubic_balance_exponents`) already verifies the $(1/15, 7/30, 3/10, 11/30)$ exponent arithmetic.
* **Global Stationary Symbol (`GlobalSymbol*.lean`, `EndpointAlgebra/*`):** Validated through `5b871c8` (including `fc9cfaa`, now covered by the user's full-build confirmation); remains available for smooth remainder/tail bounds where needed, though no longer bottlenecked by the quartic dual table.

### Retired / Superseded Modules (Do Not Extend)
* `3-10_lens_partition.md`, `3-10_lens_cap_attack.md`, `3-10_lens_direct_poisson.md`, and the `R2` cut-cell transfer (`R2_high_cut_to_dual_audit.md`).
* Quartic dual table key-counting at $M = N^{5/14}$.

### Historical active-formalization queue (snapshot from 2026-12-16; live machine queue is summarized above)

1. **High-band kernel: complete.** `BandPartition.highThetaBand_partition` proves the finite dyadic identity; the transition-plus-bands and weighted finite-harmonic partition theorems make the frequency split explicit. `BandWeight` proves support, C² regularity, scaling, per-band Poisson summation, the exact F_{-1,1/5} transform-average identity, and the stretched-exponential bound for kappa.

2. **High-band interior/tail split and finite assembly.**
   * The user has build-validated the actual Poisson-to-full-lattice `HasSum` bridge (`highBand_kernel_poisson_pair_hasSum`, `poisson_highBandWeight_integer_lattice`). The zero-argument translate is included exactly once.
   * The actual column fraction is `alpha_a={N/a}`. For `T_j=H*2^(j+1)`, the floor-centered rays are exactly the arithmetic kernel values `kappa((T/a)(N-a*b))`, and the omitted-tail cutoff is exactly `a*U/T <= |N-a*b|`. The common interior radius is `Y*U/H`; every interior translate has `b>0` whenever `Y*U/H<N`.
   * `highBand_column_arithmetic_lattice_tail_le` rewrites both rays and their cutoff in `N-a*b` coordinates. `highBand_arithmetic_actual_columns_dyadic_tail_le` sums the actual arithmetic tails over all columns and finite active dyadic bands, with envelope `(Y^2/H)*K(U)`. `HighBandWindowCost.highBand_arithmetic_actual_columns_tail_le_inv` composes this with `HighBandTailRate` and proves `<=1/N` beyond its explicit large-N threshold.
   * `CorrWindow.windowPairSet` / `windowProductSet` group finite divisor pairs by their product with exact fiber size `dYX(Y,X,m)`. Every positive interior translate and every central divisor pair `a*b=N`, `a<=Y`, is in this finite pair set. The central integer `N` lies in the common factorization call window.
   * `HighBandWindowCost.highBand_factorization_calls_le_balanced` proves `#calls<=N^(3/10)*(18(log N)^2+1)` from `Y^30<=N^11` and `H>=N^(1/15)`. Thus factorization calls are once per product, not once per divisor pair or dyadic band; the exact `dYX` fibers recover the pairs afterwards.
   * `BandPartition.highBand_transition_plus_bands_eq_one` and `HighBandWindowCost.highBand_weight_partition` / `highBand_finite_harmonic_weight_partition` prove that the middle-transition weight plus the finite high-band weights is exactly `h^-2` on every finite harmonic interval covered by the last dyadic scale.
   * `highBand_column_poisson_identity_on_support` uses canonical support endpoints `floor(2T/3)` and `ceil(2T)`. `highBand_column_finite_dyadic_poisson_identity` and `highBand_all_columns_finite_dyadic_poisson_identity` package all active bandwise Poisson identities into one exact finite multi-column identity.
   * **Build-validated finite assembly (2026-12-16):** `highBand_band_interior_pairSet_eq_ray_image` is the exact bijection between the two finite ray prefixes and the band-specific positive divisor-pair set. `highBand_band_interior_weighted_sum_eq_ray_prefixes` gives the weighted one-band identity; `highBand_band_ray_prefixes_eq_product_fibers` and `highBand_all_bands_ray_prefixes_eq_product_fibers` regroup it by the same `highBandFactorizationCalls` window for every band. Finally, `highBand_all_columns_lattice_eq_product_fibers_add_arithmetic_tails` and `highBand_all_columns_harmonic_eq_product_fibers_add_arithmetic_tails` give the exact signed interior-plus-tail decomposition, with the central `m=N` fiber included normally.
   * **Build-validated signed-tail transfer (2026-12-16):** `highBand_column_band_arithmetic_tail_abs_le` transfers the raywise absolute majorant to each signed column/band tail; `highBand_all_columns_arithmetic_tail_abs_le_inv` gives the aggregate signed tail bound `≤1/N`; and `highBand_all_columns_harmonic_eq_product_fibers_error_le_inv` packages the finite harmonic sum as the once-per-product fiber sum plus an error of magnitude `≤1/N`.
   * **Build-validated product-window input interface (2026-12-16):** `highBand_factorization_call_mem_interval` proves `0<m<2N` for every common-window input once the radius is below N. `highBand_factorization_call_tau_eq_prime_product` records Mathlib's exact formula `τ(m)=∏_{p∈m.primeFactors}(m.factorization p+1)`. `highBand_factorization_call_rpow_envelope` transports a pointwise `C m^ε` bound to the uniform `C(2N)^ε` bound needed by the balanced ledger. The user has now build-validated commit `cdc7073`.
   * **Build-validated complete arithmetic/bit-cost model (2026-12-16).** The per-product ledger now includes repeated Nat.minFac calls, the exact primeFactorsList output contract, divisor-expansion tree operations and schoolbook partial-product bit costs, one binary quotient update per extraction, and all finite-band filters. These are integrated into one eventual balanced work theorem; the user confirmed the complete repository build is green through commit 33111e3. Do not list divisor-list bit generation or quotient updates as outstanding. The remaining distinction is between this verified arithmetic cost model and a concrete composed TM implementation.
   * **Single-call minimum-factor exponent bridge (build-validated through 99c681d).** Commits f08dc2d and aed0c88 add HighBandSubexponentialBitTime, identify Mathlib's binary encodeNat length with Nat.size, prove Nat.size(m)=Nat.log 2 m+1 and 2^Nat.size(m)≤2m, derive the pointwise C_ε m^ε machine-time envelope, and instantiate the existing high-band arithmetic work theorem with that encoded cost. Commit 99c681d fixes the real-power coercion details. The user confirmed the full repository build is green through 99c681d. This closes the analytic conversion from the external bit-length statement to the arithmetic-ledger input, conditional on the external theorem.
   * **Current high-band machine gap (2026-12-16).** The one-call finite lift, lifted restart trace, and persistent four-phase restart controller are user-build-green. The arithmetic high-band ledger remains conditional on accepting the external AI-generated, not human-audited single-call `Nat.minFac` theorem; it does not itself produce one repeated-call TM2. The quotient source routine has now passed the following local-build checkpoints: `HighBandBinaryQuotientSpec` (digit/stream arithmetic and canonical `encodeNat` output), `HighBandBinaryQuotientPass` (fixed-width subtract/borrow invariant and zero shifted-out bit), `HighBandBinaryQuotientExec` (body, recursive pass loop, finish, selection, stream and whole-long-division execution), and `HighBandBinaryQuotientComposition` (the long-division and trimming phases compose to the canonical quotient output, with exact division correctness under `d ∣ n`). The source-cost chain is also build-green through `HighBandBinaryQuotientStreamCost`: structural loop bounds, move/clear and subtract-pass costs, one digit at most (14w+10), and the stream at most (n(14w+12)+1). The user has now confirmed a green build for `HighBandBinaryQuotientLongDivisionCost.lean` (including the width-copy and zero-remainder stack-invariant fixes); the complete setup + zero-fill + stream + dividend-restore bound is `n(14w+14)+7w+5`. The user has now confirmed a green build for `HighBandBinaryQuotientStripCost.lean`: the seen-marker invariant gives the `7n+2` trim/reversal bound and the complete `binaryQuotientProgram` source-cost bound `n(14w+21)+7w+7`. New module `HighBandBinaryQuotientPersistentLayout.lean` reserves sixteen disjoint Boolean quotient stacks alongside the four persistent-controller stacks, proves finite alphabets for the expanded layout, and embeds the abstract source stack family into those reserved slots. This layout/interface module is awaiting local build validation; it does not yet compile the source instructions to TM2 transitions. The remaining machine work is to build that finite instruction simulation, connect its quotient buffer to the fixed controller, add the cofactor-one terminal branch, and prove the global factor-accumulator invariant plus one-run time theorem.


5. **End-to-end error and scale ledger.** The high-band once-per-product arithmetic model is build-validated through commit 33111e3, and the user has confirmed de4decf (ceil/floor cubic subblock coefficient bounds) in a green full build. The single-call subexponential bit-time to m^ε conversion and its instantiation in the high-band ledger are build-validated through 99c681d. The remaining global assembly is to combine high-mode interior/tail, the low/middle evaluator errors and runtimes, small-column ($a<X_0$), and the Sladkey low forest into one error bound $\le1/N$ and total deterministic runtime $N^{3/10+o(1)}$. The repeated-call TM composition and low/middle evaluator implementations remain open.


**Low/middle evaluator contract and Hiary implementation status (2026-12-16).** `CubicHalfRecombine.lean` and `LowMidEvaluatorBridge.lean` close the Lean-side coefficient, phase, endpoint, conjugation, and error-ledger adapters. The evaluator implementation remains external. A new audit in `notes/3-10_hiary_formalization_plan.md` reads the actual Hiary quadratic/cubic algorithm structure: the quadratic evaluator requires saddle/contour/remainder analysis and a recursive bit-precision proof; the cubic evaluator additionally requires a two-phase transformation, higher-degree phase families, a universal multidimensional precomputation table, interpolation, and FFT. The paper’s table is shared over admissible parameter families for fixed scale/precision parameters, so the shell-dependent precomputation balance `sum_X K_X^(4 μ_X) = N^(4/15+o(1))` is plausible from the actual coefficient range; the exact Lean parameter-bound and table-cost proof is still open. Deterministic bit-operation implementation of real/complex arithmetic is also open. The new note estimates 41k–80k lines of specialized evaluator/integration Lean source, excluding any required port of the roughly 36k-line minFac proof and the still-open repeated-call wrapper.


## Binary-quotient execution update (2026-12-16)

The user has confirmed a green full-repository build through commit
`8e06b0e`. This validates the exact `bodyDiv` execution equation, the
recursive `Prog.loopExec` theorem realizing `highBandBinaryPassSpec`,
and the execution semantics of the shared `move` and `clear` stack
primitives.

The selector, complete restoring-division digit, stream semantics,
whole-long-division execution, and canonical output-trimming composition
have since all been confirmed in green local builds. In particular,
`HighBandBinaryQuotientComposition` proves the complete source program
outputs the exact canonical `encodeNat` quotient under the divisibility
hypothesis and leaves zero remainder. The remaining quotient-source work
is the cost proof and its later compilation into the persistent finite TM2.



## Quotient-source, cost, and controller-layout checkpoint (2026-12-16)

The user confirmed green full-repository builds for the quotient
specification, subtract/borrow pass, exact execution, canonical output
composition, and source-cost chain through the full quotient routine.
Complete binary long division costs
\[
n(14w+14)+7w+5,
\]
and quotient reversal plus leading-zero trimming costs
\[
7n+2.
\]
The combined source-program theorem is now build-validated:
\[
\operatorname{cost}(\texttt{binaryQuotientProgram})
\le n(14w+21)+7w+7.
\]

Commits `0c6e6c0`, `516c73e`, and `5a84bf0` add and refine
`HighBandBinaryQuotientPersistentLayout.lean`. It expands the persistent
minFac wrapper's four auxiliary stacks with sixteen disjoint Boolean
quotient stacks, proves finiteness of every alphabet in the enlarged lifted
stack family, embeds a source-level quotient stack family into the reserved
slots, proves source-stack updates commute with that embedding, and proves
disjointness from both the four controller buffers and every embedded
minFac stack. The aggregator import and README inventory are in `2a3d728`
and `06f760b`. The user has confirmed a green build for this layout/interface module.

Commit `b4d1dee` adds `HighBandBinaryQuotientTM2Compiler.lean`. It gives
every syntax-tree occurrence a label in the recursively finite type
`ProgNode p`, then compiles each source node into a TM2 statement. Source
`push` becomes TM2 `push`; source `read` becomes `pop` plus a three-way
`Option Bool` dispatch; source `seq` is wired by a direct continuation jump;
and source `loop` becomes controller `pop` plus true/false body dispatch,
with both body exits returning to the loop-head label. This avoids any
unbounded runtime continuation stack. The fixed table for
`binaryQuotientProgram` uses `Fin 16` Boolean stacks and finite local state
`Option Bool`. The aggregator and README updates are `6c36510` and `7ee72a7`.
This first compiler-table module awaits local build validation.

Important distinction: the statement table is not yet the full compiler
correctness theorem. The next proof is to relate one TM2 step at each syntax
label to the corresponding source-program transition, then prove the
multi-step simulation (including nested loops), quantify the extra control
jumps, and connect the finite quotient stacks to the persistent minFac
controller. After that come the cofactor-one terminal branch, global
factor-accumulator invariant, and single-run time theorem. Reuse the already
validated minFac single-call lift, restart trace, and persistent
input/factor-buffer controller.

## Combined quotient/controller table checkpoint (2026-12-17)
The user has now confirmed a green full-repository build for the quotient
statement-lift simulation in `HighBandBinaryQuotientTM2Lift.lean`
(through commit `e1c0b84`). This proves the one-`stepAux` correspondence
for each source TM2 statement constructor after embedding its sixteen Boolean
stacks into the reserved quotient region.

A new integration layer, `HighBandBinaryQuotientTM2ControllerLift.lean`,
has since been added. It reuses the canonical enlarged stack alphabet,
embeds the four-phase persistent controller's stack indices, labels, and
finite local states into the quotient layout, and combines three regions in
one fixed statement table: the original minFac table, the persistent
controller, and the compiled quotient table. The minFac return label is
explicitly the factor-save phase `(true,false)`; the quotient return label
is the next-input-load phase `(true,true)`.

The newest source commits add `highBandMinFacQuotientFinTM2`, its
all-stack finite-alphabet theorem, the public input/output stack declaration
(original minFac input and factor accumulator), and an embedding of complete
persistent-controller configurations into the enlarged configuration space.
These additions are **awaiting the next user local build**; do not report them
as build-validated yet. The README module inventory has been updated.

**Still not a complete repeated-factorization machine.** The combined table
contains the quotient code, but the controller does not yet call it. The next
implementation layer must: (i) convert the persistent dividend to the
quotient program's MSB-first `sNR` stack while creating width markers `sW`;
(ii) copy the latest saved minFac factor from the delimited factor accumulator
to the LSB-first, width-padded `sD` stack while restoring the accumulator;
(iii) launch the quotient routine and transfer its canonical quotient output
to the next-input buffer in the reverse order expected by the existing loader;
and (iv) restore the minFac state and restart. Then prove the cofactor-one
exit, factor-accumulator invariant, and single-run transition/time bound.
Keep source `Prog.cost` and TM2 transition time separate throughout.

## Quotient dividend setup phase (2026-12-17)
The combined table's wrapper-label type now has a dedicated finite setup
label, `quotientPrepareDividendLabel`. Controller transitions from both the
initial restore phase and the later input-load phase that target the minFac
main label are intercepted and routed through this setup label.

`quotientPrepareDividendStmt` is now in source. Each transition pops one
symbol from the persistent-cofactor stack, maps the embedded input alphabet
back to Bool, pushes that bit to the quotient dividend stack `sNR`, and
pushes one marker to `sW`. Since the persistent cofactor is stored
LSB-first, these pushes reverse it to the MSB-first orientation required by
`HighBandBinaryQuotientInput`. On exhaustion it pushes one leading zero and
one additional marker, making the quotient width one greater than the
cofactor's encoded bit length; this is intended to establish the strict
half-width divisor bound. It then reloads the minFac initial internal state
and jumps to the minFac main label.

These latest label-extension and setup-statement commits
(`a8b276f`, `0e512f8`, `98ddeea`, `4747bd1`) are **awaiting the next
user local build**. The setup stack is deliberately consumed: after division,
the quotient-transfer phase must rebuild the persistent cofactor and the
reverse-ordered next-input buffer before the existing loader restarts minFac.

This is only the dividend/width preparation half of the call setup. The
minFac factor is not yet copied into `sD`; the factor-save phase does not yet
dispatch to the quotient root; quotient output is not yet transferred; and
the cofactor-one exit, cleanup, global factor invariant, and single-run time
bound remain open. Do not describe the repeated-factorization loop as
implemented.


## Quotient factor-save, divisor alignment, and call-site wiring (2026-12-17)

The combined TM2 table now overrides the persistent controller's factor-save
phase. It streams each symbol from the minFac output stack both into the
existing delimited factor accumulator and, through the output alphabet
equivalence, into the quotient's Boolean scratch stack `sQ`. It also records
the factor bit length on `sCNT`. On exhaustion it writes the factor delimiter
and enters divisor alignment.

The wrapper-label setup region has been enlarged to four finite phases:
dividend preparation, divisor alignment, width-marker restoration, and divisor
transfer. Alignment consumes `sW` and `sCNT` in parallel: matched positions
are stashed on `sNT`, while excess width becomes high-order zero padding on
`sD`. The width markers are restored from `sNT`; then the saved factor bits
are moved from MSB-first `sQ` to LSB-first `sD`. The final setup transition
loads the clean quotient-local state and enters the quotient syntax-tree root.

This arrangement leaves `sCNT`, `sNT`, and `sQ` empty at quotient entry, as
required by the source program's initial-stack contract. It assumes the
mathematical invariant that the minFac output factor is no larger than the
current cofactor; an overflow branch halts rather than running division with
a truncated divisor.

Commits `54858cc`, `b770dd7`, and `bc96d54` implement the finite labels,
factor-save/divisor setup, and documentation. These changes are **awaiting
the next user local build**. The quotient routine now has an actual call site,
but this is still not a repeated-factorization machine: quotient output has
not yet been copied into the next-input buffer or persistent cofactor, the
old quotient work/result stacks have not been cleaned for another round, and
the cofactor-one terminal test, global factor invariant, and whole-run time
bound remain open. In particular, the quotient source restores `sNR`, `sW`,
and `sD`, and leaves its remainder on `sR`; those stacks must be cleared
appropriately after output transfer before another setup pass.


## Combined quotient/restart controller: green-build refresh (2026-12-17)

The user confirmed `lake build` is green through commit `52df7c4`. This
checkpoint supersedes the earlier pending/awaiting-build statements in the
quotient setup and factor-save sections above.

The current fixed wrapper table has the following call path:

1. The original minFac halt is redirected to factor capture. Each output symbol
   is appended to the delimited factor accumulator, copied as a Boolean bit to
   `sQ`, and counted on `sCNT`.
2. Dividend preparation consumes the persistent cofactor into MSB-first
   `sNR` and creates `sW` width markers, including one leading zero bit.
3. Divisor alignment consumes width and factor-length markers in parallel,
   stores the consumed width markers on `sNT`, pads high divisor positions
   with zeroes on `sD`, restores `sW`, and transfers the factor bits into
   the LSB-first divisor representation.
4. The compiled quotient program runs in the same finite table. Its halt
   return is directed to quotient-output dispatch.
5. The dispatcher distinguishes the canonical one-word quotient `[true]`
   from every other positive canonical quotient. For a nonterminal quotient,
   it prepares the next-input buffer and a second bit copy, restores the
   persistent cofactor in LSB-first order, clears `sNR,sW,sD,sR,sSEEN`, 
   and jumps to the persistent loader. For quotient one, terminal cleanup
   drains `sNR,sW,sD,sR,sSEEN,sQ` and the next-input buffer, resets the
   wrapper-local state, and halts with the factor accumulator designated as
   output.

The wrapper label type is now
`Sum (Bool × Bool) (Sum (Fin 19) (ProgNode binaryQuotientProgram))`.
The global table includes the original minFac labels, four persistent
controller phases, nineteen finite setup/return/cleanup phases, and all
quotient syntax labels. The finite setup dispatch is exhaustive.

**What this build does establish:** all declarations elaborate together,
all stack alphabets of the combined machine are finite, and the source
quotient compiler's one-statement simulation is available from the earlier
green checkpoint. **What it does not establish:** no semantic theorem yet
shows that these newly written wrapper phases implement their intended
multi-step stack transformations; no theorem composes the actual quotient
TM2 execution with the minFac restart trace; no global factor-accumulator
invariant, canonical factor-list output theorem, or full-machine
`TM2ComputableInTime` bound has been proved. Those are the next proof
milestones, not details to infer from the finite table alone.


## Quotient-one terminal branch composition (2026-12-17)

The user confirmed a green build for the named-label controller dispatch and
the complete terminal cleanup chain. The chain theorem
`highBandMinFacQuotientTerminalCleanup_reaches` clears
`sNR,sW,sD,sR,sSEEN,sQ`, drains `nextInputBuffer`, restores the wrapper's
initial local state, and reaches halt.

The next module, `HighBandBinaryQuotientTM2ControllerTerminalBranch.lean`,
now composes that chain with the preceding quotient-one dispatcher step.
Its theorem `highBandMinFacQuotientTerminalBranch_reaches` assumes the
canonical output stack is `[true]`, the temporary `sQ` and next-input
stacks are empty, and gives the exact first transition and its resulting
snapshots. It proves that the dispatcher writes `[true]` to `sQ` and one
symbol to the next-input buffer, leaves the other five cleanup stacks
unchanged, and then invokes the full terminal cleanup chain to halt.

The user has since confirmed this module and its aggregator import
green. Thus the quotient-one branch is now configuration-level closed from
the output-dispatch configuration through halt. This still does not prove
that the quotient program reaches that dispatch configuration, nor the
nonterminal restart branch. The current nonterminal loop and cleanup
additions are recorded in the authoritative live checkpoint at the top of
this roadmap and await their next local build.

## Historical single-table repeated execution and termination (2026-12-19; superseded by the timed decoded-output results below)

The user confirmed a green build through
`HighBandBinaryQuotientTM2Halting.lean`, imported by
`FrequencyLocalized.lean`.

- `HighBandBinaryQuotientTM2InitialInput` executes the initial controller's
  copy/restore from the real finite-machine `initList` configuration and
  derives the first `QuotientMinFacCallStart`.
- `HighBandBinaryQuotientTM2RestartIteration` proves both nonterminal
  branches reset all 16 quotient stacks and all original minFac stacks. It
  also exports the exact quotient encoding, next-input buffer word, and
  canonical persistent-cofactor word.
- The reload trace starts from the actual combined restart state, drains the
  next-input buffer, restores the next minFac input, and returns to dividend
  preparation.
- `quotient_nonterminal_port_halts` proves termination from every clean
  restart port by strong induction on the pending cofactor (q). A
  nonterminal round replaces it by (q/\operatorname{minFac}(q)), strictly
  below (q).
- `highBandMinFacQuotient_halts` starts at the actual public initial
  configuration and proves that the single fixed combined TM2 reaches
  `final.l = none` for every positive input.

This historical checkpoint closed repeated execution and halting only.
Output correctness, timed execution and the single-run `TM2OutputsInTime`
witness were subsequently completed; see the user-confirmed green
`HighBandBinaryQuotientTM2TimedCorrectness.lean` and
`HighBandFactorizationMachineBridge.lean` checkpoints above.

## Factor-round composition and global-state bridge (2026-12-18; user-confirmed green)

The user has confirmed a green build through the factor-round composition,
including the extension from quotient-local Option Bool to the actual global
minFac return state.

The theorem quotientSetupAtDivision_reaches_quotientRoot composes the four
configuration-level controller traces in the live combined table: factor-save,
divisor alignment, width restoration, and divisor transfer. It ends at the
actual compiled quotient syntax-tree root over the live wrapper stack family.

The theorem quotientFactorRound_reaches_postdivision_of_dvd continues through
the arithmetic quotient result and exact output dispatcher. Under the explicit
HighBandBinaryQuotientSetupStart boundary, factor-divides-cofactor, and
positive-quotient hypotheses, it gives the actual terminal, even-restart, and
odd-restart outcomes with their exact stack snapshots.

Validation: user-confirmed green.

## Actual minFac-call bridge into factor-round (2026-12-18; user-confirmed green)

HighBandBinaryQuotientTM2MinFacCall.lean is imported by FrequencyLocalized.lean.

The key results are:

- quotientMinFacStacksOver and quotientMinFacCfgOver embed the original
  minFac machine over an arbitrary live auxiliary stack family, preserving
  persistent cofactor, factor accumulator, and quotient work stacks.
- quotientMinFacStmt_stepAux_over and quotientMinFac_step_original_over
  prove the instruction and single-transition simulation.
- quotientMinFac_iterate_minFac_over lifts the complete contract-provided
  finite execution into the combined table.
- quotientMinFacCall_evals_in_time_over preserves exactly the external
  minFac time budget; wrapper copying and division costs remain separate.
- quotientMinFacCall_reaches_setupStart derives the minFac-return setup
  contract from dividend preparation plus an actual minFac run.
- quotientMinFacCall_reaches_factorRound composes that execution with the
  quotient factor-round proof.

The user has confirmed the build green through this module.

## Historical public-input first-round checkpoint (2026-12-18; superseded by the 2026-12-20 timed result)

HighBandBinaryQuotientTM2InitialInput.lean is imported by FrequencyLocalized.lean.

The module now composes the actual initial controller and first factor round:

- persistentCopyInput_reaches and persistentRestoreInput_reaches iterate the
  existing controller step equations. The public input is copied to scratch,
  then restored byte-for-byte to the embedded minFac input while a separate
  persistent-cofactor copy is created.
- quotientInitialRestore_reaches starts at the actual finite-machine
  Turing.initList configuration and reaches dividend preparation. It certifies
  that the copy scratch and next-input buffers are empty and every non-input
  original minFac stack is empty.
- highBandMinFacQuotient_reaches_firstFactorRound constructs the exact
  QuotientMinFacCallStart base from that public-input execution, identifies
  the complete live stack family, and invokes the minFac/quotient round.
  Thus the first round no longer assumes an externally prepared cofactor.
- persistentLoadInput_reaches and
  persistentLoadInput_reaches_in_combined_table prove the complementary
  restart-side load loop: the next-input buffer is drained, its word is
  reversed onto the minFac input stack, and the routed main-label return
  enters dividend preparation.

The next repeated-round bridge is now narrower. We still need to prove that
the complete nonterminal restart snapshot leaves every quotient work stack in
the exact reset state required by the next QuotientMinFacCallStart; then compose
that snapshot with the load-input trace and the next minFac/quotient round.
The accumulated-factor/current-cofactor product invariant, canonical
factor-list output, and combined TM2 time bound remain open.

Historical validation note from 2026-12-18: this section predates the timed
public-input-to-halt theorem. Its former build-pending status is superseded
by the user-confirmed green baseline above.
Keep the previous completion estimate unchanged until the next local lake
build passes.

**Public-input total-time envelope (historical source-added checkpoint; superseded by the user-confirmed green timed decoded-output result above):**
`InitialFactorizationTime` now exposes `extraSteps <= 2(L+1)+5B(L+1)+10` for the first
public round (via the exact even/odd/terminal dispatcher suffix bounds). `TotalTime` adds
`quotientInitialRoundBudget_le`, `quotientInitialRoundBudget_rpow_envelope`, the generic
`quotientInitialFactorization_halts_evalsInTime_le_real`, and
`quotientInitialFactorization_halts_evalsInTime_rpow_envelope`: under
`HighBandSubexponentialBitTime M.machine.time`, for every `n>0` the public-input execution
halts (`final.l = none`) in at most `C*n^(2*epsilon)` steps. The later timed-correctness
module identifies this endpoint with the decoded accumulator/product endpoint and packages
the result as a genuine `TM2OutputsInTime` witness.


## Spectral schedule OOM follow-up (2026-12-21)

The user reports that compiling
`HighBandEtaSpectralBitCostSchedule` still terminates the `lake build`
process for memory exhaustion after the prior recursion-depth workaround.
The previous `omega` closure was therefore not a safe fix: it presented
the fully expanded setup/query/Taylor cost expressions to arithmetic
automation, which can itself cause severe elaboration and memory growth.

Commits `3e0a114` and `e29c14a` replace that closure with a small generic
Nat lemma in `HighBandEtaSpectralBitCostOps`. The lemma composes two
inequalities using only associativity/commutativity on six opaque Nat
variables; the schedule theorem now applies it directly to the already
proved setup-plus-Taylor bound and query bound. This keeps the large
spectral cost expressions out of both `omega` and recursive simplification.
The frozen `HighBandEtaSpectralBitCost.lean` is unchanged.

This is a targeted attempt to remove the likely elaboration hotspot, not
a claim that OOM is resolved. Await the user's single-target build result.
If it still OOMs, next isolate the scheduled theorem's imports and elaboration
in a minimal module, then split its dimension/precision instantiation from
the cost-bound composition. Do not increase recursion/heartbeat limits as
a substitute for reducing elaboration pressure.


## Spectral schedule import-graph reduction (2026-12-21)

The user confirmed that the previous opaque-arithmetic-lemma change did not
stop OOM in `HighBandEtaSpectralBitCostSchedule`. Inspection identified the
remaining import edge: Schedule publicly imported
`HighBandEtaSpectralBitCostParameters`, which imports
`HighBandEtaSpectralBitCostPrimitive`, then DFT, Arithmetic, FloorGrid,
and the 2,246-line `HighBandEtaSpectralParameterSchedule` with its analytic
kernel/quadrature dependencies. None of that analytic evaluator machinery
is needed to prove the abstract Nat cost composition.

Commits `dc6b2d8` and `9d03b10` remove this dependency from the schedule
module. Schedule now imports only the generic bit-cost module and states
the setup/query/Taylor composition theorem in terms of explicit natural
parameters plus their dimension/precision inequalities. The concrete
schedule instantiation (dimension bounds, precision bounds, actual grid,
cutoff, node count, and certified word-width constant) has moved into
`HighBandEtaSpectralBitCostCertified`, which already imports the dimension
ledger and its parameter/evaluator dependencies. This changes the import
DAG at the OOM target rather than merely changing tactics.

The frozen `HighBandEtaSpectralBitCost.lean` remains untouched. These
commits are source-level changes only; the user must run the module build
before this OOM can be considered resolved. Next validation:
`lake build DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralBitCostSchedule`,
then the Certified target, then full `lake build`.


## Lightweight spectral schedule notation repair (2026-12-21)

The user tested the import-graph refactor and reported that the now-minimal
Schedule module lacked the Mathlib notation/linter environment previously
provided transitively by the analytic Parameters import. In particular,
`ℕ` was no longer elaborating as the same `Nat` type used by the cost
definitions, producing cascading missing-instance and type-mismatch errors;
the Mathlib whitespace-linter option was also not registered.

Commit `cff478f` repairs the lightweight module without restoring the
heavy import: its generic theorem now uses core `Nat` explicitly, and the
unavailable `set_option linter.style.whitespace false` line is removed.
No cost theorem, numerical coefficient, or analytic import was added. This
is a source-level correction only; the Schedule target still needs a fresh
local build.

## Spectral certified-wrapper recursion-depth repair (2026-12-21)

The user reports that the lightweight
HighBandEtaSpectralBitCostSchedule target now compiles far enough for the next target,
HighBandEtaSpectralBitCostCertified, which fails at its final proof closure
with maximum recursion depth. The cause is the concluding
`dsimp [S, B] at hcost ⊢`: it eagerly unfolds the local scale and dimension
aliases throughout the large concrete cost expression. That normalization
is unnecessary because the local aliases are definitionally equal to their
underlying expressions.

Commit `1e4ef1f90922aa8f8af34f3f762dc3d2fdc6eb6d` removes that global
`dsimp` and closes directly with
`exact ⟨hledger N hN, hcost⟩`. This retains the opaque arithmetic bound
from the lightweight Schedule theorem and avoids unfolding the large cost
expressions. This is a source-level fix, not yet build-verified. Next
validation is the Certified target, followed by the full build. If direct
definitional equality does not close the target, refine only the final
conversion boundary; do not restore whole-expression `dsimp`.

## Spectral certified-wrapper OOM follow-up (2026-12-21)

After removing the global `dsimp [S, B]` in the certified wrapper, the user
reports that `HighBandEtaSpectralBitCostCertified` is now OS-terminated
during compilation rather than producing a recursion-depth diagnostic.
The remaining proof boundary still used local `let S` and `let B` aliases
whose unfolding must be checked against the fully concrete theorem goal.

Commit `84c937560e8af2b9e194bf110b92316ef02d4e9f` removes those aliases
from the entire certified cost-bound derivation. Dimension and precision
hypotheses, the generic theorem application, and the resulting `hcost`
now use `highBandEtaSpectralScaleParameter N` and
`highBandEtaSpectralDimensionConstant` directly. This is intended to make
the `hcost` type syntactically match the concrete target, avoiding both
global simplification and expensive definitional-equality normalization.
The generic Schedule module remains separate; the frozen cost core is
unchanged. Await a new Certified-target build before assessing the effect.

## Spectral bit-cost certificate: evaluator-operation audit (2026-12-21; build-green baseline)

The user has confirmed a full repository build green after the lightweight
schedule/certified-wrapper separation and the concrete-parameter boundary
repair. This validates the current formal statements, but it does not by
itself validate that the abstract operation-count formulas dominate every
operation in the evaluator definitions. The next task is therefore a
source-to-cost audit before using the resulting polylogarithmic bound as an
end-to-end implementation runtime.

Initial audit finding: `highBandEtaSpectralRationalPhase` calls
`highBandEtaSpectralRationalPhaseNumerator`, which calls `piFx p0` directly.
`piFx` is defined by two `atanInvFx` sums, and each `atanInvFx` term contains
`m ^ (2*k+1)`, an integer denominator product, an integer division, and a
finite-sum accumulation. The current abstract phase count
`highBandEtaSpectralPhaseWordOperations p0 k = p0 + 2*k + 8` documents the
phase numerator reduction, exponential Horner work and repeated squarings,
but does not visibly expose the two Machin-series computations or the
per-term power/quotient work. Since the phase function syntactically
recomputes `piFx p0`, this cannot be silently treated as a cached π table
without changing the evaluator interface or explicitly proving a cache
equivalence.

The node-weight source has a useful structural match to the existing
count: it evaluates two primitive endpoints; each endpoint has L positive
and L negative modes; each mode evaluates two rational phases and performs
two rounded products plus a phase subtraction. This accounts for the
`8*L*phaseCost + 12*L` part of the node setup formula. The remaining
reciprocal-square, endpoint offsets, zero modes, final node product and
accumulator operations must be itemized against their actual definitions
before accepting the `+32` overhead as a complete allowance.

Do not patch the existing cost formulas by guessing a larger coefficient.
Preferred next route: (1) inspect the exact `atanInvFx`, `expIpow4`,
`squareN`, reciprocal-square and node-sample definitions; (2) choose either
a cached Machin π value passed into rational phases, or a conservative
per-phase Machin charge with a proved implementation-level power/division
count; (3) prove a small standalone operation-count lemma in a new
lightweight module; and (4) only then update the global setup/query
coefficients. Keep `HighBandEtaSpectralBitCost.lean` frozen and avoid
reopening the large operational-width ledger while doing this audit.
Current status: build green for the existing certificate; evaluator-to-cost
completeness is an open audit obligation, not a claimed theorem.

## Corrected finding: Machin π is inside every rational phase (2026-12-21)

Follow-up source inspection resolves the earlier ambiguity. In
`HighBandEtaSpectralPrimitiveFixedPoint.lean`:

- `highBandEtaSpectralRationalPhaseNumerator p0 num den m` is
  `rdivG (-(piFx p0) * m * num) den`.
- `highBandEtaSpectralRationalPhase` calls that numerator directly before
  `expIwide` and `squareN`.
- `piFx p0 = 16 * atanInvFx p0 5 p0 - 4 * atanInvFx p0 239 p0`.
- Each `atanInvFx` is a finite sum over `range n`; each term contains
  an integer power, denominator product, integer division, sign and sum.

Therefore the previous phase count `p0 + 2*k + 8` is not a complete
operation count for the literal evaluator. The Machin π work is not cached
by the current function signature: `piFx p0` is recomputed for each
rational-phase call. The earlier roadmap wording that said it was unclear
whether phase evaluation included this cost is superseded by this finding.

Do not patch the linear phase count by merely increasing a constant. The
safe next implementation step is a cache-aware API split: define a phase
numerator/phase constructor that accepts a precomputed integer `piScaled`
(the value `piFx p0`), prove it extensionally equal to the current
`piFx`-calling version when `piScaled = piFx p0`, and then account for
building `piFx p0` once in setup. This moves the two Machin sums out of
per-mode/per-node phase counts. The setup cost must then charge the Machin
construction once, using an explicit term/power/division model; the query
cost charges only the cached phase arithmetic. If the cache cannot be
threaded through the primitive constructors without a broad risky rewrite,
first formalize a conservative un-cached upper bound in a standalone small
module and recompute the polynomial coefficients there.

Also note that the actual `expIpow4` implementation has three rounded
multiplications in its expression tree (two inner squares and one final
product), not merely two. `squareN` adds its own k repeated squarings.
The existing `+8` overhead may cover these depending on the exact
interpretation, but that correspondence must be itemized rather than
assumed. `highBandEtaSpectralReciprocalSquareFixedPoint` uses one
`rdivG` on `(2^q * den^2) / num^2`; this should receive a separate
fixed-point division/multiplication charge in the node ledger.

Current status remains: all Lean files build green; the existing
polylogarithmic bit-cost theorem is a theorem about the declared abstract
operation model, not yet a proved bound for the literal uncached evaluator.
Keep the frozen core and large dimension ledger untouched during the API
and operation-model audit.

## Cached-π phase API landed (2026-12-21)

Commit `d687199` adds an explicit cached-π phase interface in
`HighBandEtaSpectralPrimitiveFixedPoint.lean`:

- `highBandEtaSpectralRationalPhaseNumeratorWithPi piScaled ...` accepts
  the already-computed scaled integer approximation to π.
- `highBandEtaSpectralRationalPhaseWithPi p0 k piScaled ...` builds the
  same range-reduced/repeated-squaring phase from that supplied value.
- The legacy `...Numerator` and `...RationalPhase` are now thin wrappers
  supplying `piFx p0`.
- Two definitional-equality theorems certify that the cached API with
  `piScaled = piFx p0` returns exactly the legacy numerator and phase.

This is an interface-level refactor only. Existing primitive-mode and
kernel-node constructors still call the legacy wrapper, so the cache has
not yet been threaded through the full evaluator and the operation-count
certificate has not yet been repaired.

Further source audit: `atanInvFx P m n` is a sum over `range n`, and each
summand syntactically recomputes `2^P` and `m^(2k+1)`, forms a denominator
product, performs integer division, applies a sign power, multiplies, and
contributes to the sum. A conservative literal evaluator count must not
pretend this is linear in P: with recursive-power accounting, the repeated
powers alone admit a quadratic-in-P upper bound. The next cost-model step
is to state and prove a standalone upper bound for this one-time
`piFx P` construction, then include it once in cached setup.

Do not yet update the global setup coefficient: first establish the exact
word-operation convention for integer powers/division and propagate the
cached parameter through the primitive finite-sum and node-weight layer.
Keep `HighBandEtaSpectralBitCost.lean` frozen.


## Cached-π evaluator threading (2026-12-21; build pending)

The user confirmed the full build green after the coordinate-magnitude wrapper
repair. The cache-aware phase API has now been threaded through the primitive
and kernel-node evaluator in two source commits:

- `fcb9d3d` adds cached positive- and negative-frequency mode constructors,
  a cached finite symmetric primitive, and its support-clamped variant.
  Definitional/evaluator equality theorems state that supplying
  `piScaled = piFx p0` recovers each legacy mode, the full finite primitive,
  and the clamped primitive.
- `bd2e807` adds the cached real-part primitive and cached kernel-node
  weight. An equality theorem states that the cached node weight with
  `piFx p0` is exactly the legacy node-weight evaluator.

This is the important architectural milestone: a caller can now compute
`piFx p0` once and pass the same integer through both endpoint primitive
evaluations and all signed Fourier modes at a trapezoid node. The legacy
definitions and their analytic theorems remain unchanged.

Validation status: these two new commits have not yet been compiled by the
user. Run the full build before relying on the equality lemmas. Do not yet
change the setup/query operation coefficients: the one-time Machin
construction still needs a standalone, explicit evaluator-operation bound,
including its powers, products, divisions, and accumulation. The next
high-mode task after build validation is to define that lightweight
operation model and prove a conservative `piFx` construction bound; then
the node setup count can charge one Machin build rather than eight per-mode
phase calls. Keep `HighBandEtaSpectralBitCost.lean` frozen and avoid OOM-
sensitive expansion of the dimension ledger.


## Explicit Machin-π construction charge (2026-12-21; build pending)

After the user confirmed the cached-π evaluator threading builds green, a
separate lightweight module was added:

- `FrequencyLocalized/HighBandEtaSpectralBitCostPi.lean`
- `highBandEtaSpectralAtanInvTermOperations P k` charges each literal
  `atanInvFx` summand for rebuilding `2^P`, the power
  `m^(2k+1)`, the sign power `(-1)^k`, denominator construction,
  integer division, signed-term multiplication, and accumulation.
- Summing over `k < P` gives at most `P(4P+5)) operations per
  arctangent partial sum.
- The literal Machin expression has two such sums and three final integer
  arithmetic operations, so the conservative bound is
  `8P^2 + 10P + 3`.

This intentionally models the current literal evaluator without assuming
that `2^P` or powers are cached across summands. It is a quadratic bound,
not a linear one. The module is imported by the certified layer, but the
new file/import have not yet been compiled by the user.

Important remaining distinction: this proves a bound in an explicitly
declared recursive-power / word-operation model; it does not yet instrument
Lean's kernel reduction or prove a machine-level bit complexity for
arbitrary-precision integer division. The existing phase/node coefficients
also still need to be reconciled with the now-explicit cached-π calling
convention. Do not silently add this quadratic charge to the old setup
coefficient until the per-node evaluator is refactored to receive one shared
`piScaled` value and its other arithmetic operations are itemized.


## Cached-π node-table boundary (2026-12-21; build pending)

Commit `3dfba1b` adds `highBandEtaSpectralKernelNodeWeightsWithPi`
to `HighBandEtaSpectralKernelBridge.lean`. It maps every trapezoid node
through the cached-π node-weight evaluator, so one supplied `piScaled`
is shared across all node weights and both primitive endpoints inside
each node. The pointwise table equality theorem proves that choosing
`piScaled = piFx p0` recovers the existing legacy node table exactly.

This closes the reusable node-table API boundary, but it does **not** yet
make the analytic trapezoid certificate consume the cached table: the
existing error theorem and trapezoid composition still refer to the legacy
table. The equality theorem provides the rewrite bridge; the next step is
to add a cached-table trapezoid wrapper (or rewrite the existing composition
through the equality) and then align the operation ledger with the actual
cached evaluator.

The Machin charge remains a separate theorem
`highBandEtaSpectralCachedPiSetupCharge_le`, bounded by
`8 p0^2 + 10 p0 + 3`. It has not yet been added to the old setup
coefficient. Before changing that coefficient, the remaining per-node
overhead must be itemized, especially the reciprocal-square construction
and final rounded node product. The existing signed node-phase evaluator
also still uses the legacy rational-phase API; it is a separate phase table
and must be audited independently rather than silently counted as cached
primitive work.

Validation: the user confirmed the preceding Machin-cost module/import
build green. Commit `3dfba1b` is a source-only addition and awaits a fresh
Lean build. Do not claim the evaluator-to-cost certificate is complete.


## Cached-π signed phase table (2026-12-21; build pending)

Commits `922ee4c` and `ef8d4b8` add
`highBandEtaSpectralKernelNodePhaseSignedFixedPointWithPi` and
`highBandEtaSpectralKernelNodePhasesSignedWithPi`. The signed rational
node phase now has the same explicit cached-π calling convention as the
primitive weight table, with pointwise equality to the legacy phase when
`piScaled = piFx p0`.

The cached weight and signed-phase tables can therefore be constructed
from one shared Machin integer, rather than independently invoking
`piFx p0` at every node/phase. This is still an API/equality layer: the
existing analytic trapezoid theorem remains phrased using legacy tables,
and no revised operation-count theorem has yet been proved. Next, compose
the two cached tables in a cached trapezoid wrapper via the pointwise
equality lemmas, then audit the full table-building call graph and charge
the one-time Machin construction plus every remaining node/phase operation.


## Cached-π signed trapezoid evaluator boundary (2026-12-21; build pending)

Commit `cbd6b40` adds
`highBandEtaSpectralKernelTrapezoidValueWithPi` to
`HighBandEtaSpectralKernelBridge.lean`. This is the complete signed
fixed-point trapezoid evaluator with one caller-supplied `piScaled`
passed to every node's primitive weight and signed rational phase.
The accompanying equality theorem proves that choosing
`piScaled = piFx p0` recovers the existing legacy signed trapezoid
expression exactly.

This closes the cached-π API at the trapezoid-value boundary, but the
analytic signed total-error theorem is still stated for the legacy
expression. The equality theorem is the transport bridge: after build
validation, a cached-form corollary can be obtained by rewriting the
legacy theorem through this equality, without reproving any analytic
estimate.

The cost audit is now the main remaining work in this lane. The one-time
Machin setup charge is explicitly bounded by `8*p0^2 + 10*p0 + 3`,
but the old setup/query operation formulas have not yet been reconciled
with the cached trapezoid evaluator. In particular, the reciprocal-square
construction and final rounded node product are still separate per-node
charges, and the signed phase table's cached phase arithmetic must be
counted alongside the primitive's cached phase arithmetic. Do not modify
the frozen generic bit-cost module or operational-width ledger until
these costs have been itemized and bounded in a standalone module.

Validation: this wrapper and its equality proof are source additions only;
the user must run the full Lean build before they are treated as compiled.


Follow-up commit `e6c4fad` adds
`highBandEtaSpectralKernelTrapezoidValueWithPi_error_of_legacy`.
It is a generic error-transport lemma: any legacy signed trapezoid error
bound transfers to the cached evaluator whenever the caller proves
`piScaled = piFx p0`. This avoids duplicating the long analytic
hypothesis list and keeps the analytic estimate independent of the
evaluator's cache-passing convention. Both cached-trapezoid additions
still await the next user build.


## Build repair: Airy cut signs and cached trapezoid codomain (2026-12-21; pending validation)

The latest user build exposed two independent issues.

- `QuadAiryNoRealSaddle.airy_no_real_saddle_bound_cut`: the four curvature-sign branches had the left/right interval signs reversed in two cases, and attempted to ask `linarith` to infer signs of products. Commit `b9914c4` now derives `x-m ≤ 0` or `0 ≤ x-m` from interval membership, combines that with the sign of `c` using explicit multiplication lemmas, and supplies the correct monotonicity disjunct on each half-interval.
- `highBandEtaSpectralKernelTrapezoidValueWithPi`: the underlying `highBandKernelFixedPointTrapezoidValue` returns `ℝ`, not `GFx`. Commit `fd9ab17` corrects the cached wrapper's codomain to `ℝ`; this also resolves the downstream `HSub ℝ GFx` mismatch in the error-transport theorem.

Both are source-level repairs and await a full user build. The earlier cached-trapezoid commits remain in place.


## Cached Machin setup charge at the polylogarithmic scale (2026-12-21; pending build)

After the user confirmed the Airy cut and cached trapezoid codomain repairs build green, the cached-π cost lane was advanced without touching the frozen HighBandEtaSpectralBitCost.lean or the large dimension ledger.

Commits 8427b39 and 91c20c3 add highBandEtaSpectralCachedPiSetupCharge_le_scale to HighBandEtaSpectralBitCostPi.lean. From the existing literal Machin construction estimate 8*p0^2 + 10*p0 + 3 and the certified precision contract p0 ≤ 36*S, the new theorem proves a one-time setup charge of at most 10731*S^2 recursive-power/word operations. The proof keeps the quadratic dependence explicit and uses only the existing scale contract.

This is a useful absorption result, not yet a repaired end-to-end evaluator certificate: the legacy setup theorem still has its original per-node/per-phase coefficients, and the cached evaluator's remaining node arithmetic (reciprocal-square, endpoint aggregation, final node product) has not yet been itemized into a complete operation theorem. The signed node-phase table must also be counted consistently with the cached primitive phases. Do not claim that the existing (229*B + 1182*B^2)*S^5 theorem already includes this extra charge unless a combined theorem explicitly adds it.

Validation: the user reported the repository green immediately before these two commits. The new scale-bound theorem is source-only and awaits the next local build. If it fails, repair this small module in isolation; do not reopen the frozen cost core.


## Combined cached trapezoid operation-model certificate (2026-12-21; pending build)

Commit e3b7a86 extends HighBandEtaSpectralBitCostPi.lean to import the existing generic operation ledger and adds highBandEtaSpectralCachedTrapezoidSetupOperations plus highBandEtaSpectralCachedTrapezoidSetupOperations_le. It combines three already-established bounds: (1) primitive-weight table setup, at most (229*B + 1182*B^2)*S^5; (2) one signed node-phase table for the requested frequency, at most 102*B*S^3; and (3) one literal cached Machin construction, at most 10731*S^2. Under B,S >= 1, the latter two are absorbed to obtain the explicit total bound (11062*B + 1182*B^2)*S^5.

Scope is intentionally precise: this is a combined theorem in the existing abstract recursive-power/word-operation convention. It does not certify Lean kernel reduction, arbitrary-precision bit complexity, or a hardware implementation. It also relies on the existing phase and node-weight operation formulas; a separate evaluator-call-graph audit is still needed before treating those formulas as a fully literal instruction count. In particular, the current model's +32 per node and the phase primitive's +8 allowance should be checked against each underlying helper's exact arithmetic tree. Do not feed this coefficient into the operational-width theorem until that audit is complete.

Validation: commit e3b7a86 is source-only and awaits the user's next full lake build. The frozen HighBandEtaSpectralBitCost.lean and HighBandEtaSpectralBitCostDimension.lean remain untouched.


## Second Machin-π call site found: integrated-mode scalars (2026-12-22)

The evaluator audit has found a second, independent π construction that the
single-cache setup certificate does not cover. In
`HighBandEtaSpectralPrimitiveFixedPoint.lean`:

- The cached rational phases now use the supplied `piScaled`, at precision
  `p0`.
- However, each positive/negative integrated-mode scalar is still built by
  `highBandEtaSpectralPositiveModeScalar q m` /
  `highBandEtaSpectralNegativeModeScalar q m`.
- Those call `highBandEtaSpectralInversePiMode q m`, whose denominator is
  `m * piFx q`. Thus `piFx q` is recomputed for each mode scalar; the
  cached phase argument does not reach this path.
- Here `q = p0 + k + 2), and the current precision contract gives
  `q \le 66 S). A separate shared Machin cache at precision `q` is
  therefore needed, unless the scalar is reformulated to consume the
  precision-`p0` cache with a proved rescaling/error contract.

Consequently, the combined certificate
`highBandEtaSpectralCachedTrapezoidSetupOperations_le` is **not yet** a
literal evaluator-operation certificate: its one-time `piFx p0` charge
covers the rational phase calls only, while mode-scalar construction still
contains uncached `piFx q` calls. Do not use its coefficient as a complete
end-to-end setup charge.

The call-graph audit also sharpens the local allowances:

- `expIwide` expands to `expIpow4`, whose expression tree contains three
  `mulR` applications, followed by `squareN` with `k` recursive
  squarings. The Horner evaluator uses `p0+k+4` steps. This explains the
  linear dependence in `p0+2k+8` under the current coarse convention
  (one unit per Horner step, rounded multiplication, and numerator
  reduction), but the convention must explicitly state whether the two
  integer multiplications in the rational numerator and the componentwise
  operations inside `mulR` are primitive units or bundled operations.
- A node weight additionally constructs two endpoint arguments, computes
  two endpoint primitives, forms their difference, constructs the
  reciprocal-square `rdivG((2^q * den^2), num^2)), and performs the final
  rounded product. The current `+32` has not yet been decomposed into a
  proved bound for those exact helper calls.
- The signed trapezoid's node phase table is separate from the primitive
  phases; the outer sample applies one rounded sample product per node and
  the normalized finite mean has its own sum/scaling expression. These
  operations need to be included in the same explicit convention.

Next action: thread a second cached integer `piFx q` through the inverse-π
mode scalar and both signs of every retained Fourier mode; preserve the
existing APIs as compatibility wrappers. Then re-count the two cached π
constructions, reciprocal factors, endpoint/zero-mode arithmetic, node
weight product, signed node phase, and trapezoid sample/mean. Only after
that should the combined setup/query theorem be revised. Keep
`HighBandEtaSpectralBitCost.lean` and
`HighBandEtaSpectralBitCostDimension.lean` frozen.


## Dual cached-π evaluator path threaded (2026-12-22)

Added a second cache parameter for the integrated Fourier-mode scalar path,
at the actual precision used by its reciprocal:

- `highBandEtaSpectralPiModeDenominatorWithPi`,
  `highBandEtaSpectralInversePiModeWithPi`, and positive/negative
  `...ModeScalarWithPi` now accept a caller-supplied integer approximation
  to `pi * 2^q`.
- New positive/negative mode constructors
  `...ModeTermFixedPointWithPis` accept both caches:
  `piScaled` at precision `p0` for rational phases, and
  `piScaledQ` at precision `q = p0+k+2` for inverse-π mode scalars.
- The finite and support-clamped primitive APIs now have corresponding
  `...WithPis` variants, with equality theorems recovering the legacy
  evaluator when the two caches are `piFx p0` and `piFx q`.
- The kernel bridge now has a two-cache real primitive, node weight, and
  complete signed trapezoid evaluator, plus an equality theorem to the
  legacy trapezoid for the canonical pair of Machin values.
- The existing one-cache `...WithPi` APIs are preserved as compatibility
  APIs. They still recompute `piFx q` in the integrated-mode scalar and
  must not be used as evidence of the fully cached operation count.

This is an API/evaluator-identity refactor; build validation is pending.
The combined operation theorem still charges only one Machin construction
and must be revised to charge both `piFx p0` and `piFx q`. Since the
existing hypotheses already give both `p0 ≤ 36 S` and `q ≤ 66 S`, the
second construction has the same conservative bound
`10731 S^2`; the eventual coefficient will increase by at least
`10731 B` after absorption into the existing `B S^5` envelope.

The exact `+8` phase and `+32` node allowances remain under audit; this
API change does not itself prove their primitive operation decomposition.


## Dual-cached high-mode evaluator inherits the analytic trapezoid bound (2026-12-22)

Commit `a199b3f` adds
`highBandEtaSpectralKernelTrapezoidValueWithPis_error_of_legacy` to
`HighBandEtaSpectralKernelBridge.lean`. It transfers any established
analytic error estimate for the legacy signed fixed-point trapezoid directly
to the fully dual-cached evaluator, provided the caller supplies the two
canonical Machin values:
`piScaled = piFx p0` for rational phases and
`piScaledQ = piFx (p0+k+2)` for inverse-π mode scalars. The proof is an
exact evaluator-identity rewrite; it does not alter or weaken the existing
analytic error bound.

This closes the error-transport boundary for the dual-cached implementation.
The next proof task is to use this bridge in the scheduled high-mode
quadrature theorem and then in the once-per-product pair-sum replacement,
so the end-to-end high-mode numerical estimate refers to the actual
two-cache evaluator rather than only its legacy definition. This is proof
integration, not an operation-count audit. The new theorem awaits the user's
next local build.


**Scheduled dual-cache quadrature theorem added (2026-12-22; build pending):**
Commit `dfa9377` adds
`highBandEtaSpectralKernelTrapezoidScheduledErrorWithPis` to
`HighBandEtaSpectralParameterSchedule.lean`. It instantiates the actual
schedule with both cached Machin values, using the output precision
`highBandEtaSpectralOutputBits N = p0+k+2` for the integrated-mode scalar
cache, and transports the already-proved scheduled analytic error estimate
through the exact evaluator identity. The numerical bound and threshold are
unchanged. This moves the scheduled high-mode error statement onto the
fully dual-cached evaluator; it is not a new cost claim.


**The floor-grid kernel table now uses the dual-cached evaluator (2026-12-22; build pending):**
Commit `a515fb6` changes `highBandEtaSpectralKernelDyadicValue` in
`HighBandEtaSpectralFloorGrid.lean` to call
`highBandEtaSpectralKernelTrapezoidValueWithPis` with the scheduled
precision-`p0` and precision-`q` Machin values. Its dyadic error theorem
now invokes `highBandEtaSpectralKernelTrapezoidScheduledErrorWithPis`.
The existing floor-grid, uniform kernel error, global (O(N^{-3})) bound,
and once-per-product dyadic interior pair-sum theorem are downstream of this
single table definition, so they now concern the dual-cached evaluator
without changing their numerical estimates or pair budget. Next, continue
from the global pair-sum replacement into the final high-band/factoring
assembly. This is proof integration, not an operation-count audit.


## Spectral high-band interior precision budget (2026-12-22)

Commit `ee577c9` adds `HighBandEtaSpectralPairBudget.lean`. It converts
the already-established dual-cached spectral floor-grid pair-sum estimate
`highBandEtaSpectralDyadicInteriorPairSumError_le_inv_sq` into the
high-band ledger's required `1/N` interior precision budget. The proof
chooses the eventual threshold large enough that the fixed error constant
is at most N, so `C/N^2 ≤ 1/N`. The new theorem is imported by the
frequency-localized umbrella in commit `28e5871`.

This closes the precision interface for the spectral evaluator: the
once-per-product interior pair sum now has a directly available `1/N)
error theorem using the dual-cached floor-grid value. It does not yet
combine that interior replacement with the separate signed arithmetic
tail and the rest of the low/middle/small-column error ledger. The next
high-mode assembly step is to make that interior/tail decomposition
consume the spectral pair-sum estimate explicitly.

Validation: source and umbrella-import commits are awaiting the user's
next full `lake build`.


## Spectral interior plus signed-tail assembly (2026-12-22; build pending)

Commit `395b8c5` extends `HighBandEtaSpectralPairBudget.lean` with
`highBand_spectral_band_interior_eq_product_fibers` and
`highBand_spectral_harmonic_sum_error_le_two_inv`.

The first theorem identifies each band’s once-per-product interior sum
with the exact product-fiber expression in the finite Poisson decomposition.
The second then combines:
- the existing `1/N) signed arithmetic-tail bound for the harmonic-to-interior
  decomposition; and
- the new `1/N) spectral interior replacement bound.

It yields an explicit `2/N` bound between the complete finite high-band
harmonic sum and the dual-cached spectral floor-grid approximation of its
once-per-product interior. The theorem retains the balanced cutoff,
harmonic-scale, Poisson-width, and common-window hypotheses explicitly.
This is the first actual interior-plus-tail error assembly, rather than
two independent precision lemmas. It still does not by itself close the
separate small-column/middle-transition and final factorization-cost ledger.

Validation: awaiting the user's full `lake build`.


## Joint spectral-error / factorization-work certificate (2026-12-22; build pending)

Commit `3f3c51f` extends `HighBandEtaSpectralPairBudget.lean` to
import the high-band window ledger and adds
`highBand_spectral_harmonic_and_factorization_certificate`.

Under one common factorization window and the balanced (Y,H) hypotheses,
the theorem returns both:
- the (2/N) error between the finite high-band harmonic sum and the
  dual-cached spectral floor-grid pair sum; and
- the existing (N^{3/10}(18log^2 N+1)
  (F+(lfloorlog_2N
floor+1)D)) upper bound for the deterministic
  factorization plus restricted-divisor-fiber work, assuming per-input
  factorization cost (F) and fiber bound (D).

The point is to make the analytic approximation and the deterministic
arithmetic work refer to the identical once-per-product call set. This
does not yet establish the needed subpolynomial envelopes for (F,D),
nor does it absorb the middle-transition/small-column contribution; those
remain distinct proof obligations. No operation-count audit was added.

Validation: awaiting the user's full `lake build`.

## 2026-12-22 high-mode spectral/minFac integration (build pending)

After the user-confirmed green build for the spectral harmonic/factorization
certificate, the next integration module
`HighBandEtaSpectralMachineCertificate.lean` was added and imported by the
`FrequencyLocalized` umbrella. It joins the existing (2/N) harmonic-to-
spectral interior replacement with
`HighBandFactorizationMachineBridge.highBand_tm2_factorization_work_eventually_balanced_log_count`.
Unlike the preceding abstract (F,D) certificate, the new theorem carries
the actual repeated-factor TM2 output witness, decoded canonical factor
sequence, exact product identity, and its subpower runtime envelope, together
with the balanced once-per-product high-band work estimate. The only
algorithmic premise remains the explicit external single-call
`Nat.minFac` subexponential bit-time contract. This is a source-level
integration and is **awaiting the user's next full `lake build`**; do not
mark it validated yet. It still does not include the separately owned
low/mid contribution or establish the complete (N^{3/10+o(1)}) theorem.

## Asymptotic spectral/minFac certificate added (2026-12-22; build pending)

After the user-confirmed green build of the explicit joint spectral/TM2
certificate, `HighBandEtaSpectralMachineCertificate.lean` now also states
`highBand_spectral_harmonic_and_minFac_tm2_rpow_certificate`. For every
positive slack \\(\\eta\\), it packages:
- the existing \\(2/N\\) harmonic-to-dual-cached-spectral replacement;
- a genuine repeated-factor TM2 output witness with decoded canonical
  factor sequence and exact product identity, with a pointwise
  \\(m^{\\eta/3}\\) runtime envelope; and
- the once-per-product factorization/divisor-generation work bound
  \\(O(N^{3/10+\\eta})\\).

The machine-output constant and the aggregate work-ledger machine constant
are kept separately quantified; no unjustified identification of two
independently obtained existential constants is made. The theorem retains
the balanced cutoff and frequency-scale hypotheses and does not claim the
full DDC bound: the middle-transition/small-column and remaining global
assembly obligations are still outstanding. This source update awaits the
next full `lake build`.

## Spectral high-band interior/TM2 certificate validated (2026-12-22)

The user has now confirmed a full repository `lake build` green after the
spectral interior-plus-tail assembly and the actual repeated-factorization
TM2 integration. The validated chain includes:

- `highBandEtaSpectralDyadicInteriorPairSumError_le_inv`: the dual-cached
  floor-grid replacement of the once-per-product dyadic interior is bounded
  by 1/N;
- `highBand_spectral_harmonic_sum_error_le_two_inv`: the signed arithmetic
  tail and spectral interior replacement combine to give a 2/N error for the
  complete finite high-band harmonic sum;
- `highBand_spectral_harmonic_and_minFac_tm2_certificate`: the same balanced
  product window carries the genuine timed TM2 output, decoded canonical
  factor list/product identity, and factorization/divisor-fiber work bound;
- `highBand_spectral_harmonic_and_minFac_tm2_rpow_certificate`: for every
  positive slack eta, the actual machine has a pointwise m^(eta/3) runtime
  envelope and the once-per-product high-band work is O(N^(3/10+eta)).

The PairBudget namespace repair and absolute-value triangle inequality repair
were committed as 2c1538a, 6169215, and ec78984. The final build confirmation
validates these source additions together with the preceding dual-cache
quadrature/floor-grid path. This is a meaningful high-mode milestone, but it
is **not** the full DDC theorem: the middle-transition/small-column term and
its coupling to the low/mid evaluator remain outstanding. Those are not to be
silently inferred from the high-mode 2/N estimate. The high-mode proof chain
is now closed at the current balanced-window interface; next global work is
to combine it with the separately owned low/mid result and prove the
remaining transition/small-column estimate. Keep the frozen generic
bit-cost modules untouched, and do not resume operation-count audits until
the proof assembly is complete.

## High-band common-window hypothesis discharged (2026-12-22; build pending)

Commit c23184d adds
`highBand_spectral_harmonic_and_minFac_tm2_rpow_certificate_of_balanced_window`.
It preserves the actual timed TM2 witness, decoded factorization/product
identity, 2/N spectral replacement, and O(N^(3/10+eta)) once-per-product
work bound, but removes the separate hypothesis
`Y * 9(log N)^2/H < N`. The theorem obtains that condition internally
from `highBand_common_window_radius_lt_self`, enlarging the eventual
threshold once. The explicit `3/2 ≤ H` condition remains; this wrapper does
not claim to discharge the independent Poisson-scale lower bound.

This is a source-level interface tightening only and awaits the next full
local `lake build`. The prior green validation applies to the preceding
certificate, not this wrapper. No frozen bit-cost modules or operation
audits were touched.

## High-band Poisson scale discharged from the balanced window (2026-12-22; build pending)

Commit `763ffc6` adds
`highBand_spectral_harmonic_and_minFac_tm2_rpow_certificate_of_balanced_window_and_scale`.
It composes the already-green common-radius wrapper with the elementary
threshold implication
`N ≥ (3/2)^15 ⇒ 3/2 ≤ N^(1/15) ≤ H`.
Thus the caller now supplies only the balanced cutoff
`Y^30 ≤ N^11` and the lower harmonic scale `N^(1/15) ≤ H`; both the
common-window radius condition and the Poisson-scale condition are internal
to the theorem. The result still carries the 2/N spectral replacement,
actual repeated-factor TM2 output/factor correctness, and the
O(N^(3/10+η)) once-per-product work bound.

This is an interface simplification, not the missing global estimate. The
middle-transition/small-column term and its coupling to the low/mid
evaluator remain open. The source addition awaits the next full local
`lake build`; no frozen bit-cost module or operation-count audit was touched.

## Column-interval form of the high-band Poisson bridge (2026-12-22; build pending)

After the user confirmed the balanced-window-and-scale certificate
(`763ffc6`) build-green, commit `2e5201a` adds two range-local interfaces
to `HighBandWindowCost.lean`:

- `highBand_column_interval_finite_dyadic_poisson_identity` converts the
  high-band harmonic sum to its arithmetic bilateral-lattice sum on any
  interval `A ≤ a ≤ Y), rather than only the full interval `1 ≤ a ≤ Y`;
- `highBand_all_columns_harmonic_sum_split` gives the exact disjoint
  decomposition at `X₀): columns `1 ≤ a < X₀` plus columns
  `X₀ ≤ a ≤ Y`.

This is the algebraic range reconciliation needed before combining the
small-column Bernoulli evaluator with the large-column frequency regimes.
It does **not** yet give the restricted-interval 2/N spectral replacement:
the existing pair-budget and signed-tail estimates are still stated for
the full `1 ≤ a ≤ Y` range. The next proof task is to transfer those
nonnegative error budgets to the restricted pair set (and retain the
once-per-product factorization accounting), then combine with the
middle-transition estimate. The new source awaits a full `lake build`.

## Full-column split certificate: balanced scale discharged (2026-12-22; build pending)

Commit `795e44b` adds
`highBand_split_spectral_harmonic_and_minFac_tm2_rpow_certificate_of_balanced_window_and_scale`.
It is the full-column counterpart of the existing balanced-window-and-scale
machine certificate: from only
`Y^30 ≤ N^11` and `N^(1/15) ≤ H), it internally raises the eventual
threshold to ensure `H ≥ 3/2), then returns the exact decomposition into
columns `1 ≤ a < A` and the filtered spectral approximation on
`A ≤ a ≤ Y`, with error at most `2/N), alongside the same actual
repeated-factor TM2 factorization witness and `O(N^(3/10+η)))
once-per-product work bound.

This removes the last redundant Poisson-scale side condition from the
split-form interface. It does **not** estimate the explicit small-column
remainder, prove the middle-transition coupling, or close the global error
ledger. The source addition awaits the user's next full `lake build`.

## 2026-12-22 — balanced high-band split window discharged internally

The full-column split/TM2 certificate now derives its common-window condition from
`highBand_common_window_radius_lt_self`, rather than requiring the caller to supply
`Y·9(log N)^2/H < N`. Its eventual threshold combines the machine threshold, the
analytic window threshold, and the elementary (H\ge 3/2) scale threshold. The resulting
interface asks only for the balanced column bound (Y^{30}\le N^{11}) and harmonic scale
(N^{1/15}\le H), in addition to the cutoff bounds. The proof still retains the exact
small-column harmonic remainder and does not claim that this remainder has been evaluated.



## Bernoulli Fourier coefficients split into middle and high bands (2026-12-22; build pending)

The user confirmed the automatic balanced-window certificate build-green. Commits
`9c89f37` and `6694024` add and integrate
`HighBandBernoulliPartition.lean`. Its theorem
`highBand_bernoulli_fourier_partition` combines the existing exact
reciprocal-square Fourier identity from `ThreeTen.BernoulliReal` /
`FrequencyLocalized.FourierB2` with the pointwise dyadic partition in
`HighBandWindowCost`: on every finite harmonic interval covered by the
schedule, the middle-transition cosine sum plus all active high-band cosine
sums equals the corresponding partial
`Σ h⁻² cos(2π h x)` sum exactly.

This closes a genuine coefficient-level transition identity: no harmonic
frequencies are dropped between the middle transition and the high bands.
It does **not** yet evaluate the canonical finite band intervals in
`highBandColumnBandHarmonicSum`, bound the omitted Fourier tail uniformly
at the required small-column cutoff, or discharge the middle evaluator.
The new module is source-level and awaits the next full local `lake build`.


## Terminal dyadic frequency overhang isolated (2026-12-22; build pending)

After the user confirmed the finite Bernoulli coefficient partition build-green,
commits `93a2aaa` and `f3b8b08` extend
`HighBandBernoulliPartition.lean` with two ingredients:

- `highBand_weight_nonneg_and_le_inv_sq`: each positive-frequency band
  coefficient lies between zero and (h^{-2}), using the existing
  (0\le\Phi\le1) cutoff bounds;
- `highBand_lower_bands_vanish_above_cutoff`: for every nonterminal
  dyadic index (j+1<J), its band is identically zero above the common
  cutoff (H2^J).

Consequently the only canonical-support overhang beyond the finite
Bernoulli cutoff comes from the terminal band. Its individual coefficients
are dominated by the reciprocal-square tail. The remaining quantitative
step is to sum that tail over the terminal support interval and then over
the small columns, with the chosen cutoff and (A,Y,H) scales. The new
source awaits a full local `lake build`; this does not yet close the
small-column evaluator.


## Terminal overhang finite-sum majorant added (2026-12-22; build pending)

Commit 1c13cdf adds
`highBand_terminal_overhang_coeff_sum_le` to
`HighBandBernoulliPartition.lean`. For any finite overhang interval
`M < h ≤ U ≤ 2M+2), it bounds the sum of terminal-band coefficients by
`(M+2)(M+1)^{-2}), using the pointwise `0 ≤ highBandWeight ≤ h^{-2})
bound and the exact cardinality of the natural interval. This is the
finite-tail estimate needed to turn terminal-band support leakage into a
uniform reciprocal-scale error.

The lemma is currently stated for coefficient weights only: the cosine
factor is handled later by absolute values, and the outer column factor
still has to be summed over the small-column range. The next step is to
instantiate (U=lceil 2H2^J
ceil), (M=lfloor H2^J
floor), prove the
endpoint inequalities from floor/ceiling, and then assemble the
column-weighted error. This does not yet close the small-column evaluator.

Validation: source commit 1c13cdf is awaiting the user's full local
`lake build`.


## Terminal overhang aggregated over small columns (2026-12-22; build pending)

After the user confirmed commit 1c13cdf build-green, commits
`448cc81` and `b10ffe2` add
`highBand_terminal_overhang_small_columns_le` to
`HighBandBernoulliPartition.lean`. It sums the terminal-band reciprocal
majorant over (1\le a\le A), retaining the actual outer Poisson factor
(a), and obtains the coarse but explicit bound
[
 A^2\,(M+2)(M+1)^{-2}.
]
This is the first column-aggregated terminal leakage estimate. It is
deliberately conservative; no triangular-number optimization is needed
for the current interface.

The bound is now ready to be combined with (M=\lfloor H2^J\rfloor)
and the finite-band schedule. Still required: prove the floor/ceiling
endpoint relation for the canonical terminal Poisson interval, connect
the finite-band index (J=\texttt{highBandFiniteBandCount N}) to the
chosen harmonic cutoff, and compare the resulting (A^2/M) leakage
against the actual small-column budget. This does not evaluate the
in-cutoff Bernoulli/transition contribution.

Validation: commits 448cc81 and b10ffe2 await a full local `lake build`.


## Canonical terminal-band endpoints proved (2026-12-22; build pending)

Commit `561a7c2` adds two endpoint-level results to
`HighBandBernoulliPartition.lean`:

- `highBand_terminal_canonical_endpoints_le` proves
  `ceil(2T) ≤ 2 floor(T)+2` directly from the natural floor/ceiling
  inequalities;
- `highBand_terminal_overhang_small_columns_canonical_le` instantiates
  the previously generic small-column overhang estimate at the actual
  Poisson support endpoints `floor(T)` and `ceil(2T)`.

Thus the terminal-band support leakage no longer carries arbitrary
natural endpoints: it is bounded by
[
 A^2(lfloor T
floor+2)(lfloor T
floor+1)^{-2}.
]
This is a genuine endpoint reconciliation, but it only bounds the
terminal band's *out-of-cutoff* coefficients. It does not estimate the
in-cutoff Bernoulli/transition sum, nor does it by itself close the
small-column evaluator. The source update awaits the next full local
`lake build`.


## Canonical terminal cosine leakage inserted into the small-column ledger (2026-12-22; build pending)

Commit `30dbc23` adds
`highBand_terminal_cosine_overhang_small_columns_le`. This restores
the actual oscillatory factor to the endpoint-level leakage estimate:
uniformly in the phase (x),
[
left|sum_{ale A}a
 sum_{lfloor T
floor<hlelceil2T
ceil}
 w_T(h)cos(2pi hx)
ight|
 le A^2(lfloor T
floor+2)(lfloor T
floor+1)^{-2}.
]
The proof uses the positivity of the band weights and (|cos|le1),
with no cancellation assumption. This means the terminal support
overhang is now bounded in the same oscillatory form that appears in
the small-column Poisson sum.

The estimate is still only the *out-of-cutoff terminal-band overhang*.
The in-cutoff contribution is not bounded by this argument, and the
middle-transition/Bernoulli evaluator and lens-cap residual remain open.
The new source awaits the next full local `lake build`.


## In-cutoff high-band small-column bound added (2026-12-22; build pending)

Commits `0727a4e` and `76b9383` add the complementary estimate to the
terminal-overhang bound in `HighBandBernoulliPartition.lean`.
For an interval `(L,M]` satisfying
[
2T/3\le L+1,\qquad M\le T,
]
the coefficient sum is at most (9/(4T)). Restoring the cosine phase
and summing the outer column factor gives
[
\left|\sum_{a\le A}a\sum_{L<h\le M}
 w_T(h)\cos(2\pi hx)\right|
\le \frac{9A^2}{4T},
]
uniformly in (x). The canonical wrapper instantiates this on
((\lfloor2T/3\rfloor,\lfloor T\rfloor]), the in-cutoff portion
below the chosen cutoff (M=\lfloor T\rfloor).

Commit `6f6cae7` tightens the real-power rewrite and positivity
hypothesis in that proof. It also adds the exact finite geometric sum
[
\sum_{j<J}2^{-(j+1)}=1-2^{-J}
]
and uses it to show that the sum of the per-band in-cutoff envelopes
over all active dyadic scales (T_j=H2^{j+1}) is at most
(9A^2/(4H)), with no logarithmic factor.

This is a genuine estimate for the high-band in-cutoff part, complementary
to the terminal overhang estimate (O(A^2/T)). It does **not** evaluate
the separate middle-transition weight (w_{\rm mid}(h)), whose support
reaches the lowest harmonics, and it does not discharge the lens-cap
residual. The source updates await a full local `lake build`.


## All-band in-cutoff small-column oscillatory estimate assembled (2026-12-22; build pending)

Commit `facc320` adds
`highBand_incutoff_all_bands_small_columns_le`. It combines the
canonical per-band estimate on
((\lfloor2T_j/3\rfloor,\lfloor T_j\rfloor]), with
(T_j=H2^{j+1}), and the exact finite geometric identity
[
\sum_{j<J}2^{-(j+1)}=1-2^{-J}.
]
The result is the actual oscillatory bound
[
\left|\sum_{j<J}\sum_{a\le A}a
 \sum_{\lfloor2T_j/3\rfloor<h\le\lfloor T_j\rfloor}
 w_{T_j}(h)\cos(2\pi hx)\right|
 \le \frac{9A^2}{4H},
]
uniformly in the phase and with no logarithmic dependence on the
number of dyadic bands. This closes the high-band *in-cutoff* small-column
piece at the level of a direct absolute-value estimate.

Still outstanding: the terminal overhang must be aggregated across
dyadic bands using its scale-dependent cutoff, the middle-transition
weight remains a separate low-frequency contribution, and the lens-cap
residual is not discharged. This is not yet a complete small-column
Bernoulli evaluator or a full high-mode completion. All source updates
in this section await the user's full local `lake build`.


## Terminal high-band overhang aggregated; complete high-band small-column bound (2026-12-22; build pending)

Commits `e26bb64` and `09d3c9f` finish the dyadic aggregation of the
terminal support overhang. The canonical floor envelope satisfies
[
(\lfloor T\rfloor+2)(\lfloor T\rfloor+1)^{-2}\le 2/T.
]
Consequently, the terminal overhang for one band is bounded by
(2A^2/T), uniformly in its cosine phase. Summing over
(T_j=H2^{j+1}) and using
(sum_{j<J}2^{-(j+1)}\le1) gives a total terminal contribution
at most (A^2/H).

Together with the previously proved in-cutoff aggregate
(9A^2/(4H)), theorem
`highBand_all_high_bands_small_columns_le` now gives
[
\left|S_{\rm high,small}\right|
\le \frac{13A^2}{4H},
]
where (S_{\rm high,small}) is the sum of both canonical pieces
((\lfloor2T_j/3\rfloor,\lfloor T_j\rfloor]) and
((\lfloor T_j\rfloor,\lceil2T_j\rceil]) over all active high
bands and columns (a\le A). The bound is uniform in the phase and
has no logarithmic dependence on (J).

This closes the *high-band* small-column contribution by a direct
absolute-value estimate. It does not close the full small-column
Bernoulli evaluator: the middle-transition contribution remains
separate, as does its connection to the original finite Bernoulli
sum. The lens-cap/high-residual obligation and final global cost
assembly also remain open. The new source proofs await a full local
`lake build`.

## 2026-12-22 high-mode continuation: middle-transition support

Added `highBand_middle_weight_nonneg_and_le_inv_sq`,
`highBand_middle_weight_eq_inv_sq_of_le`, and
`highBand_middle_weight_eq_zero_of_ge` to
`FrequencyLocalized/HighBandBernoulliPartition.lean`
(commit `163d59a`).

These establish the precise shape of the middle term
\[W_{\rm mid}(H,t)=\Theta(t/(2H))t^{-2}:\]
it is a nonnegative subweight of \(t^{-2}\), equals \(t^{-2}\) for
\(0<t\le 4H/3\), and vanishes for \(t\ge 2H\). In particular, the
low-frequency core is not an error that can be absorbed into the
\(O(A^2/H)\) high-band estimate: it contains the full reciprocal-square
weight below \(4H/3\), and must be evaluated by the Bernoulli/spline
machinery. The transition itself is confined to \((4H/3,2H)\).

**Status:** source committed; local compilation has not yet been checked.
The previous user-confirmed green build predates this commit. High-band
small-column oscillations are controlled, but the middle/low evaluator and
lens-cap/high-residual obligation remain open. Do not hand off to middle/low
work as a completed high-mode package; the middle-transition evaluator is
still a high-mode interface obligation.


## 2026-12-22: quantitative middle-transition window

Added `highBand_middle_transition_coeff_sum_le` and `highBand_middle_transition_cosine_small_columns_le` in `FrequencyLocalized/HighBandBernoulliPartition.lean` (commit `5d348d6`). For `H ≥ 1`, the transition window `(floor(4H/3), ceil(2H)]` has reciprocal-square majorant mass at most `27/(16H)`, giving a phase-uniform small-column contribution at most `27 A²/(16H)`. This isolates the transition interval as another `O(A²/H)` term. It does **not** evaluate the low-frequency plateau `h ≤ 4H/3`, where the middle weight is exactly `h⁻²`; that remaining core still requires the Bernoulli/spline evaluator. Source is committed but not yet locally build-validated.


## 2026-12-22: exact low-frequency plateau identification

Added `highBand_middle_low_plateau_eq_reciprocal_sum` and `_eq_bernoulli_partial` in `FrequencyLocalized/HighBandBernoulliPartition.lean` (commit `5db6973`). Whenever `M ≤ 4H/3`, the middle-weight sum over `1 ≤ h ≤ M` is exactly the finite reciprocal-square cosine sum, hence exactly the canonical finite truncation of the B₂ Fourier series. This is an exact identity, not an asymptotic estimate. The imported `B2_fr_hasSum` evaluates the *infinite* series, but the finite truncation still needs a quantitative tail bound (or a stronger spline evaluator) before this closes the low-frequency contribution. No claim of a completed middle evaluator is made.

## High-mode Bernoulli partition update (2026-12-22)

The frequency-localized Bernoulli partition now has a single quantitative
bound for its entire non-plateau small-column contribution.  The middle
transition contributes at most
\[
  \frac{27 A^2}{16H},
\]
and all active high bands (including both their in-cutoff pieces and
terminal overhangs) contribute at most
\[
  \frac{17 A^2}{4H}.
\]
The new theorem
`highBand_middle_transition_and_high_bands_small_columns_le`
combines these as
\[
  \frac{95 A^2}{16H}.
\]
The low-frequency plateau remains the exact finite reciprocal-square
Fourier sum, hence the finite Bernoulli main term; it is not included in
this error estimate.  The remaining small-column task is to connect that
Bernoulli main term to the existing higher-spline evaluator with matching
cutoffs and weights.  This does not discharge the lens-cap/high-residual
obligation or establish the global (3/10) bound.


## 2026-12-22: exact infinite Bernoulli evaluation for the small-column block

Added `highBand_middle_full_bernoulli_eval` in
`FrequencyLocalized/HighBandBernoulliPartition.lean` (commit
`fca4814`). For every finite column cutoff (A) and integer (N), the
complete reciprocal-square Fourier series on the small columns is exactly
[
\sum_{a\le A}a\sum_{h\ge1}\frac{\cos(2\pi hN/a)}{h^2}
=\pi^2\sum_{a\le A}a B_2(\{N/a\}).
]
This uses the existing `B2_fr_hasSum` identity and identifies the precise
Bernoulli block that the higher-spline reciprocal evaluator must match.
It is an infinite-series identity; it does **not** yet bound the difference
between the finite plateau (h\le M\) and this full series. The quantitative
finite-tail estimate, matching-cutoff bridge to the spline evaluator, and
lens-cap/high-residual obligation remain open. The source change awaits the
user's local build confirmation.


## 2026-12-22: finite Bernoulli Fourier truncation tail

Added `highBand_reciprocal_fourier_partial_tail_le` in
`FrequencyLocalized/HighBandBernoulliPartition.lean` (commit
`c121f26`). The intended bound is uniform in the phase:
[
\left|\pi^2 B_2(\{x\})-
\sum_{1\le h\le M}\frac{\cos(2\pi h x)}{h^2}\right|
\le \frac1M,\qquad x\ge0, M\ge1.
]
The proof splits the existing HasSum at (M+1), dominates the shifted
cosine tail by the reciprocal-square tail, and applies the integral-test
bound `Real.tsum_one_div_pow_le`. This is the missing quantitative
finite-prefix estimate; it awaits local build confirmation. The next step
is to sum this error over the weighted columns and match the Bernoulli
block to the higher-spline reciprocal evaluator. The lens-cap/high-residual
obligation remains open.


**Correction, commit `4899023`:** the Mathlib dependency does not provide
the `Real.tsum_one_div_pow_le` name used in the first draft. Replaced it
with a local telescoping proof of the shifted reciprocal-square tail,
using `Real.tsum_le_of_sum_range_le`. The resulting Fourier-tail theorem
still awaits local build confirmation.

Added 2026-12-22 (I2 x-side): `QuadI2Split` now has unit-cell split + binomial expansion (`integral_pow_exp_split[_real]`), fractional cell (`integral_pow_exp_scale`, `frac_cell_poly`), and `moment_poly_W` (∫₀^W x^s e(κx) dx = explicit polynomial in κ, error (⌊W⌋+1)(W+1)^s·2(2πρ)^N/N!). Remaining for I2: wire `y ← α1−θy` (`QuadOuterReflect`) and feed `quad_I2_y_eval`; then β ≥ L (I4–I7).

## 2026-12-22 high-mode word-operation re-audit (source-added; build pending)

Commits through 9e6f080 re-audit the high-band fixed-point phase and
per-node operation ledger in HighBandEtaSpectralBitCostOps.lean, then
propagate the revised constants through HighBandEtaSpectralBitCost.lean,
HighBandEtaSpectralBitCostSchedule.lean,
HighBandEtaSpectralBitCostPi.lean, and
HighBandEtaSpectralBitCostCertified.lean.

The audited phase envelope is
\[
  2(p_0+k+6)+3+k+8,
\]
counting two operations per Horner stage, the three products in expIpow4,
the k outer squarings, and the rational-phase numerator / rdivG bundle.
Under p0 <= 36S and k <= 28S, this is at most 179S, and one phase plus the
sample product/accumulation is at most 181S.

The node ledger now separates 8L endpoint/anchor phases,
28L cached mode/lookup/index/accumulator operations, and 45 fixed
operations. The fixed part includes support-clamp comparisons and
negations, both affine endpoint numerators, both rational offsets, zero-mode
products, primitive combination, reciprocal-square construction, rational
grid-node numerator/denominator construction, and the final node product.
The mode term charges two cache reads, the j+1 index, two rounded
products, one phase subtraction, and four component accumulators. The
resulting generic cached-setup bound is
\[
  (242B+2003B^2)S^5,
\]
with one-query word operations bounded by 181BS^3. Charging both
Machin caches, at precisions p0 and q=p0+k+2, gives a combined
dual-cache operation envelope
\[
  (46665B+2003B^2)S^5.
\]
The schoolbook certificate carries the corresponding revised setup/query
terms and retains the separate 1200S-bit width budget for both Machin
computations.

**Important evaluator/cache interface remains open.** The current
WithPis definitions still compute highBandEtaSpectralFixedPointDFTCoefficient
and the positive/negative integration-mode scalars inside each mode term;
the DFT coefficient definition also calls the eta-grid sample evaluator,
which reconstructs the bump-mass reciprocal internally. Thus the
re-audited word ledger describes the intended table-backed execution
(shared eta samples, DFT coefficients, and mode scalars), not yet the
present direct definitions. The next high-mode task is to implement those
tables as actual inputs to a cached primitive/node/trapezoid evaluator and
prove that the table-backed evaluator equals the existing WithPis evaluator
for the canonical tables. Until that bridge exists, do not call the revised
polylogarithmic bit-cost result a literal cost certificate for the current
direct evaluator.

All source additions in this re-audit are awaiting the user's full local
lake build. The analytic 2/N high-band interior-plus-tail replacement
and repeated-factorization TM2 certificate remain the previously
user-build-green high-mode milestones; this re-audit does not change them.
The lens-cap/high-residual omitted-subtree obligation remains open.

## 2026-12-22 high-mode materialized cache path (source-added; build pending)

Added `HighBandEtaSpectralCachedTables.lean` and imported it from
`FrequencyLocalized.lean` (source commit `1c9a444`; import commit `a279c39`).
This is the concrete implementation path that the preceding word-operation
audit was missing.

The base `HighBandEtaSpectralCachedTables` stores actual arrays, not function
aliases: one shared bump-mass reciprocal; the complete eta-grid sample array;
the shared inverse grid scale; the zero-mode coefficient; positive and
negative DFT coefficient arrays; and positive and negative integration-scalar
arrays. The builder captures the bump-mass reciprocal once for the eta table
and uses the eta table plus the same phase-π cache to construct all signed
coefficients. Array-size and in-range lookup lemmas record the table shapes
and their agreement with the existing sample and coefficient evaluators.

The second layer, `HighBandEtaSpectralKernelCachedTables`, adds a materialized
array of the `M` frequency-independent rational-node weights. These are
built once from the base spectral tables. The cached trapezoid query reads
each stored node weight and computes only the frequency-dependent signed
node phase and final sample product/accumulation; it no longer rebuilds the
two endpoint primitives for every new frequency.

The file includes evaluator-identity bridges: the cached finite primitive
equals the existing dual-π `WithPis` primitive when the precision-`p0` phase
cache is canonical; cached node weights then equal the existing node
evaluator; and the fully materialized trapezoid equals the existing `WithPis`
trapezoid. The precision-`q` π cache remains caller-supplied and is used
identically on both sides. The trapezoid bridge is proved only on
`Finset.range M`, the entries actually consumed by the normalized finite mean.

**Cost-ledger update:** the word-operation ledger now explicitly charges
the concrete array access/materialization path. Each DFT summand includes an
eta-sample array read; each new-frequency query includes a node-weight array
read; and the setup includes
`M + 4L + J + 3` cache-entry materializations (eta samples, signed DFT
coefficients, signed integration scalars, node weights, and shared scalar
entries). The per-mode fixed charge also accounts for coefficient
normalization and the fixed reciprocal/scaling operations used to construct
the integration scalar under the word-operation convention. Revised
certificates and schedules are propagated through the cost files:

- generic cached setup: `(251B+2006B^2)S^5) word operations;
- one new frequency query: `182BS^3) word operations;
- setup including the precision-p0 Machin cache:
  `(11164B+2006B^2)S^5);
- dual precision-p0 / precision-q Machin cache setup:
  `(46675B+2006B^2)S^5).

The schoolbook bit-cost bounds and the separate 1200S-bit width contract are
updated consistently. These are still conditional word-operation bounds:
the schoolbook reduction assumes the stated linear word-width contract, and
the Machin constructions retain their separately charged precision budgets.
The cache-table evaluator identity is source-formalized but both it and the
revised cost cascade await the user's local `lake build`; no build success
is claimed.

Claude's low/mid evaluator files were not touched. The lens-cap/high-residual
omitted-subtree obligation remains open, so this is not a global
`N^(3/10+o(1))` closure.

## 2026-12-22: canonical direct-evaluator bridge for materialized caches

Follow-up source commit `5064da6` strengthens the cache theorem chain.
The canonical positive/negative integration-scalar array lookups now reduce
to the original legacy scalar definitions at precision q. More importantly,
`highBandEtaSpectralPrimitiveRealFixedPointCached_eq_legacy` and
`highBandEtaSpectralKernelTrapezoidValueCached_eq_legacy` identify the fully
materialized cache-backed primitive and trapezoid directly with the original
fixed-point evaluators when both the p0 and q Machin values are canonical.
This closes the intended extensionality bridge at the evaluator boundary;
it does not close the lens-cap analytic obligation. The additional source
theorems also await the user's local build.


## 2026-12-22: cached evaluator build confirmation and multi-query amortization

The user confirmed that the full local `lake build` is green after commit
`b4cc4fc`. This validates the materialized cache-table construction,
positive/negative coefficient lookups, cached primitive/node/trapezoid
identity bridges, and the previously added cache-aware word/bit-cost
cascade as one compiling source state.

Added a reusable multi-frequency cost composition to
`HighBandEtaSpectralBitCostOps.lean` and
`HighBandEtaSpectralBitCost.lean`. The setup is charged exactly once;
for an arbitrary batch of \\(Q\\) frequencies the word-operation envelope is
\[
  (251B+2006B^2)S^5 + 182QB S^3,
\]
and under (Q\le BS^2) this simplifies to
\[
  (251B+2188B^2)S^5.
\]
The matching schoolbook bit-cost theorem retains the explicit \\(Q\\)-term:
\[
 C_{\rm word}W^2\big((251B+2006B^2)S^7+182QB S^5\big),
\]
with the bounded-batch corollary
\[
 C_{\rm word}W^2(251B+2188B^2)S^7.
\]
Additional theorems in `HighBandEtaSpectralBitCost.lean` combine this
batch formula with the exceptional factorial-backed Taylor coefficient
table. That table is charged once, independently of $Q$, yielding the full
setup + batch + Taylor ledger in both the arbitrary-$Q$ and
$Q\\le BS^2$ forms. These statements formalize the intended amortization
when one materialized trapezoid cache is reused for many real-frequency
queries. They do not introduce a distinct batch-evaluation data structure;
they compose the already-proved single-query contract with one-time setup.
The new theorem additions are source-committed and await the user's next
full build.

The materialized high-mode cache evaluator and its amortized word/bit
cost contracts were user-build-green at the preceding checkpoint.

## 2026-12-22: exact Bernoulli small columns plus restricted spectral high columns
(source-added; awaiting the next full local build)

The small-column Bernoulli/spline block was already complete and remains
unchanged. highBand_splineBernS_zero_eq_real_B2 in
HighBandSplineFourierBridge.lean gives the exact identity
\[
\mathrm{splineBernS}(0,1,N,A)
=-\frac12\sum_{a=1}^{A} a\,B_2(\{N/a\}).
\]
highBand_middle_full_bernoulli_eval in HighBandBernoulliPartition.lean
also gives the complete reciprocal-square Fourier evaluation. Do not
duplicate this work or approximate the small columns by a new finite
Fourier prefix.

FrequencyLocalized/HighBandBernoulliMachineBridge.lean now composes the
actual architecture split:

- Columns \(1\le a<A\) contribute exactly
  \[
  -2\pi^2\,\mathrm{splineBernS}(0,1,N,A-1)
  =\pi^2\sum_{a=1}^{A-1}a B_2(\{N/a\}).
  \]
- Columns \(A\le a\le Y\) use the existing restricted
  highBand_restricted_spectral_harmonic_and_minFac_tm2_rpow_certificate.
  The restricted harmonic sum is replaced by the dual-cached floor-grid
  product-pair sum with error at most \(2/N\).

The new
highBand_splineBernS_and_spectral_large_column_total_bit_time_certificate
returns this exact small/large decomposition, the \(2/N\) high-band
approximation error, the actual repeated-factorization TM2 witness and
product correctness, the once-per-product factorization/divisor-generation
work, and the amortized dual-cache bit cost for
\(Q=J_{\rm band}\,|\mathrm{pairSet}|\) actual pair-band queries. The
query-count theorem bounds \(Q\) by the existing work ledger, while cache
setup, both Machin constants, and the Taylor table are charged once. For
every positive slack \(\eta\), the combined factorization and cache-query
bit cost is \(O(N^{3/10+\eta})\), conditional only on the existing external
single-call Nat.minFac subexponential-time premise.

The source also exposes `highBandEtaSpectralKernelFloorGridValueFromTables`:
one shared materialized kernel cache is passed explicitly to each frequency
query, and the canonical-table identity proves equality with the floor-grid
value already used by the pair sum. This ties the multi-query cost to an
actual reusable table-backed evaluator, not a rebuild-per-query wrapper.

This replaces the immediately preceding finite-prefix/terminal-overhang
attempt; that unnecessary intermediate construction has been removed.
The new theorem and import are committed but **awaiting local lake build
validation**. This is the high-mode package, not the global low/mid/high
assembly. Claude's ownership of the Quad*, QuadI2*, and Cubic*
low/middle evaluator files is unchanged.


## 2026-12-22: first bridge compile diagnostics and source correction
The user's first full build of `HighBandBernoulliMachineBridge.lean` found
three related issues: a duplicated unattached doc-comment before the first
cached-query declaration; a missing direct import of
`HighBandEtaSpectralCachedTables.lean` (the file defining
`HighBandEtaSpectralKernelCachedTables`,
`highBandEtaSpectralBuildKernelCachedTables`, and
`highBandEtaSpectralKernelTrapezoidValueCached`); and a floor-grid identity
proof whose broad `simp` invocation cascaded into an unresolved placeholder.
Source commit `c902e13` adds the cache-table import, merges the duplicate
docstrings, and proves the floor-grid result directly from the already-proved
dyadic table identity. The same update raises the file heartbeat budget to
1,000,000 for the large combined theorem after the reported 200,000-heartbeat
timeout.

This is a source correction, **not yet a green-build claim**. The updated
bridge still needs a complete local `lake build`; GitHub reports no CI status
or push workflow run for the commit. No low/mid Claude-owned files were
modified, and the exact Bernoulli/small-column architecture and (2/N)
restricted high-band error are unchanged.


## 2026-12-22: high-mode certificate confirmed green; cache reuse made explicit

The user confirmed that the full local build is green after source commit
`c902e13`. This validates
`highBand_splineBernS_and_spectral_large_column_total_bit_time_certificate`
as a standalone high-mode certificate, conditional on the explicit external
single-call `Nat.minFac` subexponential-bit-time premise. In its stated
parameter range (`Y^30 ≤ N^11`, `1 ≤ A ≤ Y`,
`N^(1/15) ≤ H`, and `N ≥ N₀)), it gives:

- exact (B_2({N/a})) evaluation for columns (1\le a<A);
- replacement of the restricted (A\le a\le Y) high-band harmonic sum by a spectral pair sum with error at most (2/N);
- a real repeated-factorization TM2 output witness and product correctness;
- once-per-product factorization/divisor-generation work and the amortized dual-cache bit-cost bound (O(N^{3/10+\eta})).

Thus the former 95–98% high-band estimate should now be read as completion of
the standalone conditional high-mode certificate. It was never a statement
that the *entire* (3/10) proof was 95–98% complete. The low/middle evaluator
and final global assembly remain independent major work packages.

A follow-up source change in commits `67a96e8`, `1209d4e`, and `7eefdb5` strengthens
the implementation interface: `highBandEtaSpectralCachedPairApproxSum`
takes one materialized kernel-cache object outside both finite sums, so the
whole pair batch reuses the same node-weight/DFT/scalar tables. The
canonical-cache theorem proves this batch is exactly equal to the former
scheduled pair sum, and the main certificate now states its approximation
using that explicit shared-cache batch. **This latest follow-up awaits a
fresh full local `lake build`; only the preceding `c902e13` source state is
user-confirmed green.**

## 2026-12-22 correction: companion subexponential theorem is proved

The one-call deterministic subexponential `Nat.minFac` theorem is already
formally proved in `IsaacRudich/SubexponentialDeterministicFactoring`.
`Solution.lean` proves `Factoring.subexponentialRate` by
`Factoring.Aux.subexponentialRate`; the latter is assembled in
`FactoringAux/UniMain.lean` from `subexp_of_poly UniReq uniC_cost uniReq_exp`.
The statement constructs one finite-alphabet binary TM2 machine for
`Nat.minFac`, with a `C_k * 2^(n/k)` bound for every `k ≥ 1`.

This is the exact theorem abstracted by the local
`HighBandSubexponentialBitTime` and `HighBandMinFacMachine` interfaces.
The local repeated-call wrapper supplies the full-factorization machine
composition that the companion repository explicitly leaves out. Thus the
mathematical factoring ingredients are proved across the two Lean projects;
the local high-mode theorem still has explicit `M`/`hTime` parameters only
because the companion proof has not yet been integrated into this Lake graph.

Integration obstacle: the companion project is pinned to Lean/Mathlib
v4.35.0, while `DirichletDivisor` uses Lean v4.37.0 and Mathlib commit
`b19a33db3379b26e9dd8e640ee93c4f0548fca0a`. The remaining task is a
compatibility port/import and a direct conversion from `Factoring.subexponentialRate`
to the local `HighBandMinFacMachine` plus `HighBandSubexponentialBitTime`.
Do not describe the single-call subexponential result as unproved.

## 2026-12-22: low-mode evaluator — recursive Mordell remainder

The low-mode audit found that several primitives previously listed as missing are already
implemented: fixed-point π and √2/θ, rounded complex reciprocal/division, Gaussian-moment
initial values and recurrence, and separate fixed-point entire/Watson kernel branches. The
remaining gap is their composition into one low-mode evaluator, plus fixed-point coefficient
generation and rational phase range reduction.

Two new modules advance the coefficient/remainder side:

- `MordellCoefRecursive.lean` defines a finite-stage recurrence for the Taylor coefficients
  of `exp(-πσz²)/cosh(πθz)`. It proves each diagonal coefficient equals the analytic Cauchy
  coefficient already used in `MordellRemainder`, and exposes the exact successor recurrence.
- `MordellRemainderRecursive.lean` substitutes those recursive coefficients into the remainder,
  half-line, and full Mordell-kernel approximants. The recursive and analytic approximants are
  proved exactly equal, so the existing parameter theorem retains its original `2^-p` accuracy
  without an added error term.

Both modules are imported into `FrequencyLocalized.lean`. They are source additions awaiting
the next user-run full build. This closes the algebraic specification gap for the remainder
coefficients, but not their GFx implementation/error propagation or the final low-mode bit-cost
certificate. Claude's `Quad*`, `QuadI2*`, and `Cubic*` middle-mode files were not modified.


## 2026-12-22: fixed-point step for the recursive low-mode coefficients

`MordellCoefFixedPointStep.lean` defines the fixed-point convolution update for the
Mordell remainder coefficients using the existing GFx arithmetic. It proves a one-step
error bound in terms of the errors in the Gaussian coefficient, cosh coefficients, and
previous coefficient words, plus one (2^{-p}) rounding charge per product. A second theorem
specializes the generic ledger to the exact recursive coefficients `mordellCoefRec`.

This moves beyond a formal recurrence: the arithmetic shape of one coefficient update and its
numerical error propagation are now explicit. The user confirmed a full repository build green
through this module on 2026-12-22.


## 2026-12-22: persistent low-mode fixed-point coefficient table

`MordellCoefFixedPointTable.lean` now provides the iterative GFx layer on top of the
one-step convolution update:

- `mordellCoefFxTable p gHat hHat n k` is the stage-n coefficient store. The new diagonal
  word is formed by one `mordellCoefRecStepFx` call with the previous-stage table as its
  lookup function.
- `mordellCoefFxTable_succ_of_le` proves persistence: every coefficient with index at most
  n is unchanged at stage n+1. `mordellCoefFxTable_succ_head` identifies the newly appended
  diagonal word with the actual rounded convolution program.
- `mordellCoefFxErrorBudget` records the accumulated numerical error, with
  `E₀=δ₀` and
  `Eₙ₊₁=Eₙ+δg+(n+1)(2^{-p}+δh B_c+(B_h+δh)Eₙ)`.
  The theorem `mordellCoefFxTable_error` proves that, under uniform h/g input-error
  assumptions and uniform exact-coefficient bounds, every stored coefficient through index n
  is within Eₙ of the exact recursive Mordell coefficient.

This closes the *table iteration and induction* part of fixed-point coefficient generation,
but does not yet instantiate the h/g input words or show that Eₙ is small for the chosen
Mordell truncation schedule. The module is imported by the frequency-localized umbrella and
awaits the next user-run full build. Remaining low-mode tasks are concrete h/g word constructors
and bounds, propagation through the factorial/rate-weighted `Rapprox` sum, rational phase
reduction for the theta prefactor/boundary, and the complete kernel bit-cost certificate.
The middle-mode `Quad*`/`Cubic*` files remain outside this workstream.


## 2026-12-22: rational fixed-point unit-phase evaluator

`FixedPointUnitPhase.lean` adds a concrete rational-phase path to the low-mode fixed-point
library and is imported by `FrequencyLocalized.lean`.

- `centeredResidue` reduces an integer numerator modulo its positive denominator into
  [-b/2,b/2]. The theorem `unitPhase_rat_centered` proves this leaves the exact unit phase
  unchanged.
- `ratUnitPhaseAngle` converts the centered angle to an integer using the Machin π word
  `piFx P` and rounded integer division. The explicit angle error is
  `2^{-(q+1)} + 20(P+1)2^{-P}`.
- `ratUnitPhaseFx` runs `GFx.expIwide` on that integer. Its error theorem combines the
  wide-exponential arithmetic error with the bound `epsilon * exp(epsilon)` for replacing
  the exact angle by its rounded representation.
- The input-range obligation is discharged internally: for q≥1 and P≥10,
  `ratUnitPhaseAngle_abs_le_four` proves the rounded angle is within 4·2^q, using
  the centered-residue bound, π approximation error ≤1/4, and π<3.1416. Thus the evaluator
  theorem needs only q≥5 and P≥10, not a caller-provided range hypothesis.

This source addition awaits the next local full-build confirmation. It closes the generic
rational-to-GFx phase conversion, but the actual `thetaPrefactor`/`thetaBoundary` routines
still need to feed their rational arguments into this interface, and the phase-word operations
must be added to the assembled kernel bit-cost ledger. The Gaussian/cosh coefficient
constructors and weighted `Rapprox` sum error ledger also remain open.

## 2026-12-23 low-mode: theta phase arguments wired to rational fixed point

ThetaRationalPhase.lean converts the normalized rational theta data into
the two actual phase words used at each recursion level. The prefactor phase
uses a denominator bounded by 8S²D; a natural-index boundary phase uses a
denominator bounded by 8SD. Both are fed into ratUnitPhaseFx, and both have
explicit error theorems for the corresponding unitPhase factors. The file is
imported by FrequencyLocalized.lean.

This is the phase-factor bridge only. It does not yet evaluate the
1/sqrt(2τ) amplitude or assemble the fixed-point thetaPrefactor and
thetaBoundary values, and it does not close the full low-mode bit-cost
certificate. Awaiting local full-build validation.

## 2026-12-23 low-mode: complete prefactor word and boundary multiplication

ThetaRationalPhase.lean now goes beyond converting phases. From the rational
normalized data it constructs the amplitude 1/sqrt(2τ) using sqrtRatFx,
forms the full fixed-point theta prefactor with one rounded multiplication,
and proves an error bound combining amplitude, phase, and multiplication
rounding.

It also supplies the exact i/2 word and a boundary-term multiplication stage.
Given a fixed-point word approximating the appropriate Mordell-kernel
boundary value, the phase × kernel × i/2 calculation has a proved error
ledger. This is the interface to a future fixed-point Mordell-kernel
constructor; it does not itself construct that kernel word.

The module is imported by FrequencyLocalized.lean. The new code is
source-added and awaits the user's local build; concrete kernel-word
construction and bit-operation accounting remain open.

## 2026-12-23 low-mode: concrete fixed-point coefficient input programs

MordellCoefFixedPointInputs.lean replaces the abstract coefficient input
functions by integer constructors. For sigma=sn/sd, the Gaussian coefficient
word uses one rounded division of the exact rational expression built from
piFx(P), sn, sd, and k!. The cosh coefficient word similarly uses one
rounded division built from piFx(P) and j!, followed by the exact i^k
four-cycle rotation. Odd Gaussian/cosh indices are encoded as exact zero.

A generic theorem now bounds the error of converting any rational real
number into a scale-p GFx word by 2^(-(p+1)). Separate lemmas identify
the h/g scalar words with their exact rational expressions using the
Machin approximation piHat=piFx(P)/2^P.

The input constructors are imported by FrequencyLocalized.lean. The
remaining numerical bridge is the piHat-to-pi perturbation bound on a
finite truncation range, followed by instantiation of the coefficient
table error recurrence. This is source-added and awaits local Lean
validation.


## 2026-12-23 low-mode: concrete coefficient table and weighted remainder bridge

The user confirmed a full repository build green through commit
\`5659677\`. This validates the concrete finite-cutoff coefficient-input
bounds and their instantiation in \`mordellCoefFxTable_error_concrete\`:

- The Gaussian and cosh input streams are built from integer rational
  constructors using \`piFx(P)\); odd coefficients are represented by exact
  zero words.
- Finite-range error theorems include both the scale-\(p\) division rounding
  and the Machin-\(\pi\) perturbation.
- The exact cosh coefficients and recursive Mordell coefficients have
  explicit finite-cutoff norm envelopes.
- The finite-stage GFx table error theorem is now instantiated with these
  concrete input functions, with no uniform-in-all-indices hypotheses.

The following source addition, **awaiting the next local build**, is
\`MordellRemainderFixedPoint.lean\`. It provides a weighted fixed-point
remainder sum with one rounded multiplication per term and an explicit
aggregate error:
\[
J\left(2^{-p}+\delta_c B_w+(B_c+\delta_c)\delta_w\right).
\]
The coefficient-side errors and bounds are discharged from the concrete
integer inputs and the persistent table. The theorem
\`mordellRapproxRecursiveConcrete_error\` specializes the result to the
factorial/rate-weighted \`RapproxRecursive\` sum, leaving only the fixed-point
weight stream and its error/norm bounds as explicit inputs. The new module
is imported by \`FrequencyLocalized.lean\`.

**Scope estimate (2026-12-23):** approximately 50–55% of the low-mode
fixed-point evaluator construction is complete, measured by the major
implementation/proof components rather than source-line count. The analytic
Mordell approximation and parameter/error theorem are in place; core GFx
arithmetic, the Watson and entire-series evaluator branches, rational phase
conversion, the theta prefactor/boundary multiplication interfaces, and now
the concrete coefficient table are formalized. The complete low-mode
evaluator is not yet assembled. The largest remaining items are:

1. Construct the fixed-point factorial/rate weight stream
   \(j!/(mordellRate(u+K))^{j+1}\), with its own finite error ledger, and
   validate the weighted remainder bridge.
2. Assemble the fixed-point \(E\)-series branch, the weighted remainder,
   their regime selector, and the full \(K\)-kernel word.
3. Connect the rational theta prefactor and boundary routines to the
   constructed kernel word and complete the normalized recursion/shift path.
4. Prove a concrete bit-width/bit-operation schedule for the composed low-mode
   program and insert it into the low-band cost ledger.

A stricter estimate counting the **end-to-end evaluator plus its bit-cost
certificate** is approximately 35–40% complete. The current percentage is
not a claim that the low-mode runtime theorem or global \(N^{3/10+o(1)}\)
closure is complete. Claude's middle-mode \`Quad*\`, \`QuadI2*\`, and
\`Cubic*\` ownership is unchanged.

## 2026-12-23 low-mode: concrete factorial / reciprocal-rate weight words

`MordellRemainderFixedPoint.lean` now adds a concrete integer program for
the Taylor-remainder weights. It reuses the already-proved rational
reciprocal-rate constructor `ratInvFx` from `FixedPointWatsonInputs.lean`;
there is no new analytic approximation to the Mordell rate.

For each index j, the program starts with the scale-p reciprocal-rate word,
forms its (j+1)-st power by repeated rounded `GFx.mulR` operations, encodes
j! exactly as an integer word, and rounds the final product. The new error
theorem propagates the existing `ratInvFx_error` estimate through the
repeated powers and factorial multiplication. Its explicit envelope is

    2^(-p) + j! * (j+1) * (delta_r + 2^(-p)) *
      max(1, ||r|| + delta_r)^(j+1),

where delta_r is the existing rational reciprocal-rate error bound.
The rational specialization `mordellRapproxWeightFxRat_error` proves the
per-index bound against `mordellRapproxWeight`.

**Validation state:** this source update is not yet validated by a local
Lean build. The user-confirmed green build predates these additions.
The weighted-remainder sum theorem still has an explicit weight-stream
contract: the next step is to derive a uniform error delta_w and a uniform
norm bound B_w for all j<Jr, then discharge that contract and close the
finite weighted sum.

The implementation-progress estimates above are therefore unchanged until
this source compiles and the uniform finite-cutoff bridge is in place.
Claude's middle-mode `Quad*`, `QuadI2*`, and `Cubic*` ownership is unchanged.

## 2026-12-23 low-mode: finite reciprocal-rate weight contracts discharged

`MordellRemainderFixedPoint.lean` now adds the finite-cutoff bridge from the
per-index reciprocal-rate word estimate to the weighted remainder sum. The
uniform error envelope is the sum of the proved per-index error bounds over
`range Jr`; the uniform analytic weight norm envelope is the corresponding
sum of factorial/rate norm bounds. Each individual term is bounded by its
finite sum using nonnegativity, so no monotonicity estimate for factorials
or powers is needed.

The new theorem `mordellRapproxRecursiveConcrete_error_rat` instantiates
`mordellRapproxRecursiveConcrete_error` with the actual rational integer
weight program `mordellRapproxWeightFxRat`. It discharges both the uniform
weight error and norm hypotheses internally. Thus the recursive finite
Taylor remainder now has a complete concrete GFx evaluation theorem,
assuming rational positive data for `u+K` and the existing coefficient
table cut-off hypotheses.

**Validation state:** source-added, awaiting the next local build. The
user-confirmed green build was before this finite-cutoff bridge. Once green,
the next low-mode target is the fixed-point `Eapprox` evaluator (Watson and
entire branches), followed by regime selection and assembly into the full
Mordell kernel word. Middle- and high-mode ownership remains unchanged.


## 2026-12-23 low-mode: finite reciprocal-rate remainder bridge validated

The user has now confirmed a full repository build green after the finite
reciprocal-rate weight contracts and
`mordellRapproxRecursiveConcrete_error_rat`. This validates the concrete
finite Taylor-remainder evaluator: the fixed-point factorial/rate words are
constructed from the rational reciprocal-rate program, and both the uniform
weight-error and analytic weight-norm contracts are discharged over the
actual finite cutoff.

The next source addition is `MordellEFixedPoint.lean`, now registered in
`FrequencyLocalized.lean`. It defines a rational-input GFx branch dispatcher.
The Watson branch uses the existing `rhoRe` and `ratInvFx` constructors and
carries their explicit arithmetic errors into the chain estimate. The entire
branch uses `wFxRat`, the integer-square-root initial values, and the existing
two-chain estimate. It also handles the endpoint `v=0` by making the odd
initial word exactly zero. The theorems
`mordellEFx_error_to_Eapprox` and `mordellEFx_error_to_mordellE` give the
selected branch's arithmetic error and then add the analytic
truncation/Watson-tail error.

**Important effectiveness boundary:** the current dispatcher still uses
the analytic `useWatson` predicate, and the entire-branch term count still
uses the real ceiling `ceil(2w)` from the analytic evaluator. The module
assembles and certifies both arithmetic branches, including the `v=0`
endpoint, but is not yet an integer-only algorithm. The next implementation
must replace both decisions with rational/integer data: a conservative
lower-bound test for entering Watson, and a rational upper-bound term count
for the entire branch. The fallback entire-series error must remain valid
even when Watson would also have been admissible.

**Validation state:** the E-dispatcher and umbrella import are source-added
and awaiting the next local build. No progress percentage is increased until
this module compiles. After validating it, the next low-mode step is to make
the selector and cutoff fully effective, then combine the E evaluator with
the concrete recursive Taylor-remainder evaluator across the finite half-line
expansion and assemble the shifted full kernel word. Claude's middle-mode
ownership and the validated high-mode chain remain untouched.


## 2026-12-23 low-mode: effective integer E selector and cutoff

The user confirmed a full repository build green after
`MordellEFixedPoint.lean`, validating the rational-input fixed-point E
branch assembly and its arithmetic-plus-analytic error theorem.

The new module `MordellESelector.lean` is now registered in the umbrella and
adds the two integer-only decisions that were missing from that assembly:

- `mordellWatsonSafeSelector` is a Bool computed entirely from natural-number
  comparisons. It enters Watson only when
  [
    (4N+2)v_d^2 s_n le 3v_n^2 s_d,
  ]
  which is sufficient for the analytic Watson condition because (3<pi).
  The theorem `mordellWatsonSafeSelector_sound` proves this implication.
  A false result only selects the entire-series fallback; it does not claim
  that Watson is analytically unavailable.
- `mordellEntireBaseCutoff` is the integer quotient
  [
    leftlfloor
      \frac{8v_n^2s_d}{v_d^2s_n}
    ightfloor+1.
  ]
  The theorem `mordellEntireBaseCutoff_spec` proves that it dominates
  (lceil 2wceil), using (pile4). Adding (m) gives
  `mordellEntireCutoff`, with its corresponding domination theorem.
- `mordellEFxEffective` is a GFx dispatcher whose branch choice and
  entire-series term count use only Bool/Nat computations. It no longer
  evaluates a real inequality or a real ceiling while constructing the
  integer program.

**Remaining certificate step:** the new selector and cutoff have individual
soundness proofs, but the composed approximation theorem for
`mordellEFxEffective` is not yet present. In particular, the entire branch
uses a possibly longer prefix than the analytic `ceil(2w)+m) prefix. The
next step is to reindex the entire-chain error theorem at
(m'=K_{\rm integer}-\lceil2w\rceil), prove (m'\ge m), and combine its
arithmetic error with `mordellE_trunc_eps). The Watson branch can then reuse
the already validated E-approximation theorem and the selector soundness
lemma.

**Validation state:** `MordellESelector.lean` and the umbrella import are
source-added and awaiting the next local build. The just-confirmed green build
validates the preceding E-dispatcher, not this new selector delta. Progress
percentages remain unchanged until the selector module compiles and its
composed error theorem is established. Claude's middle-mode ownership and
the validated high-mode chain remain untouched.


## 2026-12-23 low-mode: effective E certificate and half-line composition

The user confirmed a full repository build green after the integer Watson
selector and quotient-sized entire cutoff. This validates the selector's
soundness theorem, the cutoff domination theorem, and the computable
Nat/Bool branch dispatcher.

The post-green source delta now adds the composition theorem
`mordellEFxEffective_error_to_mordellE`. It proves that the actual effective
dispatcher approximates the analytic Mordell E-function:
- On the Watson branch it uses selector soundness and the already-proved
  Watson arithmetic certificate.
- On the fallback branch it evaluates the entire series to the actual longer
  integer cutoff. It reindexes the two-chain error theorem by
  `m' = K_integer - ceil(2w)`, proves `m' >= m`, and pays the requested
  `2^(-m)` analytic truncation tail. Thus it remains valid even when the
  conservative selector falls back in a region where Watson would also work.

The new `MordellHalfFixedPoint.lean` module, already registered in the
umbrella, composes the E samples and recursive Taylor remainder into the
finite half-line expansion:

- `mordellHalfExactRecursiveApprox` is the exact-E comparison target. This
  is important: because the integer selector is conservative, its fallback
  may select the entire series even when the analytic `Eapprox` chooses
  Watson. The half-line proof therefore compares samples directly with
  `mordellE`, not with the analytic branch-dependent `Eapprox`.
- `mordellHalfPositiveShiftNumerator` and
  `mordellHalfNegativeShiftNumerator` turn the rational shifts
  `u+(2l+1)/2` and `-u+(2l+1)/2` into natural-number numerators over
  `2u_d). Their soundness lemmas use the half-line range
  `-1/2 <= u <= 1/2).
- The positive and reflected negative E-word streams use
  `mordellEFxEffective` at each shifted rational point. The corresponding
  error theorems retain an explicit per-sample Watson precision schedule.
- The positive and negative half-line evaluators now accept the concrete
  recursive remainder word generated by the existing coefficient table and
  factorial/reciprocal-rate construction. Their error bounds include the
  finite E-sample error sum, the concrete coefficient/weight remainder
  budget, and the analytic Taylor-remainder tail.
- `mordellHalfPairEffectiveFx_error` combines the two one-sided bounds
  before the theta prefactor is applied.

**Validation state:** all of the E-effective composition and half-line source
changes are post-green and await the next local Lake build. The previously
confirmed green build validates the selector/cutoff layer, not these new
composition theorems. No progress percentage is increased yet.

**Next low-mode step:** discharge the per-sample Watson precision schedule
from the chosen parameter schedule, then connect the paired half-line output
to the fixed-point theta prefactor/phase word. This will complete the
fixed-point Mordell kernel value before the remaining operation-width and
bit-cost ledger. Claude's middle-mode ownership and the validated high-mode
chain remain untouched.


The half-line source has since been extended beyond the initial stream-generic
bridge. It now contains:
- Exact rational numerator/denominator identities for both shifted sample
  streams, using `Int.toNat` only after proving the relevant shifted
  numerator is nonnegative from (-1/2\le u\le1/2).
- Pointwise error theorems for the positive and reflected effective E-word
  streams, with a per-sample Watson precision schedule.
- Positive and negative half-line theorems that plug those E streams into the
  concrete recursive Taylor-remainder word. The remainder error is no longer
  an abstract stream assumption: it is instantiated by
  `mordellRapproxRecursiveConcrete_error_rat` using the existing coefficient
  table and rational factorial/reciprocal-rate weight program.
- A paired half-line error theorem that adds the positive and reflected
  one-sided error budgets before the theta phase is applied.

This is still a pre-prefactor kernel stage. The paired result has not yet
been multiplied by the fixed-point theta phase word, and the per-sample
Watson precision schedule still needs to be discharged from the concrete
parameter schedule.

**Validation state:** these additional half-line theorems and the latest
effective-E composition proof are source-added after the last user-confirmed
green build. The umbrella already imports `MordellHalfFixedPoint.lean`.
The next local build should check the selector composition and the complete
half-line dependency chain. Progress percentages remain unchanged pending
that build. Claude's middle-mode files remain untouched.


## 2026-12-23 low-mode: repair effective E composition diagnostics

The user reported that the first post-green build of the effective E
composition failed in `MordellESelector.lean`. The source has now been
repaired for the reported diagnostics:

- Closed the missing outer parenthesis in
  `mordellEntireFxEffectiveArithmeticErrorBound`, which caused the parser
  to treat the following doc comment as part of the definition.
- In both cutoff-index arguments, made the relation
  `J + m <= K` explicit by rewriting the quotient-cutoff specification
  through named equalities for the analytic ceiling and integer cutoff.
  The derived identities `J + (K-J) = K` and `K-J = m'` are now reduced
  using those local natural-number facts, rather than asking `omega` to
  reconstruct the opaque real-ceiling relation.
- Reworked the entire-branch arithmetic-error comparison to normalize
  `entireFx`'s actual prefix and `entireApprox`'s reindexed margin through
  separate named equalities.
- Replaced the fallback triangle proof's duplicated expansion of the large
  `entireFx` expression by a direct triangle inequality on the effective
  dispatcher, and supplied the nonnegative truncation prefactor explicitly
  instead of invoking the expensive generic positivity search.

**Validation state:** these are source fixes for the user's reported
diagnostics and are awaiting the next local build. No new build-green claim
is made for `MordellESelector` or its downstream half-line module.


## 2026-12-23 low-mode: uniform Watson budget and fixed-point boundary bridge

The user subsequently confirmed the selector and half-line assembly build green.
After that checkpoint, the low-mode source was extended:

- Added `mordellWatsonFxBudget_of_power_precision` in
  `MordellESelector.lean`. Under `8*N <= 2^p` and `P >= 10`, it
  discharges the Watson rho-precision condition uniformly for every positive
  shifted sample where the Watson selector fires.
- The concrete positive and reflected half-line remainder theorems now accept
  the single uniform precision premise `8*N <= 2^p`; they construct the
  pointwise sample schedule internally. The more general stream-level
  interfaces retain their explicit per-sample contracts.
- Added `MordellKernelPairFixedPoint.lean`. It defines integer Gaussian
  words for the alternating half-line sums and remainders, pairs the positive
  and reflected streams, multiplies by the rational phase word for
  `mordellTheta = unitPhase (1/8)`, rounds the product once, and conjugates.
  Its kernel error theorem combines the two half-line budgets, rational-phase
  error, and product-rounding error.
- Added `mordellThetaBoundaryTermPairEffectiveFx_error`, which passes that
  fixed-point kernel word into the existing `thetaBoundaryTermFx_error`.
  The half-line norm bound also supplies the required exact-kernel magnitude
  bound because the Mordell theta factor has unit norm.
- Registered the new module in `FrequencyLocalized.lean`.

**Validation state:** the user-confirmed green build predates these new
uniform-budget and kernel/boundary composition changes. All of the above is
source-added on `main` but awaits a local Lake build. No progress percentage
is increased pending compilation. The next check should build
`MordellESelector`, `MordellHalfFixedPoint`, and
`MordellKernelPairFixedPoint`, followed by the full project. If this is
green, the remaining low-mode work is to feed the concrete positive/negative
remainder specializations into the new boundary theorem, connect the separate
theta prefactor amplitude/phase word, and then close the operation-width and
bit-cost ledger. Claude's middle-mode files and the confirmed high-mode chain
remain untouched.


## 2026-12-23 low-mode: repair Mordell kernel-pair assembly build errors

The user tested the new `MordellKernelPairFixedPoint.lean` module and reported
four localized diagnostics. The source was repaired:

- Added a real-algebra normalization to the imaginary-component proof of
  `mordellGFxConj_val`.
- Replaced the two recursive-simp-heavy half-line word decoding proofs with
  explicit real/imaginary component identities. The signed complex powers are
  converted locally, rather than installed as global simp rewrites; the finite
  sums are then normalized through cast/sum identities.
- Removed a redundant `rfl` after the target equation had already been
  closed by rewriting with `mordellInt_split`.
- Replaced a no-op `dsimp` in the kernel norm-bound proof with the direct
  positivity arithmetic.
- Normalized the finite rational sums by combining the sum of quotients before
  clearing denominators.

**Validation state:** these source repairs are on `main` but await the next
local Lake build. They do not change the mathematical hypotheses or error
budgets. Next build the kernel-pair module, then the full project. No green
claim is made until the user confirms compilation.


## 2026-12-23 low-mode: one-step fixed-point theta recursion

The user confirmed the concrete Mordell boundary assembly builds green. The
next source layer is now added in
`ThetaEvalFixedPointStep.lean`, and it is registered in
`FrequencyLocalized.lean` in the same change sequence.

The new word `thetaEvalFixedPointStep` performs the actual fixed-point
arithmetic shape of one no-direct-sum theta-reduction step:
- multiply the complete amplitude-and-phase prefactor word by the previous
  recursive theta word, with optional Gaussian conjugation;
- subtract the two supplied boundary words; and
- add the product and boundary difference.

The new decoded-value theorem confirms that addition, subtraction, and
conjugation are exact in the integer Gaussian representation, leaving only
the one rounded prefactor multiplication. The error theorem propagates an
arbitrary previous-value error and magnitude bound together with two
independent boundary-word error bounds. In particular, it uses the existing
`thetaPrefactorFx_error` theorem and makes the scale amplification explicit:
`(1/sqrt(2τ) + ε_pref) * ε_previous + ε_pref * B_previous`,
plus one multiplication-rounding unit and the two boundary errors.

**Validation state:** this module and its umbrella import are source-added on
`main` and await the next local Lake build. This does not yet instantiate
the two boundary contracts at a concrete recursion schedule, prove a uniform
recursive-value magnitude bound, or provide the end-to-end fixed-point
`thetaEval'` evaluator. The next stage is to discharge the boundary-word
contracts using the concrete Mordell boundary theorem and align the two
boundary shifts with the centered interval required by the half-line
expansion. Claude's middle-mode files and the validated high-mode chain
remain untouched.


## 2026-12-23 low-mode: exact integer shifts of the Mordell kernel

The user confirmed the one-step fixed-point theta reduction error theorem
builds green. The next boundary issue is now addressed at the analytic
identity level in the new module `MordellKernelIntegerShift.lean`, which is
registered in the umbrella.

The boundary argument supplied by the theta recursion need not itself lie
in the centered interval used by the paired half-line expansion. The existing
Mordell step-1 equation gives
`K(x+1) = G(x) - K(x)`, where
`G(x)=2/sqrt(2τ) * unitPhase(-1/8-(x+1/2)^2/(4τ))`.
The new theorem `mordellK_integerShift` iterates this equation exactly:
[
 K(v+b)=(-1)^bK(v)+
   sum_{j<b}(-1)^{b-1-j}G(v+j).
]
This is proved for every natural shift length, not just the one or two shifts
expected in the current normalized boundary range. In particular it supplies
the exact correction needed to move a boundary kernel argument into
`[-1/2,1/2]` before invoking the concrete paired half-line evaluator.

**Validation state:** the new source and umbrella import are on `main`, and
await local Lake validation. The next step is to give the Gaussian correction
terms their own rational-phase fixed-point words, prove a centered rational
representative for each actual boundary argument, and compose the shifted
kernel word with the boundary evaluator. Claude's middle-mode files and the
validated high-mode chain remain untouched.


## 2026-12-23 low-mode: repair integer-shift induction diagnostics

The user reported two compiler diagnostics in
`MordellKernelIntegerShift.lean`:
- A redundant `omega` after `congr 1` in the finite-sum exponent
  normalization, where congruence had already closed the goal.
- The exponent identity in the negated finite sum needed the index bound
  extracted explicitly from `Finset.mem_range`.

The source repair removes the redundant tactic and introduces
`hjlt : j < b := Finset.mem_range.mp hj` before asking `omega` to prove
`b - j = (b - 1 - j) + 1`. No mathematical statement or hypothesis is
changed. The module remains registered in
`FrequencyLocalized.lean` (verified after the repair).

**Validation state:** source repair is committed on `main`; awaiting the
user's next targeted module build and full `lake build`.


## 2026-12-23 low-mode: fixed-point Mordell shift Gaussians

The user confirmed the exact arbitrary-integer Mordell kernel shift identity
builds green. The next numerical bridge is now added in
`MordellKernelShiftFixedPoint.lean`, registered in the umbrella.

The key simplification is exact:
[
 G_	au(x) =
 \frac{2}{sqrt{2	au}},
   operatorname{unitPhase}!left(-\frac18-
        \frac{(x+1/2)^2}{4	au}ight)
 = -2i,	hetaPrefactor(x+1/2,	au).
]
Thus no new exponential or phase implementation is needed. The module applies
the exact integer-coordinate map `(re,im) ↦ (2 im,-2 re)` to the existing
certified theta-prefactor word. It also proves that adding an integer and
then one half preserves rationality with denominator bound (2S), so the
same constructor can be used at every correction point (v+j).

The module supplies:
- exact decoding of the rotated/scaled Gaussian word;
- the exact analytic identity with the Mordell step-1 correction; and
- an explicit numerical error bound, exactly twice the already-certified
  prefactor error, with no additional fixed-point multiplication rounding.

**Validation state:** the source and umbrella import are on `main` and await
local build validation. After validation, the next composition is a finite
signed correction-sum word for `mordellK_integerShift`, followed by an
integer quotient constructor for the centered rational representative of
the actual boundary argument. Claude's middle-mode work remains untouched.


### Follow-up proof repair — 2026-12-23

The first local compile of `MordellKernelShiftFixedPoint.lean` exposed an
over-strong decoding statement: a rounded fixed-point prefactor cannot decode
exactly to the analytic prefactor. The decoding theorem now states the exact
identity it actually proves, namely that the Gaussian word is `-2i` times
the *represented* prefactor word. The separate error theorem compares that
represented word with the analytic Gaussian using twice the certified
prefactor error. Its analytic identity now receives the positivity premise
`hτ0 : 0 < τ` (rather than the rationality witness).

The full umbrella build also exposed a separate method-notation resolution
problem in `AiryRegimeEval.lean`; the two regime-error theorem applications
now use the explicit `SaddleRegimeOK.err` name.

**Validation:** these source repairs are pushed to `main`; a targeted build
and full `lake build` are still required. No mathematical assumptions were
added, and the `MordellKernelShiftFixedPoint` import remains in the umbrella.


## 2026-12-23 low-mode: finite fixed-point integer-shift composition

The user confirmed the Gaussian correction evaluator builds green. The next
module, `MordellKernelShiftSumFixedPoint.lean`, now composes the full
arbitrary-integer step-1 recurrence at one fixed-point scale and is registered
in the umbrella.

For a base word `kHat` approximating (K(v)) and correction words
`gHat j` approximating (G(v+j)), it constructs
[
 (-1)^b\widehat K(v)+
 \sum_{j<b}(-1)^{b-1-j}\widehat G(v+j).
]
Both the alternating coefficients and the accumulation are exact in integer
Gaussian coordinates. The decoder theorem identifies this word exactly with
the corresponding complex expression. The error theorem proves linear
propagation:
[
 \text{error at }v+b \le
 \varepsilon_{\rm base}+b\,\varepsilon_{\rm Gaussian}.
]

A concrete family constructor now supplies every correction word from
`mordellKShiftGaussianFx`. Rationality of (v+j+1/2) follows from the
existing denominator-doubling lemma, so the same certified prefactor evaluator
works uniformly for all correction indices. The specialized error theorem
uses the already-proved Gaussian bound and pays only the expected factor (b);
there is no additional rounding in the finite sum itself.

**Validation:** source and umbrella registration are on `main`; awaiting the
targeted and full Lake builds. After that, the next step is to construct the
centered rational representative (u=v+b) for the actual theta-boundary
argument and feed the paired half-line kernel word into this shift composer.
The work remains in low mode; Claude's middle-mode files are untouched.


## 2026-12-23 low-mode: centered rational boundary arguments

After the user validated the finite fixed-point integer-shift composition,
`MordellBoundaryCenteredRep.lean` was added and registered in the umbrella.

For the actual Mordell argument
[
u=z+(2n-1)\tau-m+\tfrac12,
]
with (z=r/s), (s\le S), and (\tau=t/(2v)), (v\le D), the module
constructs the explicit common-denominator representation
[
u=\frac{2rv+s,t(2n-1)-2svm+sv}{2sv}.
]
It proves the denominator is positive and at most (2SD).

It then uses the existing centered modular residue to split this rational as
[
u=u_0+k,\qquad |u_0|\le\tfrac12,\quad k\in\mathbb Z,
]
retaining the same denominator bound. The decomposition is exact: centering
does not introduce numerical error. This gives the required input-domain
bridge for the half-line evaluator and exposes the integer shift needed by
the already-certified recurrence composer.

**Validation:** module and umbrella import are pushed to `main`; targeted
and full Lake builds await local validation. A remaining composition detail
is to handle both signs of the integer quotient, since the canonical quotient
can be negative. The next formal step is the downward version of the
Mordell integer-shift recurrence, followed by a signed-shift fixed-point
composer consuming this centered representation. Middle-mode files remain
untouched.


## 2026-12-23 low-mode: reverse Mordell shift evaluator

The user confirmed the centered rational boundary representative builds green.
The reverse recurrence and its fixed-point implementation are now in
`MordellKernelNegativeShiftFixedPoint.lean`, registered in the umbrella.

The reverse one-step identity is derived directly from the existing forward
step-1 relation:
[
K_\tau(x-1)=G_\tau(x-1)-K_\tau(x).
]
Iterating it gives
[
K_\tau(v-b)=(-1)^bK_\tau(v)+
\sum_{j<b}(-1)^{b-1-j}G_\tau(v-j-1).
]
The module supplies the matching finite fixed-point accumulation word and
proves the same linear error propagation as the positive-shift case. It
constructs each descending Gaussian word using rationality of
(v-j-1+1/2), derived by an integer translate followed by a half translate.

**Validation:** the reverse recurrence, fixed-point word, family constructor,
and error theorem are pushed to `main`; targeted and full Lake builds await
local validation. With both shift directions available, the next composition
can consume the centered boundary representative for either sign of its
integer quotient, then apply the concrete rational half-line streams at the
centered argument. Middle-mode work remains untouched.


## 2026-12-23 low-mode: signed centered boundary shift composition

The user confirmed the reverse fixed-point shift evaluator builds green.
`MordellBoundarySignedShiftFixedPoint.lean` now unifies the two shift
directions behind the centered representative, and is registered in the
umbrella.

It converts the centered representative's positive integer denominator back
to the exact `ThetaZRat` witness with the same denominator bound. The
integer quotient is converted to its natural absolute magnitude. A single
definition branches on its sign: nonnegative quotients use the forward
evaluator, negative quotients use the reverse evaluator. Both branches share
the same initial kernel word and have the same error bound
[
E_{\rm centered}+|k|\,E_{\rm Gaussian}.
]

The module also adds a specialization whose input is the actual theta-boundary
argument (z+(2n-1)\tau-m+1/2): it constructs the centered representative
internally and applies the signed shift word. The theorem returns a direct
error bound for the Mordell kernel at the actual boundary argument, provided
the centered base kernel word is certified.

**Validation:** module and umbrella registration are pushed to `main`;
targeted and full Lake builds await local validation. The remaining connection
is to produce that centered base kernel word and its error directly from the
concrete positive/reflected half-line streams, then pass the shifted kernel
word to `thetaBoundaryTermFx_error`. Middle-mode files remain untouched.


## 2026-12-23 low-mode: concrete centered Mordell kernel word

After validation of the signed-shift evaluator, added
`MordellKernelCenteredConcreteFixedPoint.lean` and registered it in the
umbrella.

The new constructor takes a `MordellCenteredRationalRep`, converts its
positive integer denominator to the natural denominator expected by the
existing E-stream machinery, and builds the paired Mordell kernel word from
the concrete positive/reflected E streams and concrete rational remainders.
It proves the extracted denominator remains positive and within the original
bound, and that the centered rational value is represented exactly by the
same numerator and natural denominator.

The error theorem is a direct composition of the existing concrete
positive/reflected half-line certificates with
`mordellKPairEffectiveWord_error`. It supplies the concrete bound
[
\|\widehat K(u_0)-K_\tau(u_0)\|
\le 2^{-(q+2)}+
 (1+\eta)(\varepsilon_++\varepsilon_-)+\eta B_{\rm half}.
]
The only retained analytic side condition is the explicit bound on the sum of
the two exact half-line values at the centered point; all arithmetic streams,
coefficients, and remainder words are internalized.

**Validation:** source and umbrella registration are on `main`; targeted
and full Lake builds await local validation. Next composition is to feed this
centered concrete word into the signed shift evaluator and then into
`thetaBoundaryTermFx_error`, producing the actual theta-boundary word.

## 2026-12-23 low-mode: fully concrete signed theta-boundary evaluator

The user confirmed the previous centered concrete kernel module and all
project files build green. Added
`MordellBoundarySignedConcreteFixedPoint.lean` and registered it in
`FrequencyLocalized.lean` in the same commit sequence.

The new evaluator composes the entire path:
- construct the exact bounded-denominator centered representative of the
  requested theta-boundary kernel argument;
- build its paired positive/reflected half-line word from the concrete E
  streams and rational Taylor remainders;
- transport the centered word to the actual argument using the signed
  integer-shift evaluator; and
- apply the rational boundary phase and half-imaginary amplitude word.

The module also proves exact Gaussian-correction norm and positive/negative
integer-shift magnitude bounds. Consequently, the half-line magnitude bound
at the centered point propagates to an explicit bound at the actual boundary
argument. The end-to-end theorem
`mordellThetaBoundarySignedConcreteWord_error` therefore needs only the
paired half-line magnitude bound at the centered rational point; it does not
ask for a separate bound on the shifted Mordell kernel.

The resulting error is the centered concrete-kernel error plus
`|shift| * mordellKShiftGaussianFxErrorBound`, inserted into the existing
`thetaBoundaryTermFx_error` budget. The exact-kernel magnitude budget is
`Bhalf + |shift| * 2/sqrt(2*τ)`.

**Validation state:** the source and umbrella import are pushed to `main`.
The user-confirmed green build predates this new module, so the targeted build
and full `lake build` are still required. No completion percentage is
increased pending local validation. Claude's middle-mode files and the
confirmed high-mode chain remain untouched.

**First compile repair:** the initial user build reported four local issues.
The correction norm now uses `RCLike.norm_ofReal` (the Complex-specific name
is not available in this Lean/mathlib version); the two propagated magnitude
inequalities are discharged in their matching additive order; and the
opaque boundary-argument definition is rewritten explicitly before passing
the shifted error and magnitude bounds to `thetaBoundaryTermFx_error`.
These source repairs are pushed to `main`; the module still awaits a fresh
targeted build and full project build.

## 2026-12-23 low-mode: concrete fixed-point theta shortening step

The user confirmed the fully concrete signed Mordell boundary evaluator and
the full project build are green. Added
`ThetaEvalFixedPointConcreteStep.lean` and registered it in the umbrella.

This module composes the two signed concrete boundary evaluators with the
existing `thetaEvalFixedPointStep` arithmetic:
- extracts the natural numerator and denominator for (2\tau) from
  `ThetaTauRat`, so the rational E-stream parameters are internal;
- constructs the (B(m,n)) and (B(0,0)) words at the actual dual and
  zero boundary indices;
- derives the exact recursive-value magnitude bound
  `‖thetaSum m z' τ'‖ ≤ m` from the fact that the sum has (m) unit-phase
  terms;
- identifies the exact step target with `thetaSum_reduction` and
  `thetaSum_normalize'`; and
- propagates the previous-level fixed-point error together with the two
  concrete boundary error budgets.

The module also records the denominator growth of the recursive parameters:
the linear coefficient remains rational with bound (S D), and the
quadratic coefficient remains `ThetaTauRat D`. This gives the rational
witnesses needed by the next recursion level.

**Validation state:** the new source and umbrella import are pushed to
`main`. The just-confirmed green build predates this new module, so targeted
and full Lake builds are still required. No progress percentage is increased
until the user validates it. The Claude-owned middle-mode files remain
untouched.

**First compile repair:** the user reported two errors. The rational
`2τ` witness is now derived by applying `congrArg (fun x => 2*x)` to the
dependent `ThetaTauNatRep.value_eq`, avoiding an invalid rewrite through
the witness's own type. The final error estimate now rewrites the exact
shortening identity inside the already-proved generic step estimate, rather
than attempting to rewrite the target expression in the goal. These repairs
are pushed to `main`; targeted and full builds remain pending.

## 2026-12-23 low-mode: recursive concrete fixed-point theta evaluator

The user confirmed `ThetaEvalFixedPointConcreteStep.lean` and the full project
build are green. Added `ThetaEvalFixedPointConcreteRecursion.lean` and
registered it in the umbrella.

The new recursive evaluator makes the positive-τ shortening step at each
level and carries the exact rational parameter witnesses forward:
`ThetaZRat S` becomes `ThetaZRat (S*D)`, while `ThetaTauRat D` remains
`ThetaTauRat D`. It uses fuel `Nat.log 2 n + 1`; the dual-length
inequality supplies the induction decrease.

The recursive error budget is defined explicitly. Each positive level adds
the prefactor rounding term, amplifies the child error by
`1/sqrt(2*τ) + thetaPrefactorFxTotalErrorBound`, and adds the two
concrete boundary-term error budgets. The theorem proves the fixed-point
recursion satisfies this budget by induction on fuel.

Two remaining interfaces are intentionally explicit rather than assumed:
1. `ThetaFixedPointGeometricLeaf`: a certified fixed-point evaluation of
   the rational geometric sum at τ=0, including the zero linear-phase case.
2. `ThetaCenteredHalflineMagnitudeOracle`: a bound for the paired exact
   half-line values at every centered boundary argument.

Thus this is a recursive evaluator with a complete error recurrence, but it
is not yet a closed certificate until those two contracts are instantiated.
No direct-sum leaf has been inserted. The Claude-owned middle-mode files
remain untouched.

**Validation state:** source and umbrella import are on `main`; this new
module requires targeted and full local Lake builds. No completion percentage
is increased until validated.

## 2026-12-23 low-mode: division-free geometric leaf identities

Added two complementary pieces for the `\tau=0` leaf.

First, `ThetaZeroLeaf.lean` now proves the division-free geometric-sum
identities
`S(2m)=S(m)(1+u^m)` and
`S(2m+1)=S(2m)+u^{2m}`, where `S(n)=thetaSum n z 0` and
`u=unitPhase z`. The doubling identity is valid at `z=0`, so it does
not introduce the removable-singularity issue in the quotient formula.

Second, added `ThetaGeometricPairFixedPoint.lean` and registered it in
the umbrella. It defines the binary fixed-point pair (power, partial sum)
and the exact even/odd pair identities. Its recursive index is halved at
each level; updates use rounded Gaussian multiplication and exact addition,
not division by `u-1`.

The binary pair now also has a fixed-point error recurrence. The power
error is updated by squaring (and, for odd lengths, multiplying by the
rational phase word); the geometric-sum error is updated by multiplying
by (1+p) and then adding the doubled power. The module proves both
component bounds by strong induction, using only `GFx.mulR_error`,
`GFx.val_add`, and the exact geometric identities. It then instantiates
`ThetaFixedPointGeometricLeaf` directly from `ratUnitPhaseFx` and the
binary pair's sum component. The error envelope explicitly includes the
rational phase error and every fixed-point multiplication roundoff.

The recursive leaf contract now requires the existing precision hypotheses
`5 ≤ q` and `10 ≤ P`, which are already part of the top-level recursive
error theorem. The geometric evaluator has no division and handles z=0
through the same binary recurrence.

**Validation state:** source and umbrella import are on `main`, but the
new binary evaluator, its error recurrence, and the updated leaf contract
have not yet been checked by the user's local Lake build. The centered
half-line magnitude contract remains separate and is still the next
non-geometric external obligation.

## 2026-12-23 low-mode: close the centered paired-halfline magnitude contract

Added `MordellCenteredHalflineMagnitude.lean` and registered it in the
umbrella. For a centered real argument `|u| ≤ 1/2), the real linear
exponential in the Mordell integrand is dominated by the growth of
`cosh(πθy)` on the positive half-line. The proof establishes the uniform
pointwise majorant
`‖mordellG σ u y‖ ≤ 4 exp(-πσ y²)` for `y ≥ 0`.

After integration this gives
`‖mordellHalf σ u‖ ≤ 2/√σ`, and applying the same estimate to `-u`
gives the paired bound
`‖mordellHalf σ u + mordellHalf σ (-u)‖ ≤ 4/√σ`.

The new module instantiates
`ThetaCenteredHalflineMagnitudeOracle` with the explicit value
`4/√(2τ)`. It also exposes
`thetaEvalFixedPointConcreteClosed_error`, which uses both the concrete
binary geometric leaf and the concrete centered-halfline oracle. Thus the
recursive end-to-end error theorem no longer takes a caller-supplied
half-line magnitude estimate.

**Validation state:** source and umbrella import are on `main`, but this
new integral majorant, oracle instantiation, and combined theorem have not
yet been checked by the user's local Lake build. The geometric leaf changes
also remain pending validation. No completion percentage is increased.

## 2026-12-23 low-mode: normalized boundary and operation-count caps

The centered half-line bound is now propagated through the signed integer
shift with a uniform shift length. For normalized inputs `|z| ≤ 1/2` and
`0 < τ ≤ 1/4`, the dual-boundary argument
`z + (2nτ - floor(2nτ)) - τ + 1/2` lies in `[-2,2]`; the zero-index
boundary argument does as well. A centered representative of either
argument therefore has integer shift magnitude at most two.

Combining this with the paired Gaussian half-line estimate gives an exact
kernel magnitude cap `8/√(2τ) ≤ 8√D` whenever `ThetaTauRat D τ`.
The module packages both signed-boundary error budgets under a common
boundary cap. It also proves
`thetaPrefactorFxTotalErrorBound_le_sqrtD` and
`thetaEvalFixedPointConcreteErrorAuxBoundaryCap_stepCoefficients_le_sqrtD`:
the positive-level amplification coefficient is bounded by
`√D + thetaPrefactorFxTotalErrorBoundSqrtD q P D`, and the standalone
prefactor coefficient is bounded by the second term. The recursive
`thetaEvalFixedPointConcreteErrorAuxBoundaryCap` replaces both boundary
budgets by their denominator-only bounds and is proved to dominate the
original concrete error recurrence for normalized inputs. Its child
amplification factor is intentionally left in the original `τ)-form;
the separate coefficient lemma gives the `D)-only bound without requiring
an unproved sign assumption on an intermediate error budget.

Also added `ThetaEvalFixedPointConcreteCost.lean` and registered it in the
umbrella. It proves a structural count of at most
`3 (Nat.log 2 n + 1)` rounded Gaussian products for the binary geometric
power/sum recursion. The rational phase's wide exponential contains four
syntactic occurrences of `expI`, each with `q+6` Horner products, and
three additional rounded products; counting all occurrences gives at most
`4(q+6)+3+3(Nat.log 2 n+1)` rounded products for the geometric leaf.
It separately records five top-level assembly products per shortening
level: one prefactor product and two products for each of the two
boundary-term constructors. Internal prefactor and boundary phase words
are excluded from this outer count.

**Cost-model scope:** these are counts of `GFx.mulR` operations, not a
complete bit-cost bound. They exclude the integer arithmetic for constructing
the rational phase angle and `piFx`, as well as the internal prefactor
amplitude/phase words, Mordell E streams, remainder tables, and signed-shift
kernel words. Those components still need to be charged against the
fixed-point arithmetic/word-cost ledger.

**Validation state:** the new normalized boundary lemmas, denominator-based
error caps, coefficient comparison, and structural cost module are on
`main` but have not yet been checked by the user's local Lake build. No
completion percentage is increased.

## 2026-12-23 low-mode: conservative integer Watson-regime selector

Added `MordellWatsonRationalSelector.lean` and registered it in the
umbrella. The analytic Watson criterion is
`v > 0 ∧ 4N+2 ≤ πv²/σ`. For rational inputs
`σ=sn/sd), `v=vn/vd`, the new Boolean selector checks the
cross-multiplied integer inequality obtained from the certified lower
bound
`(piFx P - 20(P+1))/2^P ≤ π`.

The soundness theorem proves that a true result implies the exact analytic
`useWatson` proposition. A false result is intentionally conservative:
it does not infer that Watson is invalid and therefore can safely dispatch
to the entire-series program. The selector itself uses only integer
arithmetic, including the existing Machin `piFx) word.

**Scope:** this commit adds and proves the selector but does not yet replace
the existing `mordellEFx` dispatcher or prove an end-to-end bit-cost for
the entire/Watson branch selection. The entire-series truncation length
also needs an integer upper-bound constructor before the full E evaluator
can be declared integer-only.

**Validation state:** selector source and umbrella import are on `main`;
the soundness proof has not yet been checked by the user's local Lake build.

The same module now includes `mordellWIntegerCeilUpper`: a computable
natural-number upper bound for (2w=2πv²/σ), built from the certified
upper numerator `piFx P + 20(P+1)` and natural division enlarged by one.
The theorem `mordellWIntegerCeilUpper_spec` proves this integer bounds
the analytic scale for positive rational inputs. This is the missing
integer truncation-scale ingredient for the entire-series branch, although
the existing `entireFx_error` theorem is still stated at the exact real
ceiling and has not yet been generalized to a larger integer truncation.

Finally, `MordellEFixedPoint.lean` now exposes
`mordellEFxInteger`, a computable branch constructor using the Boolean
selector and the integer truncation upper bound. Its Watson branch agrees
with the legacy analytic dispatcher whenever the selector certifies Watson;
its false branch is exactly the integer-length entire-series word.
The legacy `mordellEFx` remains unchanged for compatibility.

**Remaining integration obligation:** prove the end-to-end error theorem for
`mordellEFxInteger` (especially the larger entire-series truncation
length), then switch the positive/reflected half-line streams to this
integer-only constructor. The current commit does not yet claim that the
complete E stream is computable/validated end-to-end.


## 2026-12-23 low-mode: rational E constructor width bridge

The user confirmed a full repository build green through
`MordellEIntegerBitWidth.lean`. Added
`MordellEConstructorBitWidth.lean` and registered it in the
`FrequencyLocalized.lean` umbrella.

The new module adds a signed-integer width convention and a generic
multiplication-width calculus. Its key division lemma proves that
`GFx.rdivG x d` has natural absolute value at most `x.natAbs` whenever
`d>0`; the rounding operation therefore does not increase the numerator's
binary width.

That lemma is instantiated on the exact source expressions for all three
rational E constructors:
- `rhoRe`: numerator and denominator width budgets, plus an output-width
  bound under the certified positive-`piFx` and positive-divisor hypotheses;
- `ratInvRe`: numerator and denominator width budgets, plus an output-width
  bound on the Watson branch;
- `wFxRat`: numerator and denominator width budgets, plus an output-width
  bound for the entire-series branch.

The module also bounds `sqrtRatFx` and `sqrt2Fx` outputs from their natural
radicands. In particular, both initial integer square-root words used by
the entire-series evaluator now have explicit width bounds.

**Scope:** the current rational-constructor budgets retain the actual
`mordellIntBitWidth (piFx P)` as an operand. This isolates, rather than
hides, the still-separate Machin-`piFx` word-generation cost. These are
intermediate-width certificates, not yet a bit-operation-time theorem and
not yet the propagation of widths through the subsequent `GFx.mulR`
chains.

**Validation state:** the user subsequently confirmed the full repository
build is green, including the corrected constructor-width module.

## 2026-12-23 low-mode: GFx multiplication and accumulation width propagation

Added `MordellGFxMulBitWidth.lean` and registered it in the
`FrequencyLocalized.lean` umbrella.

The new source-level bridge exposes the exact width growth of the core
Gaussian fixed-point operations:

- `mordellGFxMulR_fits`: if both coordinates of the left and right inputs
  fit in (A) and (B) bits respectively, both output coordinates of
  `GFx.mulR` fit in (A+B+1) bits. The proof factors the actual real and
  imaginary bilinear numerators, then applies the existing contraction
  bound for power-of-two rounded division.
- `mordellGFxChain_fits`: a chain of (n) rounded products, with every
  factor bounded by (B) bits per coordinate and initial coordinates
  bounded by (A), fits in (A+n(B+1)) bits per coordinate.
- `mordellGFxSumFx_fits`: exact accumulation of (N) terms whose
  coordinates each fit in (W) bits fits in (W+operatorname{bitWidth}(N))
  bits. This charges the number of terms logarithmically rather than
  repeatedly adding a carry bit for every summand.

The source also includes reusable integer triangle inequalities and exact
coordinate identities for `sumFx`.

**Scope:** these are generic arithmetic propagation theorems. The next
integration step is to instantiate them on the actual Watson factors and
entire-series even/odd ratios, including their index-dependent widths, then
carry the resulting bounds through the final E-stream and remainder
accumulations. They do not yet assign a Turing-machine time to each
integer addition, multiplication, or division.

**Validation state:** the user subsequently confirmed the full repository
build is green, including `MordellGFxMulBitWidth.lean`.

## 2026-12-23 low-mode: branch-specific E program coordinate widths

Added `MordellEProgramBitWidth.lean` and registered it in the
`FrequencyLocalized.lean` umbrella.

The module specializes the generic chain and summation bounds to the two
actual integer E evaluators.

For Watson:
- the factor `(2*m+1)*rhoRe` is bounded uniformly for every `m<N`;
- the initial word `(2^p,0)` is propagated through the actual
  `watsonPh` recursion;
- the accumulated `sumFx` receives a logarithmic-in-`N) width charge;
- the final rounded multiplication by `ratInvFx` is included.

The resulting theorem is `mordellWatsonFxProgram_fits`, with an explicit
program bit budget assembled from the already-certified widths of
`rhoRe` and `ratInvRe`.

For the entire-series fallback:
- the concrete square-root initial words for both even and odd chains are
  included;
- the even and odd ratio numerators are bounded by `wFx` and `2*wFx);
- both actual `chainFx` recurrences are covered;
- the two chains' pairwise addition and the outer `sumFx) accumulation
  are included.

The resulting theorem is `mordellEntireFxProgram_fits`, parameterized by
the actual integer cutoff `K).

**Scope:** these theorems give branch-specific bounds on the integer
coordinate widths of the *complete* Watson and entire-series E programs.
They do not yet charge the bit-operation time of the integer additions,
multiplications, or divisions; the Machin `piFx) construction; selector
evaluation; or the propagation of E costs through all half-line samples
and remainder assembly.

**Dispatcher integration:** the module also defines
`mordellEFxEffectiveProgramBitBudget` and proves
`mordellEFxEffectiveProgram_fits`. This covers the actual Nat/Bool
dispatcher: when the selector is true, its decidable condition supplies
the positive-`v` premise for the Watson width theorem; when false, the
certificate uses the exact integer cutoff chosen by the entire fallback.

The entire-series ratio budget uses the explicit
`mordellWFxRatNumeratorBitBudget` from the rational-constructor module,
rather than leaving the width of `wFxRat` as an opaque self-width.

**Validation state:** the user subsequently confirmed the full repository
build is green, including this branch-specific E program width certificate.

## 2026-12-23 low-mode: integer word-operation cost of the E core

Added `MordellEWordOperationCost.lean` and registered it in the
`FrequencyLocalized.lean` umbrella.

The new module counts integer arithmetic primitives in the actual
Watson and entire-series E implementations, not just their rounded
Gaussian multiplications.

The primitive bundle is explicit:
- one `GFx.mulR) is charged 16 signed-integer operations: four
  coordinate products, two bilinear additions/subtractions, and two
  literal power-of-two rounding divisions (five primitives each);
- one exact `GFx.add) is charged two integer additions;
- one `rdivG) ratio construction is charged four integer primitives.

The count also accounts for recomputation in the source definitions.
The Watson evaluator rebuilds each prefix power independently, so the
index-dependent factor words contribute three operations for every pair
`j<m<N`. The entire-series evaluator independently rebuilds both ratio
chains at every output index, so its even/odd ratio words contribute
12 operations for every pair `j<k<K`.

This gives the following checked source-level envelopes:
- Watson core: at most `19*N^2 + 2*N + 16` integer primitives;
- entire-series core: at most `28*K^2 + 4*K` integer primitives;
- effective Nat/Bool dispatcher: the branch-dependent combination using
  the actual integer cutoff `K`.

The module then converts these operation counts into parametric schoolbook
bit-cost bounds of the form
`operation_count * Cword * W^2`, under an explicit uniform W-bit
workspace contract.

**Scope:** this is the bit-cost of the iterative E core only. The rational
input constructors (`rhoRe`, `ratInvRe`, `wFxRat`), `piFx) Machin
construction, selector and cutoff arithmetic, square-root initialization,
and the aggregate half-line/remainder callers remain separate. Crucially,
the module does not yet prove that its W-bit workspace contract follows
from the branch output-width theorems; temporary widths must be closed
before claiming a fully instantiated schoolbook time bound.

**Validation state:** the new source and umbrella import are on `main);
the user has not yet run the targeted or full Lake build for this module.
No low-mode completion increase is recorded pending local validation and
the workspace-width bridge.


## 2026-12-23 low-mode: raw temporary workspace bounds for the E core

Added `MordellECoreWorkspace.lean` and registered it in the
`FrequencyLocalized.lean` umbrella.

The new module separates actual temporary widths from output widths:

- For the literal `GFx.mulR` expression, the workspace certificate covers
  all four coordinate products, both bilinear numerators, both
  doubled-and-biased rounding numerators, the shared dyadic denominator,
  and the two returned coordinates. Its explicit budget is
  `max (max (A+B+2) bitWidth(2^p)) bitWidth(2^(p+1)) + 1`.
- For the literal `rdivG x d` expression, the workspace certificate covers
  `2*x`, `2*x+d`, `2*d`, and the quotient. The budget is
  `max (A+1) B + 1` for A-bit numerator and B-bit divisor.
- `mordellGFxChain_rawWorkspace_fits` propagates one uniform raw-temporary
  workspace across every rounded multiplication in a recursive chain.
- `mordellGFxSumFx_prefix_fits` bounds every partial accumulator using
  the total number of summands, not only the final output.
- The exact entire-series denominators `j+1` and `2*j+3`, their positive
  divisors, both even/odd rounded-division workspaces, and the Watson
  `(2*m+1)*rhoRe` factor temporaries are instantiated explicitly.

**Remaining integration:** these are now source-level primitive and chain
workspace certificates, but the next step is to combine the branch-specific
chain, final multiplication, factor/ratio, and prefix-sum budgets into one
uniform W for the actual effective dispatcher and feed that W directly into
the schoolbook bit-cost theorem. Rational constructor, Machin-pi, and initial
square-root computation costs remain separate.

**Validation state:** the new module and umbrella import are on `main`;
the user has not yet run the targeted or full Lake build for
`MordellECoreWorkspace.lean`. The previous operation-ledger module was
covered by the user's reported green full build.


## 2026-12-23 low-mode: branch-derived E-core workspace and bit cost

Added `MordellECoreWorkspaceCost.lean` and registered it in the
`FrequencyLocalized.lean` umbrella.

This composes the raw temporary budgets into one explicit workspace bound
for each branch.

For Watson, the maximum covers:
- every raw temporary in the repeated `watsonPh` rounded-product chain;
- the final multiplication by `ratInvFx`;
- the `(2m+1)*rhoRe` factor-word operands and products;
- the complete `sumFx` prefix width, as well as the rational input widths.

For the entire-series fallback, the maximum covers:
- both `chainFx` rounded-product chains;
- the literal even and odd `rdivG` workspaces, including doubled
  numerators and denominators;
- the even/odd pairwise-addition width;
- every partial outer `sumFx` accumulator;
- the initial square-root output, ratio, and denominator widths.

The branch instantiation theorems are
`mordellWatsonCoreRawWorkspace_fits` and
`mordellEntireCoreRawWorkspace_fits`. They apply the generic raw-chain,
ratio, factor, addition, and prefix-sum results to the actual evaluator
expressions. The component-maxima theorems show each component budget is
bounded by its branch W.

Finally, `mordellEFxEffectiveCoreWorkspaceBitBudget` uses the same
Nat/Bool selector as the executable dispatcher, and
`mordellEFxEffectiveCoreSchoolbookBitCost_withWorkspace_le` gives the
schoolbook bound with that computed W substituted:
the actual branch's primitive-operation envelope times
`Cword * W^2`, rather than a free workspace parameter.

**Remaining cost scope:** this closes the *iterative E-core workspace*
and its parametric schoolbook cost. It does not yet charge construction of
`rhoRe`, `ratInvRe`, `wFxRat`, Machin `piFx), selector/cutoff
arithmetic, or the initial integer square-root computation. It also does
not yet aggregate E costs across the low-mode half-line samples and
remainder tables. No completion percentage increase is claimed.

**Validation state:** the user's reported green build covers
`MordellECoreWorkspace.lean`. The new
`MordellECoreWorkspaceCost.lean` source and umbrella import are on
`main`, but still need the targeted and full local Lake build.


## 2026-12-23 low-mode: Machin-pi and rational E input operation costs

Added `MordellPiWordOperationCost.lean` and registered it in the
`FrequencyLocalized.lean` umbrella.

The module follows the literal `atanInvFx` and `piFx` source definitions.
It charges each `atanInvFx P m P` summand for rebuilding `2^P), the
power `m^(2k+1)`, the sign power, denominator/division arithmetic, signed
term multiplication, and accumulation. The resulting bounds are:

- one arctangent sum: at most `P * (4*P+5)` word operations;
- one literal Machin `piFx P`: at most `8*P^2 + 10*P + 3`.

The source does not cache `piFx P` across its separate constructor calls.
The Watson branch pays for two Machin constructions (`rhoRe` and
`ratInvRe`); the entire-series branch pays for one (`wFxRat`).

The module also adds operation ledgers for the rational `rhoRe`,
`ratInvRe`, and `wFxRat` constructors, the `sqrt2Fx` input, and the
two `sqrtRatFx` initial words. It composes these with the iterative E-core
count to obtain a branch-dependent input-plus-core operation bound and a
parametric schoolbook `Cword * W^2` conversion.

**Remaining:** the `W` in this new constructor-plus-core conversion is
still a contract. The next width module must bound the actual Machin
intermediates (especially `m^(2k+1)), denominator, partial signed sums,
and final `piFx`), then combine that with the rational-constructor
intermediates. Nat selector/cutoff arithmetic and aggregation over the
low-mode sample/remainder tables are also still separate.

**Validation state:** the source and umbrella import are on `main`.
The user's prior green build validates through
`MordellECoreWorkspace.lean`; the newer
`MordellECoreWorkspaceCost.lean` and
`MordellPiWordOperationCost.lean` still require local Lake validation.
No completion percentage increase is recorded.


## 2026-12-23 low-mode: literal Machin-pi temporary widths

Added `MordellPiWorkspaceBitWidth.lean` and registered it in the
`FrequencyLocalized.lean` umbrella.

The module follows the literal uncached `atanInvFx P m P` implementation
for both Machin bases (m=5) and (m=239). It provides:

- a (P+1)-bit dividend bound for (2^P);
- an index bound for (2k+1);
- a power bound of
  `mordellNatBitWidth 239 * (2*P+1)` for (m^{2k+1});
- the corresponding denominator-product width;
- quotient and signed-term bounds;
- a `P+2+bitWidth(P)` bound for every signed partial arctangent sum;
- a final `piFx` width after the two Machin scale multiplications and
  subtraction.

These are combined in `mordellPiWorkspaceBitBudget P`. The raw-term
theorem bounds each quotient, denominator, odd index, power, signed term,
and dyadic dividend by that one W. The partial-sum theorem covers every
prefix, and `mordellPiConstructionSchoolbookBitCost_le` substitutes this
derived W into the Machin operation count.

**Scope:** this closes the Machin constructor's own workspace and
schoolbook cost. Rational input constructor workspaces (rhoRe, ratInvRe,
wFxRat), sqrt2Fx and sqrtRatFx intermediate workspaces, and the selector /
cutoff arithmetic still need to be combined with the already-derived
iterative-core W. Costs over all low-mode sample points and remainder
tables also remain.

**Validation state:** the module source and umbrella import are on
`main`. The user's most recent green build validates through
`MordellECoreWorkspace.lean`; `MordellECoreWorkspaceCost.lean`,
`MordellPiWordOperationCost.lean`, and
`MordellPiWorkspaceBitWidth.lean` have not yet had local Lake validation.
No completion percentage increase is recorded.


## 2026-12-23 low-mode: rational E input constructor workspaces

Added `MordellEInputWorkspaceBitWidth.lean` and registered it in the
`FrequencyLocalized.lean` umbrella.

The constructor layer now has explicit source-level workspace budgets.

For the Watson branch, `mordellWatsonEInputWorkspaceBitBudget` is the
maximum of:
- the full literal Machin-pi workspace;
- the raw `rdivG) workspace for `rhoRe);
- the raw `rdivG) workspace for `ratInvRe);
- the `sqrt2Fx) radicand and output workspace.

The module instantiates the exact multiplication trees in the rho and
reciprocal-rate numerators and denominators, including the squared factors
and every intermediate product prefix.

For the entire-series branch, `mordellEntireEInputWorkspaceBitBudget)
covers:
- the Machin-pi workspace;
- the `wFxRat) rounded-division workspace;
- both `sqrtRatFx) initial-word workspaces;
- the integer products used to prepare the even and odd rational radicands.

The square-root raw-workspace lemmas now also bound every intermediate
`4^i) scale word for `i≤p) (and `i≤Q) for `sqrt2Fx), not only
the final scale word.

Finally, `mordellEFxEffectiveInputWorkspaceBitBudget) follows the same
Nat/Bool selector as the actual E evaluator. Its maximum with the
already-derived iterative-core workspace gives
`mordellEFxEffectiveCoreAndInputWorkspaceBitBudget), and
`mordellEFxEffectiveCoreAndInputSchoolbookBitCost_withWorkspace_le)
substitutes this combined branch workspace into the schoolbook cost
bound for the iterative E core plus all counted input constructors.

**Remaining:** the operation ledger still excludes the selector's own
cross-multiplications/comparison and the entire-series cutoff construction
and arithmetic. The word-count-plus-`W^2) conversion uses the stated
schoolbook primitive convention; the integer square-root and division
primitive constants are absorbed in `Cword). The low-mode evaluator and
remainder costs also still need to be aggregated over all half-line sample
points and coefficient-table entries.

**Validation state:** the module source and umbrella import are on `main).
The user's latest reported green build validates through
`MordellECoreWorkspace.lean); `MordellECoreWorkspaceCost.lean`,
`MordellPiWordOperationCost.lean`, `MordellPiWorkspaceBitWidth.lean),
and `MordellEInputWorkspaceBitWidth.lean) still require local Lake
validation. No completion percentage increase is recorded.


## 2026-12-23 low-mode: selector and entire-cutoff word cost

Added `MordellESelectorCutoffWordCost.lean` and registered it in the
`FrequencyLocalized.lean` umbrella.

This follows the actual executable dispatcher in `MordellESelector.lean):
its Watson predicate uses the elementary lower bound (3<\pi), not
another Machin evaluation. Thus no hidden `piFx) recomputation is charged
to the selector; the two literal Machin calls on the Watson constructor
remain the separate charges recorded above.

The selector ledger accounts for:
- the `4*N+2) left coefficient and its intermediate `4*N);
- the `vd^2) factor and both left cross-product nodes;
- the `vn^2), `3*vn^2), and final right product;
- the positivity and cross-product comparisons.

That is 8 arithmetic primitives and 2 comparisons. The entire cutoff
ledger accounts for the two squares, numerator and denominator products,
natural division, and the additions by one and by the requested margin:
8 arithmetic primitives. Including one branch-dispatch primitive gives
11 overhead primitives on the Watson branch and 19 on the entire fallback
(the latter also constructs the cutoff).

The module also bounds every materialized selector/cutoff integer word
with explicit workspace budgets, including the selector's product prefixes
and the cutoff quotient/base/final sum. These budgets are max-combined
with the actual core-plus-input workspace in
`mordellEFxEffectiveFullWorkspaceBitBudget`.

The result is
`mordellEFxEffectiveFullPrimitiveOperations_le` plus
`mordellEFxEffectiveFullSchoolbookBitCost_withWorkspace_le`: a
branch-dependent schoolbook bit-cost bound for the full effective E
program, with one computed W covering the iterative core, rational/Machin/
square-root inputs, selector, and cutoff.

**Remaining:** aggregate this full per-sample E cost over the actual
low-mode half-line sample set and remainder/coefficient tables, then
integrate the small-\(\tau\) branch and the global low-mode evaluator.
This remains a local evaluator cost layer, not yet the complete low-mode
(N^{3/10+o(1)}) theorem.

**Validation state:** this source and umbrella import are on `main).
The user's latest green build validates through
`MordellECoreWorkspace.lean); all subsequent cost/workspace modules
(`MordellECoreWorkspaceCost`, `MordellPiWordOperationCost`,
`MordellPiWorkspaceBitWidth`, `MordellEInputWorkspaceBitWidth`,
and `MordellESelectorCutoffWordCost`) still need the targeted and full
local Lake build. No completion percentage increase is recorded.


## 2026-12-23 low-mode: full E bit costs over the actual half-line samples

Added `MordellHalflineSampleBitCost.lean` and registered it in the
`FrequencyLocalized.lean` umbrella.

The module no longer treats the half-line as an unspecified number of
queries. It sums the full effective E cost over the actual source-level
sample numerators:
- positive shifts: `mordellHalfPositiveShiftNumerator un ud ell);
- reflected shifts: `mordellHalfNegativeShiftNumerator un ud ell);
- the actual common sample denominator is `2*ud);
- there are exactly K terms in each stream, hence 2K E evaluations
  across the positive and reflected streams.

For every sample, the cost includes the selected Watson/entire core,
the literal rational and Machin constructors, square-root setup, selector,
and false-branch cutoff. Crucially, the theorem keeps the branch decision,
cutoff, and computed full workspace sample-dependent; it does not assume
all shifted samples take the same branch or have the same bit width.

The module proves:
- exact definitions for positive and reflected stream primitive counts;
- samplewise-schoolbook bit-cost sums using each sample's computed W;
- a combined full-E bit-cost bound for both streams;
- a combined primitive-operation bound retaining the two actual
  selector-dependent envelope sums.

It also composes the existing persistent triangular remainder-table
rounded-product count with the 16-primitive `GFx.mulR) ledger. The
remainder's rounded-product *core* therefore costs at most
`32*Jr^2 + 32*Jr) signed-integer primitives, and has a schoolbook
conversion under an explicit `Wrem) contract.

**Important remaining distinction:** this does not yet close the complete
remainder bit cost. The coefficient table, factorial/rate weight stream,
rational reciprocal-rate construction, exact integer factorial generation,
and their temporary widths still need an aggregate constructor/workspace
certificate. The current `Wrem) is deliberately explicit rather than
being claimed as derived. The small-\(\tau\) branch and final global
low-mode evaluator bound also remain.

**Validation state:** the user's latest green build covers all modules
through `MordellESelectorCutoffWordCost.lean). The new
`MordellHalflineSampleBitCost.lean` source and umbrella import are on
`main`, but still need the targeted and full local Lake build. No
completion percentage increase is recorded.


## 2026-12-23 low-mode: exact addition cost for the remainder table and sum

Extended `MordellHalflineSampleBitCost.lean` with exact operation counts
for the persistent remainder arithmetic.

The earlier rounded-product ledger now has the closed form
`Jr^2 + 3*Jr): the coefficient-table convolution contributes
`Jr*(Jr+1)/2) products, and the factorial/rate-weight chains plus
coefficient-times-weight products contribute `Jr*(Jr+5)/2).

The exact `GFx.add/sub` operations are also charged:
- each coefficient-table stage performs `n+1` coordinatewise additions
  in its convolution `sumFx), followed by one coordinatewise subtraction;
- the final `Jr)-term weighted sum performs `Jr` coordinatewise additions;
- each vector addition/subtraction costs two signed-integer primitives.

This gives exactly `Jr^2 + 5*Jr) addition/subtraction primitives.
Together with the 16 primitives per rounded `GFx.mulR), the persistent
remainder table/weight arithmetic core has the closed-form primitive count

`17*Jr^2 + 53*Jr`.

A combined schoolbook bit-cost theorem now adds this remainder core,
under an explicit `Wrem), to the two actual half-line E-stream costs.
Each E sample continues to use its own branch-specific computed workspace.

**Still excluded from the remainder cost:** construction of the Gaussian
and cosh input coefficient words (including their powers and Machin words),
the per-index `ratInvFx) constructor inside the concrete factorial/rate
weight stream, and the exact integer factorial-word construction. Therefore
`Wrem) remains an explicit contract, and this is not yet the complete
remainder bit-time theorem.

**Validation state:** the user's latest green build covers through
`MordellESelectorCutoffWordCost.lean`. The extended
`MordellHalflineSampleBitCost.lean` source and its existing umbrella
import are on `main`, but require a fresh targeted and full Lake build.
No completion percentage increase is recorded.


## 2026-12-23 low-mode: literal remainder constructor operation audit

Added `MordellRemainderConstructorOperationCost.lean` and registered it in
`FrequencyLocalized.lean`.

This opens up the previously charged constructor envelopes into source-level
integer-word operation counts:

- An H coefficient word separately charges its `piFx), powers
  `piFx^j) and `2^(P*j)), factorial `j!), denominator product,
  scale-p numerator product, four `rdivG) primitives, and parity/phase
  index work.
- A G coefficient word charges the five k-length power/factorial chains,
  the `2^(P*k)) chain, two numerator products, two denominator products,
  the scale-p product, four `rdivG) primitives, and parity/index work,
  where `k=j/2).
- The persistent table's constructor call structure is explicit: one
  Gaussian input at the initial stage and one at each subsequent stage;
  each row requests all of its cosh inputs. The H-call total is bounded
  conservatively by `Jr^2), avoiding a reliance on triangular-sum
  simplification.
- Each factorial/rate weight constructor pays for a fresh `piFx),
  `ratInvRe) construction, coordinate negation, exact factorial word,
  dyadic scale and final factorial-scale product. No sharing across
  weights is assumed.

The module proves that these literal counts are covered by the already
registered per-word envelopes and gives a closed polynomial upper bound
for the whole source-level remainder operation count:

`(17*Jr^2 + 53*Jr)`
`+ (Jr + 1 + Jr^2) * (8*P^2 + 10*P + 3 + P*Jr + 5*Jr + p + 12)`
`+ Jr * (8*P^2 + 10*P + 3 + 3*p + P + 2*Q + Jr + 14)`.

It then converts this explicit count to schoolbook bit cost using the
concrete `mordellRemainderFullWorkspaceBitBudget` derived in the previous
workspace layer. Thus the remainder's `Wrem) is no longer a free
parameter in this new theorem.

**Validation state:** the user's latest green build validates the
half-line aggregate and the concrete coefficient/weight/full remainder
workspace modules. The new literal-constructor operation module and its
umbrella import are now on `main` and need the targeted plus full Lake
build. No completion percentage increase is recorded until that build is
green.


## 2026-12-23 low-mode: uniform maximum over the actual half-line samples

Added `MordellHalflineUniformBitCost.lean` and registered it in the
`FrequencyLocalized.lean` umbrella.

The positive and reflected half-line streams each contain K actual rational
shift samples. The module defines finite maxima over those exact K inputs
for both:
- the full branch-dependent primitive-operation envelope; and
- the complete sample-specific E workspace, including core, constructors,
  selector and cutoff.

It proves every individual sample is dominated by the corresponding
two-stream maximum, then compresses the two K-term schoolbook sums to

`(2*K) * Emax * Cword * Whalf^2`.

Combining this with the literal remainder constructor/core ledger gives
the integrated estimate

`(2*K) * Emax * Cword * Whalf^2`
`+ Rpoly(p,P,Q,Jr) * Cword * Wrem^2),

where `Rpoly` is the explicit polynomial operation envelope recorded in
the preceding section, `Whalf` is the finite maximum of the actual 2K
sample workspaces, and `Wrem` is the source-derived full remainder
workspace. This avoids assuming that all shifted samples choose the same
Watson/entire branch or have equal widths.

**Remaining:** bound the finite maxima `Emax`, `Whalf`, and `Wrem`
in the asymptotic parameter regime of the low-mode theorem; integrate the
small-\(\tau\) branch; then derive the global low-mode evaluator bound.
This is an explicit aggregate bit-cost theorem, not yet the
\(N^{3/10+o(1)}\) conclusion.

**Validation state:** the user's latest green build covers the concrete
remainder workspaces through `MordellRemainderFullWorkspaceBitWidth.lean`.
The new `MordellRemainderConstructorOperationCost.lean` and
`MordellHalflineUniformBitCost.lean` modules and umbrella imports are on
`main`, but need targeted and full Lake validation. No completion
percentage increase is recorded.


## 2026-12-23 low-mode: parameter-only envelope for shifted E samples

Added `MordellHalflineParameterBoundBitCost.lean` and registered it in
`FrequencyLocalized.lean`.

For both exact shifted sample numerators, the module proves the bound
[
m_{\mathrm{shift}} \le
M := 2|u_n| + (2K+1)u_d
\qquad (0\le \ell\le K).
]
The proof uses the integer natAbs triangle inequality and the exact
`Int.toNat` conversions in the source definitions.

It then replaces the two maxima over the actual K positive/reflected
sample lists by two parameter-only finite maxima over every natural
numerator (0,1,\ldots,M):
- `mordellHalflineParameterEPrimitiveEnvelopeMax`;
- `mordellHalflineParameterEWorkspaceMax`.

The resulting theorem bounds the actual E work by
[
2K\,E_{\max}(M)\,C_{\mathrm{word}}\,
W_{\max}(M)^2,
]
and the complete half-line-plus-remainder schoolbook estimate by that
term plus the explicit polynomial remainder operation envelope times
(C_{\mathrm{word}}W_{\mathrm{rem}}^2).

This removes dependence on the individual shift index and on
sample-by-sample branch uniformity. It does **not** assume the workspace
or selector is monotone in the numerator: the range maximum includes all
possible numerator values up to (M).

**Remaining:** simplify or asymptotically estimate the parameter-only
finite maxima (E_{\max}(M)) and (W_{\max}(M)), estimate the derived
remainder workspace, integrate the small-(\tau) branch, and prove the
global low-mode evaluator bound.

**Validation state:** the user's latest green build covers the concrete
remainder workspace through `MordellRemainderFullWorkspaceBitWidth.lean`.
The constructor operation audit, uniform half-line aggregation, and
parameter-only range-bound modules are now registered on `main) and
need targeted plus full Lake validation. No completion percentage
increase is recorded.


## 2026-12-23 low-mode: explicit half-line selector and cutoff parameter envelopes

The user has now reported a green full build for the preceding
constructor-operation, uniform half-line aggregation, and parameter-only
sample-envelope modules.

Added `MordellHalflineSelectorParameterEnvelope.lean` and registered it in
the `FrequencyLocalized.lean` umbrella.

This removes two more finite maxima from the parameter-only half-line
workspace audit:

- The Watson selector workspace over every numerator (0\leq v\leq M)
  is bounded by the explicit bit width of its literal polynomial size
  expression with (v) replaced by (M).
- The entire-series cutoff index is bounded by
  (8M^2s_d+1+m). This uses only `Nat.div_le_self`, so the bound does
  not need a lower bound on the denominator.
- The full cutoff workspace is bounded by an explicit size expression
  in (s_n,s_d,M,v_d,m), then converted to a bit-width budget.
- Finite maxima of the selector workspace, cutoff workspace, and cutoff
  index over all (v\leq M) are each bounded by those explicit formulas.

This is deliberately a two-branch overhead envelope: it does not infer
that all shifted samples use the same dispatcher branch.

**Remaining:** the dominant E-core/input workspace maximum still needs a
parameter-only asymptotic bound. The next step is to propagate (v\leq M)
and the cutoff-index bound through the Watson and entire-series core and
input workspace formulas. The final low-mode work still includes the
small-(\tau) branch and the global evaluator bound.

**Validation state:** the user's latest green full build validates the
previous low-mode modules through
`MordellHalflineParameterBoundBitCost.lean`. The newly added
`MordellHalflineSelectorParameterEnvelope.lean` and its umbrella import
are now on `main` and need a fresh targeted build followed by `lake build`.
No completion-percentage increase is claimed.


## 2026-12-23 low-mode: explicit parameter envelope for the complete E workspace

Added `MordellHalflineEWorkspaceParameterEnvelope.lean` and registered it
in `FrequencyLocalized.lean`.

The module propagates the common shifted-numerator cap
(M=2|u_n|+(2K+1)u_d) through the full workspace formulas rather than
leaving the E workspace as a finite maximum over all numerators up to M.

The proof layer establishes monotonicity for the relevant source-level
width expressions:
- natural-cast integer widths and rounded-division workspaces;
- raw `GFx.mulR` and multiplicative-chain workspaces;
- integer square-root workspaces;
- the entire-series rational input, initial values, ratios, and core;
- the Watson rational-input workspace (the Watson core workspace itself
  is independent of the shifted numerator).

For the entire-series branch, the previous module supplies
(K_{\mathrm{cut}}\leq 8M^2s_d+1+m). Monotonicity in both numerator and
truncation index then bounds its actual core workspace by the formula at
((M,K_{\mathrm{cut}})).

The final theorem
`mordellHalflineParameterEWorkspaceMax_le_explicit` bounds the
parameter-only maximum of the **complete effective E workspace**, including
the selected iterative core, rational/Machin/square-root input
constructors, selector, and cutoff temporaries, by one explicit
parameter expression. It handles both selector outcomes independently;
there is no common-branch assumption.

**Remaining:** the primitive-operation envelope maximum
(E_{\max}(M)) still needs an explicit formula; then combine that with
the workspace bound to obtain a closed half-line schoolbook estimate.
The concrete remainder workspace still needs a similarly simplified
parameter expression. After those, the small-(\tau) branch and global
low-mode evaluator theorem remain.

**Validation state:** the user's latest reported green build validates
the previous selector/cutoff envelope module. The new
`MordellHalflineEWorkspaceParameterEnvelope.lean` and its umbrella
import are committed to `main` and need targeted plus full local Lake
validation. No completion-percentage increase is claimed.


## 2026-12-23 low-mode: explicit half-line primitive-operation envelope

Added `MordellHalflinePrimitiveParameterEnvelope.lean` and registered it
in `FrequencyLocalized.lean`.

The actual E-call primitive envelope is branch-dependent. This module
bounds both possibilities uniformly over every shifted numerator
(v\leq M):

- The Watson primitive count is its existing explicit quadratic in the
  outer truncation parameter (N), plus the constructor ledger.
- The entire-series primitive count is quadratic in its cutoff. The
  prior cutoff lemma substitutes (8M^2s_d+1+m) for that cutoff.
- Taking the maximum of those two expressions bounds the complete
  finite primitive-operation maximum (E_{\max}(M)), without assuming
  the Boolean selector has the same outcome at every sample.

The main theorem
`mordellHalfAndRemainderLiteralUniformSchoolbookBitCost_le_explicit`
then substitutes both this operation envelope and the new complete
E-workspace envelope into the aggregate schoolbook estimate. Its E
contribution is now bounded by a formula with no finite maximum over
shifted numerators. The remainder contribution retains its already
derived `mordellRemainderFullWorkspaceBitBudget`.

**Remaining:** simplify the explicit E-workspace formula to a transparent
polylogarithmic/asymptotic bound in the low-mode regime; similarly simplify
the concrete remainder workspace formula. Then connect the resulting
parameter inequalities to the selected low-mode parameter choices,
integrate the small-(\tau) branch, and prove the global evaluator bound.

**Validation state:** the user's latest reported green build validated
through `MordellHalflineSelectorParameterEnvelope.lean`. The newer
`MordellHalflineEWorkspaceParameterEnvelope.lean`,
`MordellHalflinePrimitiveParameterEnvelope.lean`, and their umbrella
imports are on `main` and need targeted builds followed by full
`lake build`. No completion-percentage increase is claimed.


## 2026-12-23 low-mode: selector-failure linear cutoff

Added `MordellHalflineBranchCutoffBound.lean` and registered it in
`FrequencyLocalized.lean`.

A branch-sensitive inequality is now formalized. If the executable
Watson selector returns false, then either (v_n=0), or
[
3v_n^2s_d < (4N+2)v_d^2s_n.
]
In the positive-(v_n) case this implies
[
\frac{8v_n^2s_d}{v_d^2s_n}<8(4N+2),
]
so the actual entire-series cutoff satisfies
[
K_{\mathrm{cut}}\le 8(4N+2)+m=32N+16+m.
]
The proof uses the quotient identity (\lfloor a/b\rfloor b\le a)
and does not need separate positivity hypotheses on the rational inputs.

This is an important sharpening of the generic
(8M^2s_d+1+m) cap from the earlier parameter-only cutoff audit:

- `MordellHalflineEWorkspaceParameterEnvelope.lean` now evaluates the
  entire-series **core** at the linear cutoff cap (32N+16+m), while
  retaining (M) for numerator-dependent input widths.
- `MordellHalflinePrimitiveParameterEnvelope.lean` now bounds the
  entire primitive-operation branch by the same linear cutoff cap.
- Consequently the half-line primitive-operation maximum is bounded by
  an explicit formula in (p,P,Q,N,m) alone; it no longer depends on
  (M), (u_n), (u_d), or the individual sample numerator.

The complete workspace envelope still uses the conservative
(M)-dependent raw selector/cutoff workspace for the arithmetic that
forms the cutoff numerator and denominator. That is distinct from the
entire-series core truncation length and remains the next workspace
refinement.

**Validation state:** the user's latest reported green build validated
the selector/cutoff envelope module. The new branch-cutoff module and
updated workspace/primitive envelope modules are on `main`, registered
in `FrequencyLocalized.lean`, and need targeted builds followed by
full `lake build`. No completion-percentage increase is claimed.


## 2026-12-23 low-mode: branch-sensitive cutoff workspace

Refined the dispatcher workspace definition in
`MordellESelectorCutoffWordCost.lean`: the complete E workspace now
includes the entire-series cutoff-construction workspace only when the
Watson selector is false. The selector arithmetic remains included in
both branches. This matches the actual control flow instead of charging
an unexecuted cutoff on Watson samples.

Extended `MordellHalflineBranchCutoffBound.lean` with a raw-word
workspace envelope for the false-selector cutoff constructor. Under
(s_d>0) and selector failure:
- (v_n^2s_d < (4N+2)v_d^2s_n);
- the numerator (v_n), its square, and (8v_n^2s_d) are bounded by
  multiples of ((4N+2)v_d^2s_n);
- the integer quotient and its successor are bounded by (8(4N+2));
- the final cutoff is bounded by (32N+16+m).

Thus the bit width of every raw cutoff-construction word is bounded by
`mordellFalseSelectorCutoffWorkspaceParameterEnvelope`, which depends
on (N,s_n,s_d,v_d,m) and **not** on the half-line numerator cap (M).

Updated `MordellHalflineEWorkspaceParameterEnvelope.lean` to use this
branch-sensitive cutoff workspace bound. The explicit complete E-workspace
envelope still depends on (M) through the selector arithmetic and the
rational input constructors, but no longer through the fallback cutoff
constructor. The workspace-max theorem now records the necessary
(s_d>0) hypothesis, as required by the actual rational evaluator.

Updated the combined explicit schoolbook theorem in
`MordellHalflinePrimitiveParameterEnvelope.lean` to carry the same
positive-denominator hypothesis.

**Validation state:** the user's latest reported green build validated
the previous selector/cutoff parameter envelope. The branch-sensitive
cutoff raw-workspace proof, branch-dependent full workspace definition,
and updated E-workspace/combined-cost modules are on `main` and need
targeted builds followed by full `lake build`. No completion-percentage
increase is claimed.


## 2026-12-23 low-mode: explicit quadratic bound for E primitive operations

Extended `MordellHalflinePrimitiveParameterEnvelope.lean` with a
closed-form operation polynomial. Replacing both literal Machin-pi
operation counts by the certified bound `8*P^2+10*P+3` gives:

`E_poly <= 19*N^2 + 2*N + 28*(32*N+16+m)^2 + 4*(32*N+16+m) + 24*P^2 + 33*P + 5*p + 2*Q + 104`.

With `T = N+m+P+p+Q+1`, the module proves
`E_poly <= 30000*T^2`.

This makes the E-call primitive count an explicit quadratic polynomial in
the outer evaluator parameters. It has no dependence on the half-line
shift cap M, the rational input denominator data, or the individual
sample numerator.

The combined theorem
`mordellHalfAndRemainderLiteralUniformSchoolbookBitCost_le_30000_parameterSquare`
now substitutes this bound directly into the half-line schoolbook cost.
The E contribution is at most `(2*K)*30000*T^2*Cword*W_E^2`, where
`W_E` is the explicit branch-sensitive workspace envelope. The concrete
remainder contribution is unchanged.

**Validation state:** the user has not yet built the current
branch-sensitive workspace refinements or the new closed-polynomial
proof. Targeted and full Lake builds are still required. No
completion-percentage increase is claimed.


## 2026-12-23 low-mode: linear E workspace bound

Added `MordellHalflineEWorkspaceLinearBound.lean` and registered it in
`FrequencyLocalized.lean`.

The module isolates a single base operand-width expression
`B_E = mordellHalflineEWorkspaceBaseOperandBitBudget(...)`. It contains
both rational E input workspaces, the parameter-only selector and
false-branch cutoff workspaces, and the non-iterative initial/factor/ratio/
denominator widths for both E branches.

The key generic estimate is source-structural:
`mordellGFxChainBitBudget A F n <= (n+1)*(B+1)` whenever the initial
width A and repeated factor width F are at most B. The actual raw
`GFx.mulR` workspace is then bounded by the chain width plus a constant
multiple of B; the entire-series `rdivG` workspaces are bounded by
two or three copies of B+1.

The instantiated conclusions are:

- Watson core workspace: at most `(N+7)*(B_E+1)`.
- Entire-series core workspace, whenever its actual cutoff K is at most
  `Kcut = 32*N+16+m`: at most `(K+7)*(B_E+1)`.
- Complete effective E workspace envelope:
  `W_E <= (Kcut+8)*(B_E+1)`.

The final theorem
`mordellHalfAndRemainderLiteralUniformSchoolbookBitCost_le_linearWorkspace`
substitutes this into the already-established operation bound
`E_operations <= 30000*T^2`, where
`T=N+m+P+p+Q+1`. Thus the E contribution to the complete
half-line/remainder schoolbook estimate is now bounded by

`(2*K)*30000*T^2*Cword*(Kcut+8)^2*(B_E+1)^2`.

The concrete remainder term is unchanged and still uses
`mordellRemainderFullWorkspaceBitBudget`.

This closes the *linear dependence on the actual E iteration cutoff* in
the workspace expression. It does not yet show that B_E is polylogarithmic
in the outer input, nor simplify the remainder workspace. The next step
is to bound the individual operand widths in B_E by explicit sums of the
binary widths of p, P, Q, N, m, sn, sd, M, and vd, and then instantiate
those bounds in the chosen low-mode parameter schedule.

**Validation state:** the user's latest reported green build covers the
previous quadratic E operation/workspace bound. The new
`MordellHalflineEWorkspaceLinearBound.lean` and its umbrella import are
committed to `main` and need targeted plus full Lake validation. No
completion-percentage increase is claimed.


## 2026-12-23 low-mode: explicit sum envelope for E operand widths

Added `MordellHalflineEOperandSumBound.lean` and registered it in
`FrequencyLocalized.lean`.

This opens the nested maxima in the E rational-input constructors and
replaces them with transparent sums:

- The Watson input workspace is bounded by the sum of the Machin-pi
  workspace, both rounded-division workspaces, and the sqrt(2) workspace.
- The entire-series input workspace is bounded by the Machin-pi
  workspace, its rounded-division workspace, and the five components of
  the two initial square-root/radicand constructions.
- The Machin-pi workspace is bounded by
  `20*(P+1) + bitWidth(2*P+1) + bitWidth(P)`.
- The sqrt(2) workspace is bounded by `3*(Q+1)`.

Combining these with the existing selector, false-branch cutoff, chain
factor, ratio, and denominator widths gives
`mordellHalflineEWorkspaceExplicitOperandSumBudget`, and the theorem
`mordellHalflineEWorkspaceBaseOperandBitBudget_le_explicitSum` proves
that this explicit sum dominates the former base width.

The combined schoolbook theorem
`mordellHalfAndRemainderLiteralUniformSchoolbookBitCost_le_explicitOperandSum`
now substitutes the sum envelope directly into the E contribution:
`(2*K)*30000*T^2*Cword*(Kcut+8)^2*(S_E+1)^2`, with the concrete
remainder contribution unchanged. Here `S_E` is the explicit sum
envelope, not a finite maximum over sample numerators or branches.

**Remaining:** estimate the individual binary-width terms in `S_E`
from the outer parameter schedule, simplify the remainder workspace in
the same way, integrate the small-`tau` branch, and prove the global
low-mode evaluator bound. This is an explicit operand-sum bound, not yet
the `N^(3/10+o(1))` conclusion.

**Validation state:** the user's latest green build validates the prior
linear E workspace theorem. The new operand-sum module and its umbrella
import are committed to `main` and need a targeted build followed by
full `lake build`. No completion-percentage increase is claimed.


## 2026-12-23 low-mode: selector and fallback-cutoff width reduction

Added `MordellHalflineESelectorCutoffWidthSum.lean` and registered it
in `FrequencyLocalized.lean`.

The module proves generic Nat.log lemmas converting a certified
power-of-two size bound into a bit-width bound, then applies product and
sum width inequalities to the exact source-level polynomial expressions.

The Watson selector's raw parameter envelope is now bounded by an
explicit sum involving only the primitive widths of
`N, sn, sd, M, vd`. The false-selector cutoff-constructor envelope is
similarly bounded by an explicit sum involving only the primitive widths
of `N, sn, sd, vd, m`. In particular, widths of the large products
`(4*N+2)*vd^2*sn`, `8*(4*N+2)`, and the cutoff
`8*(4*N+2)+m` have been opened into sums of factor widths.

The theorem
`mordellHalflineEWorkspaceExplicitOperandSumBudget_le_selectorCutoffReduced`
substitutes these primitive-width sums into the common E operand
envelope, and
`mordellHalfAndRemainderLiteralUniformSchoolbookBitCost_le_selectorCutoffReducedOperandSum`
propagates the reduction through the complete half-line/remainder
schoolbook estimate. The remainder term is unchanged.

**Remaining:** reduce the other derived-product widths in the Watson and
entire-series rational constructors and in the initial square-root
workspaces; bound the remaining core ratio/chain terms and the concrete
remainder workspace; then apply the actual low-mode parameter schedule,
integrate the small-`tau` branch, and close the global low-mode
evaluator theorem. No `N^(3/10+o(1))` conclusion is claimed yet.

**Validation state:** the user's latest green build validates
`MordellHalflineEOperandSumBound.lean`. The new selector/cutoff width
reduction module and its umbrella import are committed to `main` and
need a targeted build followed by full `lake build`. No
completion-percentage increase is claimed.


## 2026-12-23 low-mode: shift-cap width for the entire-series initial workspace

Added `MordellHalflineEShiftWidthBound.lean` and registered it in
`FrequencyLocalized.lean`.

For the exact half-line shift cap
`M = 2*|u_n| + (2*K+1)*u_d`, the module proves

`bitWidth(M) <= bitWidth(u_n) + bitWidth(u_d) + bitWidth(K) + 9`.

It then propagates that bound through the entire-series initial-value
construction. The square-root workspaces for
`sqrtRatFx(p, sd, 4*sn)` and
`sqrtRatFx(p, (M*sd)^2, 2*(vd*sn)^2)`, together with all three
materialized radicand-product words, are bounded by
`mordellHalflineEInitialShiftWidthEnvelope`. The new theorem
`mordellEntireEInitialWorkspaceBitBudget_le_shiftInputs` therefore
removes the derived shift-cap value M from this part of the workspace
bound: only the original numerator, denominator, shift limit, and their
binary widths remain.

A generic `sqrtRatFx` workspace-to-sum inequality and explicit product
and square width lemmas are also provided for reuse in the remaining
rational-constructor reductions.

**Remaining:** remove M from the Watson/entire rational input workspaces,
the selector-width sum, and the E ratio/chain widths using the same
shift-cap bit-width estimate. Then simplify the remainder workspace,
apply the actual low-mode parameter schedule, integrate the small-`tau`
branch, and close the global evaluator theorem. This does not yet prove
the `N^(3/10+o(1))` bound.

**Validation state:** the user's latest green build validates
`MordellHalflineESelectorCutoffWidthSum.lean`. The new shift-width
module and umbrella import are committed to `main` and need a targeted
build followed by full `lake build`. No completion-percentage increase
is claimed.


## 2026-12-23 low-mode: remove the shift cap from the complete E operand sum

Added `MordellHalflineEShiftInputWorkspaceBound.lean` and registered it
in `FrequencyLocalized.lean`.

The module propagates
`M = 2*|u_n| + (2*K+1)*u_d` only through its binary-width bound
`bitWidth(M) <= bitWidth(u_n)+bitWidth(u_d)+bitWidth(K)+9`.
It then removes M from all remaining E-side operand terms:

- The Watson selector width sum is rewritten using the shift-input
  width budget.
- Both Watson rational rounded-division operand sums are bounded using
  that width and the explicit Machin-pi / sqrt(2) output bounds.
- The entire-series wFx numerator and rounded-division sum are bounded
  using the same shift-input width.
- The entire-series initial square-root and radicand-product sum uses
  the already-established shift-input envelope.
- The entire-series start and ratio coordinate widths are bounded
  directly in terms of the shift-input width.

The new definition
`mordellHalflineEWorkspaceShiftInputOperandSumBudget` contains no
derived shift-cap value M. The theorem
`mordellHalflineEWorkspaceSelectorCutoffReducedOperandSumBudget_le_shiftInput`
proves that it dominates the previous selector/cutoff-reduced operand
sum at the exact half-line cap. Finally,
`mordellHalfAndRemainderLiteralUniformSchoolbookBitCost_le_shiftInputOperandSum`
carries that substitution into the complete half-line/remainder
schoolbook estimate; the remainder workspace term is unchanged.

This removes the artificial M from the E operand-sum bound. It does not
yet instantiate the original rational widths or precision parameters in
the final low-mode schedule.

**Remaining:** simplify the remaining primitive rational widths in the
new shift-input envelope, reduce the concrete remainder workspace to
primitive input widths, then apply the selected parameter schedule,
integrate the small-`tau` branch, and close the global low-mode
evaluator bound. No `N^(3/10+o(1))` conclusion is claimed yet.

**Validation state:** the user's latest green build validates
`MordellHalflineEShiftWidthBound.lean`. The new M-free operand-sum
module and umbrella import are committed to `main` and need a
targeted build followed by full `lake build`. No completion-percentage
increase is claimed.

## 2026-12-23 low-mode: exact fixed power-of-two operand widths

Added `MordellHalflineEPowerWidthReduction.lean` and registered it in
`FrequencyLocalized.lean`.

The new module proves the exact identities
`mordellNatBitWidth (2^k) = k+1` and
`mordellIntBitWidth (2^k : ℤ) = k+1`. It substitutes these identities
through every fixed power-of-two term in the M-free E operand envelope:
the Watson rate numerator/denominator inputs, the entire-series rate
inputs, the wFx numerator, the direct ratio/chain operands, and the
final precision-scale operand. The new
`mordellHalflineEWorkspaceShiftPowerReducedOperandSumBudget` is
definitionally equal to the preceding shift-input budget after those
exact normalizations, and
`mordellHalfAndRemainderLiteralUniformSchoolbookBitCost_le_powerReducedOperandSum`
carries the normalized expression into the complete cost estimate.

The Machin-pi part is also reduced one step further:
`bitWidth(2P+1) <= bitWidth(P)+5`, yielding the explicit workspace
envelope `20*(P+1)+2*bitWidth(P)+5`.

**Remaining:** substitute this reduced pi envelope through the E sum,
then reduce the remaining derived rational/product widths and the
concrete remainder workspace. Afterward instantiate the chosen low-mode
precision/parameter schedule, integrate the small-(tau) branch, and close
the global low-mode evaluator theorem. This is still an explicit
operand/workspace bound, not an `N^(3/10+o(1))` conclusion.

**Validation state:** the user's latest green build validates
`MordellHalflineEShiftInputWorkspaceBound.lean`. The new power-width
module and its umbrella import are committed to `main` and need a
targeted build followed by full `lake build`. No completion-percentage
increase is claimed.

## 2026-12-23 low-mode: reduced Machin-pi workspace through the E envelope

Added `MordellHalflineEPiWorkspaceReduction.lean` and registered it in
`FrequencyLocalized.lean`.

The prior power-width module reduced each fixed `bitWidth(2^k)` term and
proved the Machin-pi constructor envelope is at most
`20*(P+1)+2*bitWidth(P)+5`. This module now substitutes that smaller
expression at every occurrence in the complete E operand sum:

- all three Machin-pi occurrences in the Watson rational-input workspace;
- both occurrences in the entire-series rational-input workspace;
- the wFx numerator used by the entire-series rational division;
- the entire-series ratio coordinate, which reuses that numerator.

The new `mordellHalflineEWorkspaceShiftPiReducedOperandSumBudget`
dominates the previous power-reduced E sum. The new theorem
`mordellHalfAndRemainderLiteralUniformSchoolbookBitCost_le_piReducedOperandSum`
propagates the reduction through the complete half-line/remainder
schoolbook estimate; the concrete remainder term is unchanged.

**Remaining:** reduce the other derived rational/product widths in the
E input constructors and core, then simplify the concrete remainder
workspace. After those pieces, instantiate the actual low-mode parameter
schedule, integrate the small-(tau) branch, and close the global evaluator
bound. This remains a parameterized schoolbook estimate, not yet the
`N^(3/10+o(1))` conclusion.

**Validation state:** the user confirmed the preceding
`MordellHalflineEPowerWidthReduction.lean` and full build green. The new
pi-workspace reduction module and its umbrella import are committed to
`main` and need a targeted build followed by full `lake build`. No
completion-percentage increase is claimed.

## 2026-12-23 low-mode: primitive rational-width reduction in the E envelope

Added `MordellHalflineERationalWidthReduction.lean` and registered it in
`FrequencyLocalized.lean`.

The new module replaces the remaining derived rational and index widths
in the pi-reduced E operand sum with original-input width expressions:

- The rho numerator width is written exactly as
  `(p+1)+bitWidth(sn)+(P+1)+2*bitWidth(vd)`.
- The reciprocal-rate numerator is bounded by
  `(p+1)+3*(Q+1)+(P+1)+bitWidth(vd)`.
- The Watson odd-index factor adds at most
  `bitWidth(N)+5` to the rho width.
- The entire-series even/odd ratio denominator adds at most six bits
  to the width of its cutoff index.
- The false-selector cutoff itself has width at most
  `bitWidth(N)+bitWidth(m)+13`.

The resulting
`mordellHalflineEWorkspaceShiftPrimitiveWidthOperandSumBudget`
dominates the pi-reduced envelope, and
`mordellHalfAndRemainderLiteralUniformSchoolbookBitCost_le_primitiveWidthOperandSum`
propagates it into the full half-line/remainder schoolbook estimate.
The original `sn` and `sd` inputs are retained throughout the definitions
and the theorem; the remainder contribution is unchanged.

**Remaining:** simplify the E core's remaining linear-in-cutoff/precision
workspace terms, then reduce the concrete remainder workspace itself.
Afterward instantiate the selected low-mode schedule, integrate the
small-(tau) branch, and close the global evaluator theorem. This remains
an explicit schoolbook cost estimate, not yet the
`N^(3/10+o(1))` conclusion.

**Validation state:** the user subsequently reported a green full
repository build, validating the primitive rational-width module and its
umbrella registration. No completion-percentage increase is claimed.

**2026-12-23 proof repair after local validation diagnostics:** the first
build attempt for `MordellHalflineERationalWidthReduction.lean` exposed
two issues in the newly added comparison layer. The aggregate inequality
now explicitly normalizes the rho numerator identity before arithmetic
discharge. The total-cost corollary no longer simplifies through large
workspace definitions: it applies the preceding pi-reduced estimate
directly, then uses monotonicity of addition, squaring, and multiplication.
The user subsequently reported a green full build, validating this
repair on the current mainline source.



## 2026-12-23 low-mode: dyadic range reduction in the concrete remainder workspace

Added `MordellRemainderDyadicRangeReduction.lean` and registered it in
`FrequencyLocalized.lean`.

The source-derived remainder workspace contains finite recursive maxima
of widths of the dyadic words (2^i). The new generic upper-bound lemmas
for the signed and natural finite-range maxima, together with the exact
identity `bitWidth(2^i)=i+1`, remove every *pure dyadic range maximum*
from the H/G coefficient-input workspaces, the reciprocal-rate input
workspace, and the factorial scaling word.

The reduction is propagated structurally:
- the H and G constructor envelopes are replaced by dyadic-reduced input
  envelopes, then combined into a reduced common coefficient-input width;
- monotonicity of the persistent coefficient-table recurrence and its
  raw-product/row-sum workspace carries that bound to the concrete table;
- the reciprocal-rate input and factorial/rate stream receive corresponding
  reduced envelopes;
- a final monotonicity argument proves that the new complete remainder
  workspace dominates the original `mordellRemainderFullWorkspaceBitBudget`,
  including its final weighted products and outer sum prefixes.

This is deliberately a first reduction layer: factorial-prefix maxima,
rational coefficient-product maxima, and mixed dyadic/denominator products
remain explicit. The module does not yet give a polylogarithmic bound for
the complete remainder workspace or instantiate the low-mode parameter
schedule.

**Validation state:** the user reported a green full build after the E-side
rational-width repair. The new dyadic-reduction module and umbrella import
are now committed to `main`; they still need a targeted build followed by
full `lake build`. No completion-percentage increase is claimed.


## 2026-12-23 low-mode: factorial-prefix width reduction in the concrete remainder

Added `MordellRemainderFactorialRangeReduction.lean` and registered it in
`FrequencyLocalized.lean`.

Using `Nat.factorial_le_pow`, the module proves that every factorial
prefix through (J_r) fits the single explicit width
`Jr * bitWidth(Jr) + 1`. The proof uses
(j! \le j^j \le 2^{j\,bitWidth(j)}), then monotonicity of binary width
and multiplication for (j\le J_r). This removes the recursive maximum
over all factorial-prefix widths.

The estimate is propagated through:
- the exact factorial-times-rate weight word;
- the H and G rational coefficient-input workspace envelopes;
- the common H/G input width and persistent coefficient-table workspace;
- the complete factorial/rate weight stream, including its final raw
  rounded multiplication;
- the full concrete remainder workspace, including the final
  coefficient-times-weight product and all outer sum prefixes.

The new final comparison theorem is
`mordellRemainderFullWorkspaceBitBudget_le_factorialReduced`.
The remaining pi-power, input-numerator/denominator, and mixed
rational-product range maxima are intentionally retained for subsequent
reductions. This does not yet instantiate the low-mode parameter schedule
or prove the (N^{3/10+o(1)}) target.

**Validation state:** the user confirmed the dyadic remainder reduction
module and full build green. This factorial-range module and its umbrella
import are committed to `main`; targeted and full Lake builds are still
required. No completion-percentage increase is claimed.


## 2026-12-23 piFx power-range workspace reduction

After the user-confirmed green build through the factorial-prefix reduction, commit f25ea34 adds `MordellRemainderPiPowerRangeReduction.lean`. It proves the uniform bound

\[
\max_{0\le j\le J_r}\operatorname{bitWidth}(\pi_F(P)^j)
\le J_r\operatorname{bitWidth}(\pi_F(P))+1,
\]

then replaces the pure piFx-power maxima in both H and G coefficient-input workspaces. The smaller common input is propagated through the persistent coefficient table and the complete weighted remainder workspace, including the final mulR temporaries and sum-prefix accumulator. The full source-derived Wrem is now bounded by `mordellRemainderFullPiReducedWorkspaceBitBudget`, with dyadic, factorial-prefix, and pure piFx-power maxima eliminated. Other rational coefficient-product maxima remain. This source addition awaits the next local Lean build confirmation; no local compiler is available in this workflow.


## 2026-12-23 mixed rational-product remainder reduction

After the user-confirmed green build through the pure piFx-power reduction, commit f6ca417 adds `MordellRemainderMixedProductRangeReduction.lean`. It replaces the G-input finite maxima for `(-1)^k * (piFx P)^k` and `2^(P*k) * sd^k` by explicit exponent/base-width budgets. The smaller G coefficient input is propagated through the common H/G input envelope, persistent coefficient table, and complete Wrem workspace, including final weighted multiplication temporaries and the partial-sum accumulator. The full source-derived remainder workspace is bounded by `mordellRemainderFullMixedReducedWorkspaceBitBudget`. Other rational numerator/denominator and rounded-division maxima remain. This module awaits local Lean validation; no local compiler is available in this workflow.


## 2026-12-23 low-mode: complete Gaussian numerator/denominator range reduction

Added `MordellRemainderGInputProductRangeReduction.lean` and registered it
in `FrequencyLocalized.lean`.

The source definitions factor the Gaussian rational inputs exactly as

- numerator: `((-1)^k * piFx(P)^k) * sn^k`;
- denominator: `(2^(P*k) * sd^k) * k!`.

The first factor of each product already has an explicit range-width
budget from the mixed-product reduction; the remaining numerator power
uses its existing finite range maximum, while the factorial prefix uses
the explicit factorial budget. The new pointwise theorems
`mordellRemainderGInputNumeratorBitWidth_le` and
`mordellRemainderGInputDenominatorBitWidth_le` combine these factors
using the signed-integer multiplication fit lemma. Their finite-maximum
corollaries eliminate both complete G-input numerator and denominator
range maxima.

This is the factor-level reduction only. The next step is to substitute
the two new bounds into the mixed-reduced G workspace, then propagate
that smaller input through the common H/G coefficient envelope, table,
and complete Wrem. The remaining scaled-numerator and rounded-division
workspace maxima are still present; this does not yet establish the
polylogarithmic Wrem or the global low-mode evaluator bound.

**Validation state:** the new module and umbrella import are committed to
`main`; targeted and full Lake builds are required. No local Lean
compiler is available in this workflow, so compilation is not claimed.


## 2026-12-23 low-mode: propagate Gaussian product reductions through Wrem

Added `MordellRemainderGInputWorkspaceProductReduction.lean` and
registered it in `FrequencyLocalized.lean`.

The new G-input workspace replaces the complete numerator and
denominator range maxima with the factorized budgets proved in
`MordellRemainderGInputProductRangeReduction.lean`. A monotonicity
theorem shows that this envelope dominates the previous mixed-reduced
G-input workspace. The reduction is then propagated through the common
H/G coefficient-input envelope, the persistent coefficient table, and
the complete weighted remainder multiplication/accumulation. The
resulting endpoint is
`mordellRemainderFullWorkspaceBitBudget_le_productReduced`.

The scaled numerator range maximum and the rounded-division workspace
maximum remain unchanged in this layer. In particular, this is a
structural workspace reduction, not yet an asymptotic Wrem estimate or
the final low-mode evaluator theorem.

**Validation:** module and umbrella import committed to `main`.
Static checks and Lake builds remain to be run; compilation is not
claimed in this workflow.


## 2026-12-23 low-mode: explicit precision form for the polynomial remainder workspace

Extended `MordellRemainderTablePolynomialEnvelope.lean` with an exact
normal form for every raw rounded-Gaussian-multiplication workspace:
`mordellGFxMulRWorkspaceExplicitBitBudget` replaces the two widths of
`2^p` and `2^(p+1)` by their exact values `p+1` and `p+2`.

The polynomial persistent-table envelope now has an explicit variant
whose raw multiplication component contains no binary-width calls on
powers of two. This is propagated through the final coefficient-times-
weight multiplication and the outer accumulation width, yielding
`mordellRemainderFullExplicitPolynomialWorkspaceBitBudget` and the
endpoint
`mordellRemainderFullWorkspaceBitBudget_le_explicitPolynomial`.

The coefficient table is now bounded by a quadratic polynomial in its
common reduced input width and `Jr`; all rounded-product precision-scale
widths in this envelope are explicit. The factorial-reduced reciprocal-
rate stream remains source-exact, and its chain/input sub-budgets are
the next reduction target. This is still a workspace bound, not the
global low-mode evaluator or the `N^(3/10+o(1))` conclusion.

**Validation:** committed to `main` in commit
`501f0dbf3e334c756928b84a1964d1553ddae2c2`. The existing umbrella
import already covers this module. The user confirmed the preceding
polynomial-table Wrem bound green; this new exact-width layer still
requires the targeted module build and full `lake build`.


## 2026-12-23 low-mode: explicit reciprocal-rate chain workspace

Extended `MordellRemainderTablePolynomialEnvelope.lean` to normalize
the factorial/rate stream itself. The initial rate-chain word has exact
width `p+1`, so
`mordellRemainderRateInvChainBitBudget_eq_explicit` replaces its
`mordellIntBitWidth (2^p)` term by that expression. The chain's raw
rounded-multiplication workspace is then normalized by the same exact
`2^p`/`2^(p+1)` width identities used for the table and final product.

This gives
`mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget_eq_explicit`
and the complete endpoint
`mordellRemainderFullWorkspaceBitBudget_le_fullyExplicit`.
The remaining rate-input rational numerator/denominator and rounded-
division budgets are retained exactly; no analytic asymptotic estimate
has yet been substituted for them. The coefficient-table recurrence,
factorial range, pure dyadic maxima, pi-power maxima, mixed product
maxima, complete G numerator/denominator maxima, scaled numerator
maxima, and G/H rounded-division maxima have already been propagated
through the Wrem envelope.

**Validation:** code committed to `main`; umbrella import was already
present. Static checks found the new endpoint, stream equality, and no
`sorry`/`admit`. The user confirmed the previous explicit polynomial
workspace green; this reciprocal-rate normalization still requires the
targeted module build and full `lake build`.


2026-12-23 low-mode: explicit reciprocal-rate rational input widths

- Added exact numerator and denominator product-tree width expressions for
  the literal `ratInvFx` constructor. The (2^p), (2^P), and (2^Q)
  leaves now contribute (p+1), (P+1), and (Q+1) directly.
- Added an explicit rounded-division workspace using the exact
  `max (A+1) B + 1` shape of `rdivG`.
- Proved the dyadic-reduced rate-input workspace is exactly equal to this
  expression. The remaining non-dyadic leaves are still represented by
  their actual `sqrt2Fx`, `piFx`, and rational-data integer widths.
- This is an exact workspace normalization, not yet a closed asymptotic
  bound for the Machin-pi and square-root constructors.
- Code commit: `101e346f540414033de860f8a7e54b31f8553d58`.
- Static review only; run the targeted module and full `lake build`.


## 2026-12-23 low-mode: linear sqrt2 constructor workspace

- Added an exact simplification of the literal sqrt2Fx workspace: mordellSqrt2FxWorkspaceBitBudget Q = 4 * Q + 2.
- This follows from the source-derived square-root output width 2 * (2 * Q + 1), which dominates the radicand width 2 * Q + 1; no asymptotic assumption or cached computation is introduced.
- The reciprocal-rate input workspace can now replace its remaining sqrt2 constructor maximum by a linear expression. The Machin-pi workspace is the remaining constructor width to reduce.
- Code commit: 14ef90f15ef2193921d2290a9be86e1255ac6cfc.
- Static review only; run the targeted module and full lake build locally.


## 2026-12-23 low-mode: parameterized Machin and sqrt2 remainder-input workspace

Extended `MordellRemainderWeightWorkspaceBitWidth.lean` with a single
parameter envelope for the complete literal Machin-pi workspace:
`20*(P+1) + 2*bitWidth(2*P+1) + 2*bitWidth(P) + 10`.
The bound covers the raw odd-index and power words, denominator products,
dyadic dividends, signed terms and partial sums, and final `piFx` output;
it is not merely a bound on the returned approximation.

The exact sqrt2 constructor workspace in the current source is
`2*Q+3). Substituting both constructor bounds into the explicit
reciprocal-rate input workspace gives
`mordellRemainderRateInvInputParameterWorkspaceBitBudget`.
The rational numerator/denominator product-tree and rounded-division
terms are retained exactly. No new module was created, so the existing
umbrella import remains sufficient.

Code commits:
- `eed2a827b19e23a965b4f453c03631f920f17d4a` — parameterized
  constructor workspace endpoint.
- `b03ef37b2ce0adb2f245eec1cdf2144f550178ab` — explicit rewrite of
  the Machin base-width constant in the proof.

**Validation:** static source review only; run the targeted
`MordellRemainderWeightWorkspaceBitWidth` build and full `lake build`.
No compilation is claimed here.


## 2026-12-23 low-mode: close the reciprocal-rate and weight-stream constructor envelope

Extended `MordellRemainderWeightWorkspaceBitWidth.lean` to reduce the
three recursive dyadic range maxima in the literal `ratInvFx`
constructor. The new lemma
`mordellRemainderIntRangeMax_two_pow_eq` proves that the maximum
signed-integer width of (2^0,\ldots,2^n) is exactly (n+1).
Together with the existing exact rational leaf-width identities, this
gives
`mordellRemainderRateInvInputWorkspaceBitBudget_eq_explicit`.
The source-defined constructor workspace is now proved bounded by the
parameterized Machin/sqrt2/rational envelope.

Added
`mordellRemainderWeightStreamParameterWorkspaceBitBudget` and
`mordellRemainderWeightStreamWorkspaceBitBudget_le_parameter`.
This propagates the constructor reduction through the complete
factorial/rate stream while deliberately retaining the source-exact
rounded power-chain, factorial-prefix, and final multiplication costs.
The next reduction target is therefore the remaining chain/factorial
range maxima, after which this stream bound can be substituted into the
polynomial-table Wrem envelope.

Code commits:
- `59842b4c164fd53019dc6c3a92c7f6c9e9cb3d26` — dyadic range
  reduction and weight-stream parameter envelope.
- `3ffb14d6e8710deda746ce69e57bc9e5a8b3157a` — corrected the exact
  dyadic-range rewrite references.

**Validation:** source edits committed; targeted and full builds still
need to be run after this change.
