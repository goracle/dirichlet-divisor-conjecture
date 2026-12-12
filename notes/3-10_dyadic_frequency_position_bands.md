# Dyadic frequency bands → shrinking position bands: audit of the `37/120` proposal

**Summary.** The arithmetic in the proposal is correct — every boxed formula checks. Two
findings on top of it:

1. **It leaves `Y` pinned at the old operating point.** `Y = N^{11/30}` was chosen so that
   the *old* low-frequency evaluator balanced at `3/10`; with the new one, `Y` is free.
   Re-optimizing gives \(\theta = \mathbf{11/36} = 0.30555\) instead of `37/120 = 0.30833`,
   at \((\lambda, y) = (11/36, 13/36)\), \(H = N^{1/18}\). Gain over Li improves from
   `11/840` to `1/63`.
2. **But `11/36 > 3/10`.** The quadratic table is a *weaker* low-frequency evaluator than the
   one already in `BlockPlan.lean`: `eBase = (3/4)(1-2λ)` is cheaper than
   `eTable = 1/4 + y - λ` everywhere in the relevant region (§4). So as an exponent play this
   is a regression against the repo's own target.

**What it is actually worth** (§5): the repo's `3/10` requires **degree-6** blocks
(`ideal_block_ge` + `low_degree_misses`, both proved) under the unproved `FastBlocks`
primitive. This proposal needs only **degree 2**, where fast evaluation of incomplete
quadratic exponential sums is known, certified technology. So it buys *defensibility*, not
speed: a sub-`9/28` figure that does not rest on `FastBlocks`. That is worth having.

Neither proved barrier kills it (§6): `ideal_block_ge` is stated for the balanced-region
phase, not the column phase, and the table here is deliberately **sub**-full-key, so
`full_key_table_ge` does not apply either.

---

## 1. The object, in repo variables

The proposal's starting point,
\[
E(N)=\sum_{a} a\sum_{h\ge1}\frac{\cos(2\pi hN/a)}{h^2},
\]
is exactly `OscRegroup.oscTrunc_regroup` (WP-B1, green):
`oscTrunc = -(2π²)⁻¹ Σ_{n ≤ M} n⁻² Σ_{a ≤ Y} g_n(a)`. Frequency-first is already the
formalized form, so §1 of the proposal needs no new infrastructure.

This is also the object the R2 audit (`notes/R2_high_cut_to_dual_audit.md`) identified as
*the* bottleneck: the low-column block is the high-side cut residual, and
`eCorr`/`eBase` are how the architecture pays for it. So the proposal is aimed at the right
place. Write throughout \(L=N^\lambda\), \(Y=N^y\), \(H=N^\eta\).

## 2. The proposal's arithmetic, checked

| claim | status |
|---|---|
| \(K=XN^{-1/4}\), cubic remainder \(hNK^3/X^4 = hN^{1/4}/X\) | ✓ |
| \(\le N^{\eta-1/12}\) at \(X\ge N^{1/3}\), so need \(\eta<1/12\) | ✓ |
| rounded \(q_2=hNK^2/B^3\) has coefficient range \(R=HNK^2/X^3\); exact rounded-value count \(\lfloor R+1/2\rfloor+1\), then reduce modulo \(K^2\) | ✓ (endpoint allowance retained) |
| table size \(K\min(K^2,\lfloor H\sqrt N/X+1/2\rfloor+1)\ll HN^{1/4}\) when \(H\sqrt N/X\ge3/2\) and \(K\ll XN^{-1/4}\) | ✓ up to an absolute constant |
| block queries \(HX/K = HN^{1/4}\) | ✓ |
| band \(h\asymp T\) concentrates on \(|N-ab|\lesssim Ra/T\) | ✓ |
| position width \(W_T = Y/T\), cost \((Y/T)N^{o(1)}\) | ✓ |
| \(\sum_j Y/(2^jH)=O(Y/H)\) | ✓ |
| balance at \(y=11/30\): \(H=N^{7/120}\), \(\theta=37/120\) | ✓ |
| \(9/28-37/120=11/840\) | ✓ |

So nothing in the proposal is wrong. The issue is what it is compared against.

## 3. `Y` is free — the LP, and `11/36`

The three binding costs. For the **table side**, the curvature condition at degree 2 is
\(hNK^3/X^4\le1\), i.e. \(\eta+1+3k\le4x\) for \(X=N^x,K=N^k\); the query count is
\(\eta+x-k\), which after eliminating \(k\) is \((4\eta-x+1)/3\) — *decreasing* in \(x\). So
the worst columns are the **smallest** tabled ones, and with \(x_0\) the smallest tabled
column (direct below it, §7) the table exponent is minimized at \(x_0=\theta\), giving
\[
\theta\ \ge\ \eta+\tfrac14 .
\]
The **widest** position band is \(h\asymp H\), of width \(RY/H\), so the band enumeration is
\(\theta\ge y-\eta\) (this is `eCorr` with \(L=Y/H\), i.e. \(\lambda=y-\eta\)). The
**low-side forest** is unchanged: \(\theta\ge2/3-y\) (`Exponents.eLow`). Then
\[
2\theta\ \ge\ \tfrac14+y,\qquad y\ \ge\ \tfrac23-\theta
\ \Longrightarrow\ 3\theta\ \ge\ \tfrac23+\tfrac14=\tfrac{11}{12}
\ \Longrightarrow\ \boxed{\theta\ \ge\ \tfrac{11}{36}}
\]
attained at \(y=2\theta-1/4=13/36\), \(\eta=\theta-1/4=1/18\), \(\lambda=y-\eta=11/36\).
Verified by brute-force grid search over \(\tfrac{1}{2520}\mathbb Z\) (`/tmp/lp.py` logic
reproduced in the commit message): optimum `11/36` at exactly `(13/36, 1/18)`.

Checks: \(\eta=1/18=0.0556<1/12\) ✓ (cubic remainder still valid, with room);
`eCubic` \(=3y-\lambda-1/2=5/18=0.2778<11/36\) ✓ (not binding).

| | exponent | |
|---|---|---|
| Li | `9/28` | `0.321429` |
| proposal as written | `37/120` | `0.308333` |
| **proposal re-optimized** | **`11/36`** | **`0.305556`** |
| repo target | `3/10` | `0.300000` |

Gain over Li: `1/63` rather than `11/840`.

## 4. Why it is still a regression: `eBase` beats `eTable`

`Exponents.eBase = (3/4)(1-2λ)` is the existing low-frequency evaluator (the degree-6 block
plan, `BlockPlan.lean`). Against \(eTable=1/4+y-\lambda\):
\[
eBase\le eTable\iff \tfrac34-\tfrac32\lambda\le\tfrac14+y-\lambda
\iff y\ \ge\ \tfrac12-\tfrac\lambda2 .
\]
At the repo optimum \((3/10,11/30)\): need \(y\ge7/20=0.35\), have \(0.3667\) ✓ —
`eBase = 3/10` against `eTable = 19/60 = 0.3167`.
At the proposal's optimum \((11/36,13/36)\): need \(y\ge25/72=0.3472\), have \(0.3611\) ✓ —
`eBase = 7/24 = 0.2917` against `eTable = 11/36 = 0.3056`.

So in both places the existing evaluator is strictly cheaper, and swapping it out costs
`11/36 - 3/10 = 1/180`. Keeping both and taking the min at each \((\lambda,y)\) leaves the
optimum at `3/10`.

## 5. What the proposal is actually for

The exponent comparison above is not the whole story, because the two `3/10` ingredients are
not equally safe.

* `ideal_block_ge` (proved): even with **free** degree-`d` block evaluation, curvature forces
  \(\theta\ge(d+3)/(4d+6)\). `low_degree_misses` (proved): \(d\le5\) cannot reach `3/10`.
  `degree_six`: \(d=6\) is exactly `3/10`.
* So `eBase = M^{3/4}` is only available at degree 6, and `BlockPlan.lean`'s cost bound holds
  *under the named hypothesis* `FastBlocks` — "degree-6 blocks evaluable in polylog" — which
  is an unproved primitive, and the most load-bearing one in the whole architecture.
* The proposal runs at **degree 2**. Fast evaluation of incomplete quadratic exponential sums
  \(\sum_{t<K}e(q_1t+q_2t^2)\) to polylog cost is known rigorous technology (the recursive
  reciprocity / Gauss-sum method behind Hiary-type zeta algorithms), not a primitive we have
  to assume. Note that with such an evaluator the **table is not needed at all**: each block
  is evaluated directly in polylog, giving the same \(HN^{1/4}\) query count with no table
  construction, no FFT precision budget, and no key-collision accounting — which deletes most
  of the proposal's own §6.1 risk list.

So the honest framing is a **rigor/exponent trade**, and it is a good one:

> `11/36 = 0.30556` resting on degree-2 blocks, versus `3/10` resting on `FastBlocks` at
> degree 6.

`11/36` would be the first sub-`9/28` figure in this program not conditional on fast
high-degree block evaluation. That is a falsifiable, self-contained milestone.

The amplitude is already handled. `ReciprocalMomentTable.lean` carries the linear amplitude
inside the object from the start — `reciprocalIntegerBlockSum h N B K = Σ_{k<K} (B+k)·e(hN/(B+k))`
— and `reciprocalIntegerBlockSum_eq_factored` splits it **exactly** into
(constant phase) × (residual envelope) × (quadratic table phase), with no approximation. The
envelope then absorbs both the amplitude and the residual phase and is Taylor-approximated to
degree `D`, and `directMomentBlock_eq_tableMomentBlock` turns any degree-`D` polynomial
amplitude into a linear combination of `D+1` precomputed moments. So the primitive needed is
not "quadratic sum plus its `q₁`-derivative" but the moment family
`quadraticMoment K r q₁ q₂ = Σ_{k<K} (k/K)^r e(…)` for `r ≤ D`, which is strictly more
general and already defined. `D` is polylog (driven by envelope accuracy, not by the
amplitude), so the table carries a polylog factor per key, not a new exponent.

## 6. The two proved barriers do not apply

* `ideal_block_ge` is stated for the balanced-region phase (\(\sqrt N X^{-d/2}K^{d+1}\le1\), the \(e(2\sqrt{Nr})\) curvature). The column phase here is \(hN/a\), whose degree-\((d+1)\) block coefficient is \(hNK^{d+1}/X^{d+2}\) — a different constraint. Running the same elimination for the column phase gives \(\theta\ge\eta+1/4\), not \((d+3)/(4d+6)\). At \(d=2\) the balanced-region bound would have been \(5/14=0.357\); the column phase is genuinely more forgiving.
* `full_key_table_ge` assumes \(K\cdot K^2\cdot K^3\) entries. The proposed table is
  \(K\cdot\min(K^2,\lfloor H\sqrt N/X+1/2\rfloor+1)\), which uses the actual rounded-key range and is strictly sub-full-key. Once \(H\sqrt N/X\ge3/2\), the endpoint allowance is absorbed into an absolute factor, giving \(O(HN^{1/4})\) cells under \(K\ll XN^{-1/4}\). Thus the \(6/19\) barrier is not engaged by this table.

Worth recording because both were natural places for this to die, and it doesn't.

## 7. The small-column end closes exactly

The quadratic approximation is invalid for small \(X\): validity needs \(X\gtrsim HN^{1/4}\).
Below that, \(\sum_{h}\cos(2\pi hN/a)/h^2\) **is** \(\pi^2B_2(\{N/a\})\) up to the constant
(`FourierB2`), computable in polylog from \(N\bmod a\). So columns \(a\le X_0\) are summed
directly at cost \(X_0\).

At the optimum \(HN^{1/4}=N^{1/18+1/4}=N^{11/36}=N^\theta\). The direct block costs exactly
\(\theta\) and the table's validity threshold sits exactly at \(\theta\). Not a gap — the two
ends meet, which is also why \(x_0=\theta\) was the right choice in §3.

## 8. What is already formalized

| proposal step | repo status |
|---|---|
| frequency-first form of \(E(N)\) | `OscRegroup.oscTrunc_regroup` — green |
| \(B_2\) Fourier expansion | `FourierB2` — proved |
| position-space band = divisor window | **`CorrWindow`**: `Corr = Σ_{|N−m|<L} d_{Y,X}(m) E(N−m)`, `#window ≤ 2L+1` — proved |
| defect vanishing off the window, `0 ≤ E ≤ L` | `SmoothDefect` — proved |
| per-value accuracy → ledger field | `CorrQuadrature.hCorr` — proved |
| counted-call cost accounting | `CostPlan.CountedPlan`, `Costs.costBound_of_le` — proved |
| exponent bookkeeping | `Exponents`, `BalancedExponents` — proved |
| exact reciprocal block factorization | `ReciprocalMomentTable.reciprocalIntegerBlockSum_eq_factored` — proved, no approximation |
| exact table reuse, degree-`D` amplitude | `ReciprocalMomentTable.directMomentBlock_eq_tableMomentBlock` — proved, finite algebra only |
| key periodicity `q₁ mod K`, `q₂ mod K²` | `quadraticMoment_add_linear_period`, `_add_quadratic_period` — proved |
| residual degree bounds, geometric truncation | `reciprocalWeightedEnvelopeTaylorPolynomial_natDegree_le`, `abs_reciprocalPhaseResidual_sub_geometricTruncation_le` — proved |

### The sharpest remaining gap on the table side

Periodicity proves that reusing keys \((q_1\bmod K,q_2\bmod K^2)\) is valid. It does not count how many quadratic keys actually occur. That count is isolated in `ReciprocalKeyCount.lean`.

For a finite set of harmonic/block-start pairs \((h,B)\) with \(h\le H\) and \(B\ge X>0\), define
\[
q_2(h,B)=\left\lfloor \frac{hNK^2}{B^3}+\frac12\right\rfloor.
\]
The Lean module now states the half-unit rounding estimate and the exact raw-key count
\[
\#\{q_2(h,B)\}\le
\left\lfloor\frac{HNK^2}{X^3}+\frac12\right\rfloor+1.
\]
Reduction modulo \(K^2\) only decreases the count. Under the block-length inequality
\(NK^2\le X^2\sqrt N\), this becomes
\[
\#\{q_2\bmod K^2\}\le
\min\left(K^2,\left\lfloor\frac{H\sqrt N}{X}+\frac12\right\rfloor+1\right).
\]
When \(H\sqrt N/X\ge3/2\), the endpoint term is absorbed and the count is
\(O(H\sqrt N/X)\). Multiplying by the \(K\) possible \(q_1\bmod K\) values and using
\(K\ll XN^{-1/4}\) gives \(O(HN^{1/4})\) table cells.

The user has now reported both `ReciprocalKeyCount.lean` and
`ReciprocalBlockParameters.lean` green. The block-parameter module defines
\[
R_N=\sqrt{\sqrt N},\qquad K_X=\lfloor X/R_N\rfloor,
\qquad H_N=\lfloor N^{1/18}\rfloor+1.
\]
It proves both sides of the floor estimate once \(X\ge2R_N\), in particular
\[
K_X\le X/R_N,\qquad NK_X^2\le X^2\sqrt N,
\]
and includes the final partial block in the query budget:
\[
H_N(X/K_X+1)\le3H_NR_N.
\]
Combining the key count with \(K_X\le X/R_N\) gives at most \(2H_NR_N\) table
cells. The cutoff satisfies \(N^{1/18}\le H_N\le2N^{1/18}\) for \(N\ge1\),
so both table cells and complete block-query budget are \(O(N^{11/36})\).

The module also packages the balanced-shell endpoint: if \(X\ge H_N R_N\),
then \(H_N\ge2\) implies \(X\ge2R_N\), so the block-query estimate includes its
final partial block. The combined theorem `reciprocalBalancedShell_bounds`
returns table cells \(\le4N^{11/36}\) and complete block queries
\(\le6N^{11/36}\) on the same shell, assuming \(H_NR_N\le X\le N^{13/36}\)
and the finite-pair range. The user has confirmed this module builds green.

The user has now reported \`ReciprocalEnvelopeApproximation.lean\` green.
A companion module, \`ReciprocalEnvelopeParameters.lean\`, is now written and
awaits its first local build. It defines the signed linear key as the negative
of the natural-floor nearest integer to the positive linear-coefficient
magnitude. Thus both rounded coefficients use the same \`floor(x+1/2)\`
convention.

Its theorem \`reciprocalBalancedEnvelopeParameterBounds\` takes the actual
floor block length \(K_X\), the harmonic cutoff \(H_N\), a shell start
\(H_NR_N\le X\), a block start \(X\le B\), and \(h\le H_N\). It derives
\[
0\le\lambda=K_X/B\le1,\qquad
|\beta|=\left|hNK_X^3/B^4\right|\le1,
\]
and both linear and quadratic coefficient-rounding errors \(\le1/2\).
The beta estimate is based on the exact identity \(R_N^4=N\) and the
cancellation \(H_NN(B/R_N)^3=(H_NR_N)B^3\); it is not an assumption that
the cubic coefficient tends to zero.

The per-band position-window identity is already the same divisor-window structure formalized
in `CorrWindow.lean`, with \(L\) replaced by \(Ra/T\). The dyadic refinement does not reduce
the cost below the widest band (\(=L\)), so it buys no new exponent. It may replace a bounded-tail
estimate by an exact band decomposition on the accuracy side, but that still requires the
per-band Poisson/Gevrey identity, summation of tails, and treatment of the common central integer
\(m=N\). It does not by itself discharge `DualTail` or `SmoothSBox`.

The exponent lemmas `column_block_ge` and `dyadic_band_ge` have been added to `Exponents.lean`;
the user has reported that module green.

## 9. Verdict

Claude's assessment is right: the re-optimized quadratic-table route has exponent
\[
\theta=\frac{11}{36}\approx0.30556,
\]
not \(37/120\), and it does not beat the repository's conditional \(3/10\) route. At both
operating points the existing degree-six base evaluator has the lower exponent. The
quadratic-table route is instead a rigor/exponent trade: it aims for a sub-\(9/28\) result
without assuming the unproved degree-six `FastBlocks` primitive.

That is a worthwhile target, but the \(11/36\) figure is not yet an algorithmic theorem.
It still depends on the uniform residual-envelope approximation, the high-frequency
Poisson/Gevrey position-band evaluator, the expected \(N^{o(1)}\) factorization cost, and
the complete error ledger.

Recommended order from here:

1. Build \`ReciprocalEnvelopeParameters.lean\`; the key-count, block-parameter,
   and envelope-approximation modules are user-reported green.
2. Once the parameter module is green, combine its actual rounded keys and
   floor-defined block with \`reciprocalResidualModel_weightedTaylor_error\`
   in one shell-level approximation theorem. Keep the geometric error and
   factorial Taylor tail separate.
3. Choose a fixed \(J\) for the desired geometric power saving using
   \(K_X/B\ll N^{-1/4}\), and prove a factorial-tail lemma with
   \(M=O(\log N)\) (or a slightly larger fixed multiple) uniformly for the
   \(J+2\) residual bound.
4. Formalize the per-band Poisson/Gevrey identity, sum the position-band lengths, and combine
   the central term \(m=N\) across all sufficiently high-frequency bands only once.
5. Close the accuracy/cost ledger, including the divisor/factorization model and all endpoint
   terms.

A direct polylog evaluator for every weighted moment \(quadraticMoment\;K\;r\;q_1\;q_2\)
would remove the table and its key-count/FFT-precision obligations. But that is a separate
route: the full moment family for \(r\le D\), not just the unweighted \(r=0\) sum, needs a
certified evaluator.
