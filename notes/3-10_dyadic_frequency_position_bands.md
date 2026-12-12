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
| table size \(K\min(K^2,H\sqrt N/X)\le HN^{1/4}\) | ✓ |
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

* `ideal_block_ge` is stated for the balanced-region phase (`hcurv` is
  \(\sqrt N X^{-d/2}K^{d+1}\le1\), the \(e(2\sqrt{Nr})\) curvature). The column phase here is
  \(hN/a\), whose degree-\((d+1)\) block coefficient is \(hNK^{d+1}/X^{d+2}\) — a different
  constraint. Running the same elimination for the column phase is what §3 does, and it gives
  \(\theta\ge\eta+1/4\), not \((d+3)/(4d+6)\). At \(d=2\) the balanced-region bound would have
  been \(5/14=0.357\); the column phase is genuinely more forgiving.
* `full_key_table_ge` assumes \(K\cdot K^2\cdot K^3\) entries. The proposal's table is
  \(K\cdot\min(K^2,H\sqrt N/X)\), which uses the small *range* of \(q_2\) and is strictly
  sub-full-key — that is the whole reason the size is \(HN^{1/4}\). So the `6/19` barrier is
  not engaged.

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

The periodicity lemmas prove reuse is *valid* with keys `(q₁ mod K, q₂ mod K²)`, which is the
**full-key** count `K·K² = N^{3k}`. What keeps the table at `HN^{1/4}` is a different fact:
only \(O(H\sqrt N/X)\) distinct rounded values of \(q_2\) ever *occur*, because \(q_2=hNK^2/B^3\) lies in \([0,HNK^2/X^3+1/2]\). The exact finite count is \(\lfloor HNK^2/X^3+1/2\rfloor+1\); reducing modulo \(K^2\) can only shrink it. The additive endpoint matters for a theorem and is absorbed only once \(H\sqrt N/X\ge3/2\). This is the occurring-key count, not a periodicity.
(§2, row 3). That is a counting statement about the occurring key set, not a periodicity, and
it is not yet formalized anywhere.

It is also the statement that decides whether `full_key_table_ge` bites. With full keys the
constraint `3k ≤ θ` enters and the `6/19`-style argument applies; with the range bound it does
not. So this is the load-bearing combinatorial lemma of the whole table side, and it should be
stated before more analytic work goes in:

```
-- occurring-key count, the reason the table is sub-full-key
theorem reciprocalQuadraticResidueSet_card_le_sqrt_range
    (pairs : Finset (ℕ × ℕ)) (H N K X : ℕ) : ...
    (reciprocalQuadraticResidueSet pairs N K).card
      ≤ min (K ^ 2) (⌊H * sqrt(N) / X + 1/2⌋₊ + 1)

Note the third row: **§2 of the proposal is already `CorrWindow.lean`**, with \(L\) replaced
by \(Ra/T\) per band. The dyadic refinement in §3 does not reduce the cost below the widest
band (\(=L\)), so §3 buys no exponent — but it does replace a *bounded* tail by an *exact*
band decomposition, which would discharge `DualTail`/`SmoothSBox` truncation error instead of
estimating it. That is a real contribution on the accuracy side, in the ledger rather than in
the cost model.

Two genuinely new Lean items would be needed, and they are small and independent:

```
-- (i) the column-phase analogue of ideal_block_ge, which is the §3 LP
theorem column_block_ge (eta x k theta : ℝ)
    (hcurv : eta + 1 + 3 * k ≤ 4 * x)
    (hblock : eta + x - k ≤ theta)
    (hdirect : x ≤ theta) :
    eta + 1 / 4 ≤ theta

-- (ii) the three-constraint optimum
theorem dyadic_band_ge (eta y theta : ℝ)
    (htable : eta + 1 / 4 ≤ theta) (hband : y - eta ≤ theta)
    (hlow : 2 / 3 - y ≤ theta) :
    11 / 36 ≤ theta
```

Both are `linarith`-level, in the style of `Exponents.lean`, and worth having on the shelf
before any analytic work: they pin the target and make the claim falsifiable.

## 9. Verdict

Correct, coherent, aimed at the right object, and **not** an exponent improvement on the
repo's own `3/10` — it is `11/36`, which is `1/180` worse. Its value is that it reaches
`0.30556` without `FastBlocks`, on degree-2 blocks whose fast evaluation is known rather than
assumed.

Recommended order, if pursued:
1. the two `linarith` lemmas above (cheap, pins the claim at `11/36` and makes it falsifiable);
2. `ReciprocalKeyCount.lean` now states the occurring-key count with the exact rounding allowance and square-root range reduction. Once this module builds, instantiate its block-length hypothesis from the chosen floor block length, then use the factor-two range bound to recover the \(HN^{1/4}\) table size. This is the combinatorial condition that keeps `full_key_table_ge`'s `6/19` out of the way;
   full-key table, and therefore what keeps `full_key_table_ge`'s `6/19` out of the way. It is
   combinatorics, not analysis, and it is the cheapest thing that could still kill the scheme;
3. the uniform polynomial approximation of the residual envelope — the one real analysis
   obligation, and the one `ReciprocalMomentTable.lean`'s docstring already names as "the next
   real-analysis obligation". Everything above it in that file is exact;
4. the per-band `CorrWindow` instantiation with Gevrey decay, where the exact (tail-free)
   decomposition gets cashed in on the ledger side.

One note on §6.1 of the proposal: if a per-block polylog evaluator for
`quadraticMoment K r q₁ q₂` is available, the table disappears and with it the key accounting
and FFT-precision budget. That is the cheaper road, and it makes step 2 unnecessary — but it
needs the moment family for all `r ≤ D`, not just `r = 0`, so it is a real (if
literature-adjacent) obligation rather than a free win. Worth deciding between the two roads
before building more of either.
