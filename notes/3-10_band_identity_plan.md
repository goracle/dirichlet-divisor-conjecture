# Per-band identity for the harmonics above the table cutoff: precise statements and plan

Status: **plan only, nothing here is proved.** Written after reading `ColumnPoisson`,
`PoissonInterval`, `DualTail`, `SmoothSBox`, `CorrWindow`, `SmoothDefect`, `Gevrey`, `FsDecay`.
Notation: `x = N/a` for column `a`; `n` is the harmonic; `e(u) = exp(2πiu)`.

## 0. What the band part has to do, in plain words

For one column `a`, the full harmonic sum is `Σ_{n≥1} n⁻² cos(2π n x)`, which equals a
quadratic polynomial in `{x}` (the `B₂` function). The table handles `n ≤ H`. The rest,
`n > H`, is *not* smooth in `x`: it is a sharp bump at the points where `x` is an integer,
i.e. where `a` divides `N`, and it is nearly flat elsewhere. A band of frequencies
`n ≈ T` sees that bump at width `1/T` in `x`, which is width `a/T` in the position `N − ab`.
That is why only integers `m = ab` within about `a/T` of `N` matter, and why the cost of the band
is about `Y/T`.

## 1. Two corrections to the picture so far

**1a. Sharp bands are the wrong object for the identity.** `ReciprocalFrequencyBands.lean`
splits `(H, M]` with sharp edges. That is fine for counting, but a sharp frequency cutoff has a
kernel that decays only like `1/|y|`, so the "only nearby `m` matter" claim fails. The identity
needs *smooth* cutoffs `φ_j(n)` (Gevrey, so the kernel decays like `exp(-c√·)`), with
`Σ_j φ_j = 1` on the range being split. The sharp decomposition can stay as the cost bookkeeping
(widths `Y/(H 2^j)`).

**1b. The table range needs a smooth edge too.** If the high part uses smooth cutoffs, the
low part must be `Σ_n ψ(n) n⁻² cos(2π n x)` with `ψ = 1` on `n ≤ H/2` and `ψ = 0` on `n ≥ H`,
`0 ≤ ψ ≤ 1`. The table then covers `n ≤ H` with weights `ψ(n)/n² ≤ 1/n²`. The accuracy ledger
`reciprocalDyadicFamily_weighted_error_le_inv` already uses an upper bound `1/h²` for every `h ≤ H_N`,
so it still applies, provided the weight is only used through `0 ≤ weight ≤ 1/h²`. (Its statement
would need a version with a general weight `ω h` and `0 ≤ ω h ≤ 1/h²`; the proof is the same.)

## 2. The identity (B1): Poisson summation in the harmonic `n`

Let `w : ℝ → ℝ` be `C²` with `w = 0` outside `[m, M]` (integers, `m ≥ 1`). Put
`W(y) = ∫ w(t) cos(2π t y) dt`. Then, for every real `x`,

  `Σ_{n=m+1}^{M} w(n) cos(2π n x) = Σ_{k∈ℤ} W(x + k)`  (the `k`-series converges).

This is a direct corollary of the repo's `poisson_of_contDiffOn`, applied to
`g(t) = w(t) cos(2π t x)`:
the boundary terms `g(M), g(m)` vanish because `w` does, and
`2 cos(2π k t) cos(2π t x) = cos(2π t (x+k)) + cos(2π t (x−k))`, with `W` even.
No Schwartz-space machinery from Mathlib is needed.

Instance: `w_T(t) = φ(t/T) t⁻²`, so `W_T(y) = T⁻¹ κ(T y)` with `κ(ξ) = ∫ φ(v) v⁻² cos(2π ξ v) dv`.

## 3. Kernel decay (B2)

Claim: `|κ(ξ)| ≤ C exp(−2√|ξ|)` for a constant `C`, where `φ` is a Gevrey bump supported on a
compact interval inside `(0, ∞)`.

What exists: `FsDecay.Fs_norm_le_exp` proves `‖Fs s δ ξ‖ ≤ 2^16 exp(−2√|ξ|)` for
`Fs s δ ξ = ∫_{-1}^{1} η(t)(1+δt)^s e(ξt) dt`, with **`0 ≤ s ≤ 3/2` and `0 ≤ δ ≤ 1/2`**.

Writing `φ(v) = η((v−c)/d)` (support `[c−d, c+d]`), `v⁻² = c⁻²(1+δτ)⁻²` with `δ = d/c`, and
`cos(2πξv) = Re(e(ξc) e(ξdτ))`, one gets `κ(ξ) = const · Re(e(ξc) · Fs(−2, δ, ξd))`. So two things must
be changed:

* **exponent `s = −2`** is outside `0 ≤ s ≤ 3/2`. The proofs of `Gc_sphere_bound`, `hk_bound`,
  `hk_const_bound` and `Fs_norm_le_poly` use `hs0 : 0 ≤ s` to bound `|(1+δz)^s|`; for negative `s`
  the bound is `2^{|s|}` instead of `(3/2)^s`. The task is to generalize the hypothesis to
  `−2 ≤ s ≤ 3/2` (constants change, shape does not).
* **`δ ≤ 1/2`** forces `d/c ≤ 1/2`. With support `[2/3, 2]` (`c = 4/3`, `d = 2/3`) this is `δ = 1/2`
  exactly, so bands overlap with ratio 3 rather than 2 (fine for a partition of unity, see §4).
  A bump on `[1/2, 2]` would have `δ = 3/5` and is not covered.

## 4. Partition of unity (B3)

Need Gevrey `φ_j(n) = Φ(n/(H 2^j))` for `j ≥ 1` with `Σ_{j≥1} Φ(v/2^j) = 1 − ψ̃(v)` where `ψ̃` is the
low cutoff of §1b. Easiest route inside the repo: take `Θ(v) = ∫_{−∞}^{v} (normalized η-bump)`, a smooth
step, and `Φ(v) = Θ(v/a₀) − Θ(v/b₀)`-type differences, which telescope. The kernel decay then follows
from §3 applied to the derivative-of-step bump (integration by parts moves one power of `ξ`).
Alternative: unnormalized overlapping bumps `χ_j` plus division by `Σ_j χ_j`, which is smooth but
loses the clean scaling `W_T(y) = T⁻¹κ(Ty)` (the normalization is a *periodic-in-log* function). The
telescoping form keeps exact scaling; recommended.

## 5. Position-space form (B4)

For column `a ≥ 1` and `x = N/a`:

  `a Σ_n w_T(n) cos(2π n N/a) = Σ_{b∈ℤ} (a/T) κ(T (N − ab)/a)`.

So the band-`j` oscillatory contribution is a sum over **integers `m = ab`** of
`(a/T) κ(T(N−m)/a)`, which is the same shape as `CorrWindow.corrSum_eq_window`
(`Σ_{m∈window} d_{Y,X}(m) · E(N−m)`), with the kernel `E` replaced by `(a/T)κ(T(N−m)/a)` and the
divisor weight now restricted to `a ≤ Y`.

Window and tail: since `|κ(ξ)| ≤ C e^{−2√|ξ|}`, a pair `(a,b)` with
`|N − ab| ≥ L_T := Y (c' ln N)² / (4T)` contributes at most `C (a/T) N^{−c'}`. Summing the tail over `b`
uses that the points `N − ab` are spaced by `a`, giving a geometric-type bound
(to be proved: `Σ_{b : |N−ab| ≥ L} e^{−2√(T|N−ab|/a)} ≤ poly(N) e^{−2√(TL/a)}`).

Counting: the surviving integers `m` lie in a window of at most `2 L_T + 1` integers
(`CorrWindow.card_window_le`), and `Σ_j L_{T_j} ≤ (Y (c' ln N)²/4)·Σ_j 1/(H 2^j) ≤ Y (c' ln N)²/(2H)`
by `geometric_band_width_le`. This is the `Y/H · polylog` cost in §3 of the main note.

## 6. The central mode `m = N` (B5)

Pairs with `ab = N` have `x = N/a ∈ ℤ`. For those, every `cos(2π n x) = 1`, so the full harmonic sum
is `Σ_n n⁻²` and the high part is the closed form `Σ_{n>H} ψ̄(n)/n²` (a tail of `ζ(2)` with the
cutoff weight). So the central mode should be handled **once, exactly, outside the bands**, using
`FourierB2` / the `B₂(0)` value, rather than as the `κ(0)` terms of every band. Expected, not yet
checked: that this matches the `m = N` term of `corrSum_eq_window` with `E(0)` and with the divisor
count `d_{Y,X}(N)`.

## 7. Proposed order of work

1. `Fs` decay for `−2 ≤ s ≤ 3/2` (§3). Pure real analysis, in `FsDecay`/`Gevrey` style.
   Smallest, most mechanical, unblocks everything.
2. (B1) as a stand-alone lemma from `poisson_of_contDiffOn` (§2). Small.
3. Smooth cutoffs `ψ`, `φ_j` and their partition identity (§4).
4. (B4): the position-space identity for one band, then the tail bound.
5. Combine with `corrSum_eq_window` / `card_window_le` and the cost sum.
6. Central mode (§6), then the generalized-weight version of the table ledger (§1b).

Risks to flag now: (i) §3's `δ ≤ 1/2` and `s ≥ 0` hypotheses are real, not cosmetic; (ii) the claim in the
main note that the band cost is "(Y/T)·N^{o(1)}" hides a `(ln N)²` from the `exp(−2√·)` decay
(Gevrey order 2); that is `N^{o(1)}`, so it does not change 11/36, but it should be stated as such;
(iii) §1a means the sharp band module is bookkeeping only, not part of the identity.
