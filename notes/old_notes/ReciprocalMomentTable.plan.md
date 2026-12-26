# Reciprocal-frequency/table draft: formalization plan

This accompanies `ReciprocalMomentTable.lean`. The Lean file is an **uncompiled draft**
containing exact algebra only. It deliberately does not claim the complexity theorem.

## What the Lean draft captures

1. `unitPhase_add_int`: exact periodicity of `e(x) = exp(2πix)`.
2. `quadraticBlockPhase_add_linear_period`: the sampled linear coefficient is keyed
   modulo `K`.
3. `quadraticBlockPhase_add_quadratic_period`: the sampled quadratic coefficient is
   keyed modulo `K²`.
4. `directMomentBlock_eq_tableMomentBlock`: any polynomial amplitude of degree `D`
   is evaluated exactly by `D+1` reusable quadratic moments.
5. `reciprocalPhase_quadratic_split` and `reciprocalPhase_rounded_split`: exact
   reciprocal-phase expansion, with the rounding errors and cubic rational remainder
   exposed explicitly.
6. `reciprocalSample_factorization_on_block`: exact separation into a constant phase,
   a reusable quadratic chirp, and a residual envelope.

No `sorry`, `admit`, or axiom is used. The file has **not** been compiled against the
current checkout; do not add it to the root import list until `lake env lean` succeeds.

## Analytic lemma to prove next

For a dyadic column shell `X ≤ B < 2X`, take block length

\[
K = \lfloor X N^{-1/4}\rfloor,
\]

and harmonics `1 ≤ h ≤ H`, with `H = N^{7/120}`. Round

\[
q_1\approx -hNK/B²,\qquad q_2\approx hNK²/B³.
\]

The residual envelope is

\[
W_{B,h}(z)=(B+Kz)\exp\!\left(2πi\left[
  \left(-\frac{hNK}{B²}-q_1\right)z
 +\left(\frac{hNK²}{B³}-q_2\right)z²
 -\frac{hNK³z³}{B³(B+Kz)}\right]\right).
\]

On a fixed Bernstein ellipse around `[0,1]`, `K/B = O(N^{-1/4})` and

\[
\frac{hNK³}{B⁴}\ll \frac{H N^{1/4}}{X}
\le N^{-1/40}
\]

for `X ≥ N^{1/3}`. The rounded linear/quadratic errors are at most `1/2`.
The intended analytic theorem is a uniform bound `‖W_{B,h}‖ ≤ C X` on that ellipse,
which would give a degree `D = O(log N)` polynomial approximation with error
`X N^{-A}` on `[0,1]` for any fixed `A`.

The finite table identity in Lean would then turn each block into `D+1` moment queries.

## Table key count and candidate low-frequency cost

For each shell:

- `q₁ mod K` has at most `K` values;
- `q₂ mod K²` has at most
  `min(K², 1 + H sqrt(N)/X)` values;
- for each `q₂` and moment degree, all `q₁` values are a length-`K` DFT.

Thus the table-build cost, up to polylogarithms, is

\[
K\min(K²,H\sqrt N/X)\le HN^{1/4},
\]

and the block-query count is

\[
H(X/K)\asymp HN^{1/4}.
\]

Summing dyadic shells gives the candidate low-frequency cost

\[
T_{\rm low}=N^{1/4}H\,N^{o(1)}.
\]

At `H=N^{7/120}`, this is `N^{37/120+o(1)}`.

## High-frequency band identity to formalize separately

Take a smooth dyadic partition `χ(h/T)` of the remaining harmonics and put

\[
g(u)=\chi(u)/u².
\]

For each scale `T`, Poisson summation in the harmonic variable gives the exact
periodized kernel identity (Fourier-transform convention to be fixed explicitly)

\[
\sum_{h\in\mathbb Z}T^{-2}g(h/T)e(h\theta)
= T^{-1}\sum_{\ell\in\mathbb Z}
  \widehat g(T(\ell-\theta)).
\]

Putting `θ=N/a` and `m=aℓ` converts the band into

\[
T^{-1}\sum_{m\in\mathbb Z}
\sum_{\substack{A\le a\le Y\\a\mid m}}
 a\,\widehat g\!\left(\frac{T(m-N)}a\right).
\]

For a Gevrey window, `\widehat g` decays stretched-exponentially. The contribution is
therefore localized to

\[
|m-N|\ll Y(\log N)^C/T.
\]
Factoring the integers in this interval and enumerating their divisors has expected
`N^{o(1)}` overhead per integer under the ECM model. The dyadic interval lengths sum to
`Y/H` (plus logarithmic overhead); for `T` much larger than `Y polylog N`, only the
central integer `m=N` remains, and its contribution must be combined across scales
rather than re-factored.

This Poisson/Gevrey identity, its summed tail, and the divisor-evaluation complexity are
**not yet formalized**.

## Candidate balance (not a theorem)

With `Y=N^{11/30}` and `H=N^{7/120}`:

\[
T_{\rm low}=N^{1/4}H=N^{37/120},\qquad
T_{\rm high}=Y/H=N^{37/120}.
\]

Hence the proposed hybrid cost is `N^{37/120+o(1)} ≈ N^{0.30833}`, below `9/28`
but above `3/10`. It depends on both analytic evaluators, the Gevrey localization,
expected subpolynomial factorization, and certified error accumulation. It is not yet an
algorithmic result.
