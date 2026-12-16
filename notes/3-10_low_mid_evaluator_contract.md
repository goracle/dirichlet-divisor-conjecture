# Low and middle modes: what the external evaluators must deliver (2026-12-16)

Scope: the **only** remaining external inputs for the low and middle bands of
`3-10_roadmap.md`. Everything else in those bands (Taylor error, block/call counts,
coefficient mass `Cc`, precision ledger) is in source. See `FrequencyLocalized/README.md`
items 3 and 4. This note compares the contract the Lean ledgers consume with what Hiary's
two papers state, and records every mismatch found.

**Reading status.** I read the abstracts and theorem statements of both papers through
stored ar5iv/arXiv copies. The fetched text was truncated partway through Theorem 2.2 of the
cubic paper, and I did **not** read either proof or the construction of the precomputation
table. Anything below marked *(check)* depends on that unread material.

## 1. The contract the ledgers consume

`MomentOracle` / `LowModeMomentBlock` / `CubicShellMomentBlock` need, for the full block
(`s = K`; the weighted ledgers `*_oracle_weighted_error_le` use only `s = cubicBlockLength`),

  `μ_m = ∑_{k<K} (k/K)^m e(q₁k/K + q₂k²/K² + q₃k³/K³)`, `0 ≤ m ≤ D`,

to accuracy `ε ≤ 1/(N · Cc · 6(⌊log₂Y⌋+1) · N^{7/30})` with `Cc = 2Y·exp(2π(Lam+2))`,
so `log(1/ε) = O(L + log N)` (`Lam = L` low, `Lam = 1/2` middle). Keys are integers:

| | band | `D+1` | `q₃` |
|---|---|---|---|
| low | `1 ≤ h ≤ L=(log N)^C` | `672L + 24log₂N + 6734` | `0` (cubic is absorbed in the Taylor residual) |
| mid | `L < h ≤ 2H` | `24log₂N + 7694` | `cubicShellKey3`, with `|q₃| ≤ 2K` (`cubic_Q3_le`) |

Sign pattern from `CubicBlockLedger`: `q₁ ≤ 0`, `q₂ ≥ 0`, `q₃ ≤ 0`.
The cost required is polylog(N) per query.

## 2. What the papers state

Notation as in the papers: `F(K,j;a,b) = K^{-j} ∑_{k=0}^{K} k^j e(ak + bk²)`,
`H(K,j;a,b,c) = K^{-j} ∑_{k=0}^{K} k^j e(ak + bk² + ck³)`, `ν = (j+1) log(K/ε')`.

* **Quadratic** (theta paper, Thm 1.1 = Thm 2.1 of the zeta paper; arXiv 0711.5002, 0711.5005).
  `K ≥ 1`, `j ≥ 0` integers, `a, b ∈ [0,1)` real, `0 < ε' < e⁻¹`. Output within `±A ν^κ ε'`
  using `≤ A ν^κ` arithmetic operations on numbers of `≤ Aν²` bits. **No precomputation.**
  Operations counted: `+`, `×`, logarithm of a positive number, complex exponential.
  Constants `A, κ` are absolute but not determined (author: `κ` "probably around 3").
* **Cubic** (zeta paper, Thm 2.2; arXiv 0711.5005). Any `μ ≤ 1`, `K ≥ 1`, `j ≥ 0`,
  `ε' < e⁻¹`, `a, b ∈ [0,1)`, `c ∈ [0, K^{μ-3}]`. Same accuracy and operation form, plus a
  **precomputation** of `≤ A ν^κ K^{4μ}` operations and `K^{4μ}` storage. The paper says
  `μ ≤ 1` is needed so that Euler–Maclaurin in its first phase needs few correction terms.

## 3. Dictionary and bridge steps

With `a = (q₁ mod K)/K`, `b = (q₂ mod K²)/K²`, `c = q₃/K³`, the repo moment is exactly the
paper's sum up to the items below.

1. **Periodic reduction.** `e(q₁k/K)` is invariant under `q₁ → q₁ + K` and `e(q₂k²/K²)` under
   `q₂ → q₂ + K²`, so `a, b ∈ [0,1)` is free and exact. Already in Lean:
   `cubicBlockPhase_add_linear_period`, `..._quadratic_period`, `..._cubic_period`.
2. **Endpoint.** Papers sum `k = 0..K` (but see R2); repo sums `k = 0..K-1`. Subtract the
   single `k = K` term `e(q₁ + q₂ + q₃)`, exactly computable.
3. **Weights.** `K^{-j}k^j = (k/K)^j`. Identical normalization, no rescaling.
4. **Signs.** The papers need `c ≥ 0`. For `q₃ ≤ 0` use `∑ z = conj ∑ conj z`: negate
   `(a,b,c)` and reduce `-a, -b` mod 1. Exact. (Not yet in Lean.)
5. **Error budget.** To reach accuracy `ε` request `ε' = ε/(A ν^κ)`; then
   `ν = (j+1) log(K/ε')` is `O((D+1)(L + log N))`. Low band: `D ≍ L`, so `ν ≍ L²` polylog.

## 4. Mismatches and risks

* **R1 (real, now reduced to a concrete recombination theorem):** The parent-block estimate is still $|q_3|\le 2K$, while Hiary at $\mu=1$ needs $|c|\le K_i^{-2}$ on a subblock of length $K_i$. Write
  $$
  K_1=\left\lceil K/2\right\rceil=(K+1)/2,\qquad
  K_2=\left\lfloor K/2\right\rfloor=K/2,\qquad K_1+K_2=K.
  $$
  For $K\ge3$, both satisfy $2K_i^2\le K^2$. Source commit de4decf adds cubicHalfLengths_add, cubicHalfLengths_pos, cubicHalfLengths_sq_le, the generalized cubic_Q3_subblock_le_of_sq, and cubic_Q3_half_subblocks_le. The latter turns any parent estimate $hNK^3/B^4\le2K$ into the required $hNK_i^3/B^4\le K_i$ for both the ceil and floor halves. This handles the odd-$K$ endpoint that the older lemma with $K'\le K/2$ did not cover. **The user has since confirmed that de4decf is included in a green full-repository build.**

  The still-missing part is the exact phase/moment recombination. The moment interface is normalized:
  \[
  \mathcal M_m(K;a,b,c)=
    \sum_{0\le k<K}(k/K)^m e(a(k/K)+b(k/K)^2+c(k/K)^3).
  \]
  Put \(\alpha=K_1/K\) and \(\beta=K_2/K\), so \(\alpha+\beta=1\).
  For the left half, the normalized phase keys are
  \[
  (a_1,b_1,c_1)=(\alpha q_1,\alpha^2q_2,\alpha^3q_3).
  \]
  For the right half, define
  \[
  d=\alpha q_1+\alpha^2q_2+\alpha^3q_3,
  \]
  \[
  a_2=\beta(q_1+2\alpha q_2+3\alpha^2q_3),\quad
  b_2=\beta^2(q_2+3\alpha q_3),\quad
  c_2=\beta^3q_3.
  \]
  These are the coefficients in the **normalized** variable \(u=j/K_i\). In particular, the
  factors \(\beta,\beta^2,\beta^3\) on the right half are essential; the earlier
  unnormalized-increment display omitted them and did not match the \(k/K\)-normalized
  cubicPrefixMoment convention.

  The affine phase identity is exactly
  \[
  q_1(\alpha+\beta u)+q_2(\alpha+\beta u)^2
    +q_3(\alpha+\beta u)^3
  = d+a_2u+b_2u^2+c_2u^3.
  \]
  Also
  \[
  ((K_1+j)/K)^m
   =\sum_{i=0}^{m}\binom mi\alpha^{m-i}\beta^i(j/K_2)^i.
  \]
  Thus the exact normalized-moment identity to formalize is
  \[
  \begin{aligned}
  \mathcal M_m(K;q_1,q_2,q_3)
   ={}&\alpha^m\mathcal M_m(K_1;a_1,b_1,c_1)\\
    &+e(d)\sum_{i=0}^{m}\binom mi\alpha^{m-i}\beta^i
       \mathcal M_i(K_2;a_2,b_2,c_2).
  \end{aligned}
  \]
  The coefficient mass of the first term is \(\alpha^m\le1\); the second mass is
  \(\sum_i\binom mi\alpha^{m-i}\beta^i=(\alpha+\beta)^m=1\).
  Therefore two subblock moment families each accurate to \(\epsilon/2\) give parent
  moment accuracy \(\epsilon\). For Taylor degree \(D\), cache the \(D+1\) moments
  on each half once; all parent moments are then recombined from those two vectors using
  \(O(D^2)\) scalar operations.

  The normalized cubic keys satisfy \(c_1=\alpha^3q_3\) and
  \(c_2=\beta^3q_3\). Thus the half-length estimate
  \(2K_i^2\le K^2\), together with \(|q_3|\le2K\), implies
  \(|c_i|\le K_i\), exactly the \(\mu=1\) cubic range. The real-coefficient
  moment interface and the conjugation adapter for the repository's \(q_3\le0\)
  convention are still needed. Source commit de4decf only proves the subblock coefficient
  admissibility; it does not yet prove this identity or the evaluator adapter.
* **R2: summation range inconsistency in the source.** The stated definitions use `k = 0..K`,
  but the displayed lattice in the same section uses `0 ≤ k < K`. Immaterial after step 3.2
  once the intended convention is fixed, but it must be fixed from the paper's proof *(check)*.
* **R3 (budget-critical): precomputation size.** The theorem charges `K^{4μ}`. With the forced
  value `μ = 1` this is `K⁴`, and `K = K_X` reaches `N^{2/15}` at `X = Y`, giving `N^{8/15} ≫ N^{3/10}`.
  The roadmap's `N^{4/15}` assumes `μ` can be chosen from the *actual* `|q₃|` range, i.e.
  `K^μ ≍ max|q₃|`, which is `≈ H = N^{1/15}` at `X = X₀` and decreases like `HN/(R³X)` as `X`
  grows (about 1 at `X = Y`). The statement "any `μ ≤ 1`" allows that choice. What I could not
  verify *(check)*: (a) the table depends only on `(K, μ)` and not on `a, b, c`; (b) `μ`
  can be `≈ 0` for tiny `|q₃|` without hidden `K`-dependence. Tables are per shell `K_X`, so
  only `O(log N)` of them. If (a) fails the cost is `O(#queries)` tables and the balance breaks.
* **R4: prefix sums.** The exact ceil/floor split above needs no ragged prefix: it produces two complete subblocks of lengths $K_1$ and $K_2$. The endpoint convention from R2 still needs checking and exact subtraction for each subblock. No partial-block evaluator is required for this split.
* **R5: cost model.** The papers count real arithmetic with exp/log on `Aν²`-bit numbers.
  Turning that into a deterministic bit-operation count is routine (polylog) but not stated;
  and `A, κ` are undetermined, so only `N^{o(1)}` conclusions are available.
* **R6: input representation.** `a, b` are exact rationals with denominators `K, K²` here;
  the papers treat them as given reals. Perturbing `b` by `δ` changes the sum by up to `K³δ`,
  so `O(log(1/ε) + log K)` bits of `a, b` suffice, within `ν²`. Plausible, but the papers'
  handling of input precision should be confirmed *(check)*.

## 5. Consequences for the roadmap

* Low band: external input is the **quadratic** theorem only (no precomputation, no `μ`
  issue, `q₃ = 0`). Cleanest dependency in the whole architecture.
* Mid band: external input is the cubic theorem **plus** R1 (formalizable) **plus** R3 (needs
  the paper's construction). R3 is the most consequential unchecked claim in this band.
* In Lean, both are now single named `Prop` hypotheses (`QuadMomentSpec`, `CubicMomentSpec`)
  with trivially-satisfiable exact evaluators (non-vacuity). Time cost is recorded here, not in
  the spec.
