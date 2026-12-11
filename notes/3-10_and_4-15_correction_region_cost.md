# The correction region at both scales: exact cost, a circularity barrier, and mediant localisation

**Status.** Everything in §1 was checked line by line against the current `main`
(`f04777a`). §2 is a cost analysis with one exact identity doing the real work; the
conclusion there is negative and, I believe, decisive. §3 contains one new theorem with a
two-line proof, one refuted hypothesis (with the brute-force witness), and one numerically
sharp law that sits on top of an estimate already in
[4-15_paired_rectangle_spine_drift.md](4-15_paired_rectangle_spine_drift.md). Numerics were
run against a faithful Python transcription of `Sladkey/Recursion.lean` whose branch
partition was validated against brute force. **No Lean was written and no build was run.**

---

## 0. Summary of findings

1. **The `3/10` window correction cannot be made cheaper by any local or geometric
   method, for a structural reason.** `SmoothDefect.lean` already proves
   `Corr = S − R_Y` exactly. So an evaluator for `Corr` of cost `T` is an evaluator for
   the whole target of cost `T + T_low + T_dual`. "Cheaper correction" is not a
   sub-problem of the architecture; it is the architecture's output. §2.1.

2. **The exponent LP does say a sublinear correction evaluator would pay off, and says
   exactly how much.** If the correction costs `L^κ` then the optimal balance gives
   `θ*(κ) = 3κ/(8κ + 2)` for `κ ≤ 1`, so `κ = 8/13` would give `4/15` with
   `L = N^{13/30}`, `Y = N^{2/5}`, `Q = N^{1/5}`, `M = N^{2/15}` — and the high-side table
   would then have *slack*. This is a genuinely different route to `4/15` from the one in
   `3-10_conditional_case.md` §8. Finding 1 is what makes it circular rather than easier.
   §2.4.

3. **The hybrid cutoff merely reproduces `N^{3/10+o(1)}`**, and quotient grouping is
   strictly the wrong tool for `a ≤ Y < √N`. Explicit costs and a verdict table in §2.3.

4. **A clean simplification of what divisor data the correction actually needs**: only the
   primes `≤ Y` matter; the large cofactor never has to be split, and no primality test is
   needed. §2.2. This gives the natural deterministic substitute (a segmented sieve), and
   that substitute pins the architecture at **exactly `1/3`**, no better. §2.5. So the
   randomized factorization is not a convenience — it is what makes sub-`1/3` possible
   here.

5. **The branch-partition overlay proposed as the "main new direction" does not work as
   stated, and I have the witness.** The unfiltered cover cone of the lower endpoint does
   not contain the band, so the hoped-for nine cross-cells are not a disjoint cover of the
   correction region; the missing cells are not thin. §3.2.

6. **A replacement that does work, with a two-line proof.** Let `(a₃,b₃)` be the mediant
   and `r = a₃x + b₃y` the mediant functional. Then AM–GM gives the *integer* inequality
   `4·D·(xy) ≤ r²` with `D = a₃b₃`, so the band `n₀ < xy ≤ n₁` lies above
   `r = 2√(D n₀)`, while the branch polygon lies below `r = max(u₄+v₄, u₄+1+v₅)`. Hence
   **the branch polygon's band contribution occupies at most
   `isqrt(4Dn₁) − isqrt(4Dn₀) + 2` mediant lines**, each exactly summable by Faulhaber
   moments. Verified with zero violations on 5152 real paired branch states, tight to
   within 1. §3.3.

7. **The thinness question is answered with an explicit Farey dependence, and the answer
   is "false as stated".** The width is `≍ Δ·√(D/N) = √(D/P)` with `P = N/H²`. Measured
   maxima over the whole paired forest:

   | frontier hypothesis | max displacement / strip width |
   |---|---|
   | `D ≤ P` | `≤ 2` at every `N` tested |
   | `max(p,q) ≤ P` | `≤ 4` at every `N` tested |
   | `min(p,q) ≤ P` (the frontier actually used) | 6, 8, 12, 14 at `N = 10^10, 10^12, 10^14, 10^15` |

   The low forest retains nodes with *smaller* product `m = min(p,q) ≤ P`, and along a
   smaller-product spine `m` is constant while `D` grows quadratically. So the frontier in
   force does **not** bound `D`, and the width is not `O(1)`. §3.6. This is consistent
   with — and sharpens — equation (2.4)/(2.5) of
   [4-15_paired_rectangle_spine_drift.md](4-15_paired_rectangle_spine_drift.md), which
   already concludes `N^{1/15}` rather than `O(1)`.

8. **An auxiliary constant worth having:** `v₄ − v₅ ∈ {0,1,2}` at every branch node, so
   the two diagonal boundaries of the branch polygon differ by at most one,
   `|(u₄+v₄) − (u₄+1+v₅)| ≤ 1`. Checked at 90 962 branch nodes up to `n = 3·10^14` with no
   exception. One direction is already available from
   `weightedVfloor_step_mono_of_OffInv_BoxAt`; the other is a precise missing lemma. §3.5.

---

## 1. What the source actually says

Verified against `main` at `f04777a`:

- `ThreeTen/Hyperbola.lean`. `R_exact_decomp` is exactly
  `R N = 2 * (smoothS ψ N Y X - corrSum ψ L N Y X) - boxTerm N Y + midTerm N Y`,
  under `0 ≤ N`, `Y² ≤ N`, `⌊N⌋₊ ≤ X`, `CompactMeanZero ψ L`, `0 ≤ L`. Unconditional and
  exact, as described.
- `ThreeTen/CorrWindow.lean`. `corrSum_eq_window` and `card_window_le` are as quoted:
  `Corr = Σ_{m ∈ W} d_{Y,X}(m) · E(N−m)` and `#W ≤ 2L+1`, with
  `dYX Y X m = #{(a,b) ∈ [1,Y]×[1,X] : ab = m}`.
- `ThreeTen/Conditional.lean`. `hcorr` budgets `corrCost N ≤ (2·N^{3/10} + 1) · factorCost N`
  and `hfactor` supplies `factorCost N ≤ C·N^ε`. The `3/10` exponent is then proved from
  the five structural fields. Note that `hlow` already budgets the low side at
  `Pf N · 4 N^{3/10}(1 + log N/2)`, i.e. the low forest is itself `Θ(N^{3/10})` up to
  polylog at this balance.
- `Paired/GeneralWeightPartition.lean`. `nodeWeightSum_branch` is the exact three-way
  partition. Two details that matter below and are easy to lose:
  **the middle polygon `branchPoly` carries no `H ≤ n` filter** (it is unconditionally
  sub-cutoff by `hPolyLeft`/`hPolyRight`), while **both children do**; and the covering
  hypothesis `hCover` constrains only points with `H ≤ n`.
- `Paired/Rectangle.lean`, `Sladkey/WeightedAlgebra.lean`,
  `notes/4-15_three_direction_thin_slices.md`, `notes/4-15_root_pair_stability.md`,
  `notes/3-10_conditional_case.md`: all statements quoted in the task description check
  out. `Sladkey/Recursion.lean` `stepCore_fallback` indeed gives only `C < N2.w` and
  `C < N2.h`, so the caution about fallback leaves is correct.

Two framing corrections.

**(a) Products versus pairs costs only a logarithm here.** The warning not to conflate
`O(L)` products with `O(L)` pairs is right, but the pair count is
`Σ_{|N−m|<L} d_{Y,X}(m) ≍ 2L log N`, so both are `N^{3/10+o(1)}`. The distinction does not
change any exponent in this note.

**(b) `dYX` is `d_Y` up to one term.** For `m ∈ W(N,L)` and `X ≥ ⌊N⌋₊`,
```
d_{Y,X}(m) = d_Y(m) − 1_{m > X},    d_Y(m) := #{a ≤ Y : a ∣ m}.
```
Only `a = 1` can violate `m/a ≤ X`, because `m ≤ N + L < 2X`. So the correction needs
`d_Y` on the window and nothing else.

---

## 2. The `3/10` product-window correction

Scales throughout: `L = N^{3/10}`, `Y = N^{11/30}`, `Q = N/Y² = N^{4/15}`,
`M ≍ N/h² = N^{2/5+o(1)}`.

### 2.1 The circularity barrier (this is the main point)

`ThreeTen/SmoothDefect.lean` proves `partialRiesz_smoothing_correction`:
```
∫ partialRieszBox Y X (N+t) dψ  −  partialRieszBox Y X N  =  corrSum ψ L N Y X,
```
that is, **`Corr = S − R_Y` exactly**, where `R_Y(N) = Σ_{a≤Y, b≤X} (N − ab)_+` is the
partial Riesz mean. Combined with the hyperbola split `R = 2R_Y − Box + Mid`:

> **Reduction.** An evaluator for `Corr(N)` running in time `T` yields an evaluator for
> `R(N)` running in time `T + T_dual + T_elem + T_low`, since
> `R_Y = S − Corr` and `R = 2R_Y − Box + Mid`.

So `Corr` is not a local repair term that happens to be expensive. It is the target, minus
a quantity the architecture can already compute. Any method that evaluates `Corr` faster
than the factoring route is, verbatim, a faster algorithm for the Hoying sum at those
parameters. In particular:

- the fact that `W(N,L)` is a *geometrically trivial* region (an interval of length `2L`,
  or a thin hyperbolic band in the `(a,b)` plane) carries no information about its cost;
- any lattice-point / Farey / thin-slice method applied to `Corr` is applied to `R_Y`, and
  the whole point of the construction is that `R_Y` is primally hard and dually easy;
- the two-scale **telescoping** idea gives nothing: `Corr_L = S_L − S_{L'} + Corr_{L'}`, and
  the cost becomes `max(M'^{3/4}, L')` with `M' = N/L'²`, whose minimum over `L'` is again
  `N^{3/10}`. The barrier `max{L, (N/L²)^{3/4}}` is invariant under this recursion, which
  is why `3-10_conditional_case.md` §8's "merely tuning `L` cannot reach `4/15`" is robust.

The honest status of this is: a **reduction**, not an impossibility proof. It says a cheap
`Corr` is *equivalent* to the main problem, not that it cannot exist.

### 2.2 Exactly what divisor data is needed

Write `m = s·C` where `s` is the `Y`-smooth part of `m` (all prime factors `≤ Y`) and `C`
is the `Y`-rough part. Every divisor of `m` that is `≤ Y` has all its prime factors `≤ Y`,
hence divides `s`. Therefore
```
d_Y(m) = #{ d ∣ s : d ≤ Y }.
```
**The rough cofactor `C` never has to be split, and its primality never has to be
decided.** This is worth recording because it changes what the correction step is allowed
to use:

- the randomized route only needs the prime factors `≤ Y`, which is precisely the regime
  where ECM is cheapest (expected `exp((√2+o(1))√(log p log log p)) = N^{o(1)}` to extract
  a prime `p ≤ Y`), not full factorization;
- the deterministic route can use a plain segmented sieve and needs nothing else.

### 2.3 The four candidate evaluators

Let `T` be a hybrid cutoff: rows `a ≤ T` handled by enumeration or row moments, rows
`a > T` by product grouping.

**Direct row enumeration.** For fixed `a` the admissible `b` form one integer interval of
length `< 2L/a + 1`, so the pair count is
`Σ_{a≤Y}(2L/a + 1) = 2L log Y + Y + O(L)`, giving `O(L log N + Y) = O(N^{11/30})`. The
`Y` term is not the enumeration of hits; it is the cost of *visiting* the `Y − 2L` rows
that contain at most one hit each.

**Row moments (Faulhaber).** If the correction profile is a degree-`d` polynomial on its
support, each row is summed in `poly(d)` independent of its length, but every row must
still be visited: `O(Y·poly(d)) = N^{11/30+o(1)}`. Faulhaber removes the `L log N`, not the
`Y`.

**Sparse large-`a` search — the only real content.** For `a > 2L` a row has length `< 1`,
so it contributes at most the single term `E(N − a·round(N/a))`, present iff
`N mod a ≤ L` or `a − (N mod a) ≤ L`. The number of such `a ∈ (2L, Y]` is
`≍ 2L log(Y/2L) = O(L log N)` — sparse. *Finding* them is the problem, and it is exactly
"find the divisors in `(2L, Y]` of the `2L` integers nearest `N`". Taking `m = pq` with
`p` in the interval shows this is at least as hard as splitting semiprimes with a factor in
a prescribed range. So:

- **factoring** (Lenstra–Pomerance / ECM): `N^{o(1)}` expected per integer, total
  `L·N^{o(1)} = N^{3/10+o(1)}`;
- **deterministic factoring** (Lehman `N^{1/3}`, Harvey–Hittmeir class `N^{1/5+o(1)}`):
  `L·N^{1/5} = N^{1/2}` — worse than the sieve below;
- **divisors in residue classes** (Lenstra, Coppersmith, Howgrave-Graham) needs a modulus
  `≥ m^{1/4}` of known residue, which we do not have; not applicable.

**Quotient grouping — definitively the wrong tool here.** Grouping `a` by
`q = ⌊N/a⌋` makes `N mod a = N − qa` linear in `a`, so each quotient class contributes one
Faulhaber sum. But the number of distinct quotients over `a ∈ (T, Y]` is
`≍ N/T − N/Y`, and `N/T ≤ Y` requires `T ≥ N/Y = N^{19/30}`, which exceeds `Y = N^{11/30}`.
**Throughout `a ≤ Y < √N` the quotient count strictly exceeds the row count**, so quotient
grouping is always worse than row enumeration in this range; it is a tool for `a > √N`.

**The hybrid.** Total cost
`O(T + L log T) + (2L+1)·(cost of finding divisors in (T,Y])`. The second factor is
`N^{o(1)}` for every `T` (ECM's cost depends on the size of the prime found, not on the
lower cutoff), so the optimum is `T = O(1)` and the hybrid **collapses to pure product
grouping at `N^{3/10+o(1)}`**. This is the second of the two outcomes the task asked me to
decide between: the obvious hybrid merely reproduces the existing cost.

| evaluator | cost | status |
|---|---|---|
| product grouping + factoring (current) | `N^{3/10+o(1)}` | expected time |
| direct row enumeration | `O(L log N + Y) = N^{11/30}` | deterministic, too slow |
| row moments | `N^{11/30+o(1)}` | deterministic, too slow |
| hybrid cutoff `T` | `N^{3/10+o(1)}` for all `T` | no gain over current |
| quotient grouping | `≥ N/Y = N^{19/30}` | strictly worse in this range |
| segmented sieve to `Y` (§2.5) | `O(Y/log Y + L log log N)` | deterministic, caps the architecture at `1/3` |

### 2.4 What a cheaper correction would actually buy

The four cost exponents of `3-10_conditional_case.md` (6.1), with `L = N^λ`, `Y = N^y`, and
the correction replaced by a hypothetical `L^κ` evaluator:

```
correction              κλ
low-side forest         2/3 − y
base table M^{3/4}      (3/4)(1 − 2λ)
restricted cubic term   3y − λ − 1/2
```
Minimising `θ = max(...)` over `λ, y` gives (verified numerically to 6 places)
```
θ*(κ) = 3κ/(8κ + 2)   for κ ≤ 1,       θ*(κ) = 3κ/(4κ + 6)   for κ ≥ 1,
```
with `θ*(1) = 3/10` at `λ = 3/10`, `y = 11/30` — reproducing the note's balance exactly.
For `κ < 1` the partner constraint is not the base table but the low-side/cubic pair, and
```
θ*(8/13) = 4/15,   λ = 13/30,   y = 2/5,   Q = N^{1/5},   M = N^{2/15}.
```
`Y = N^{2/5}` and `Q = N^{1/5}` agree with §8's `4/15` parameters, but `L` and `M` do not:
here `L = N^{13/30}` and the base table costs only `M^{3/4} = N^{1/10}`, with the
restricted cubic term tight at `4/15` rather than too large. So there are formally **two
routes to `4/15`**:

- **(i)** `3-10_conditional_case.md` §8: a genuine aggregate method for the restricted
  shell sum, `M^γ` with `γ ≤ 4/7`, plus a fix for the `Q`-dependent table term. The
  correction stays at cost `L`.
- **(ii)** a correction evaluator of cost `L^{8/13}` at `L = N^{13/30}`, keeping the
  existing `M^{3/4}` table, which then has slack.

Route (ii) looks structurally cheaper — one new ingredient instead of two — which is why it
is worth writing down. But by §2.1 it is circular: at those parameters `T_low = N^{4/15}`
and `T_dual = N^{1/10}`, so a `Corr` evaluator at `N^{4/15}` *is* the `4/15` algorithm. The
correct reading of the LP is therefore: **the constraint `c ≤ θ` is self-referential, and
the relaxation `λ ≤ θ/κ` is unavailable.** Route (i) is a real sub-problem (a concrete
finite exponential sum); route (ii) is the problem restated.

### 2.5 The deterministic substitute, and why it caps the architecture at `1/3`

By §2.2, sieving the window `[N−L, N+L]` by all primes `p ≤ Y` determines `d_Y(m)` for
every `m` in the window, with no factoring, no primality test and no cofactor handling.
Cost:
```
Σ_{p ≤ Y} ( ⌈2L/p⌉ + O(1) ) = O( L log log N + π(Y) ) = O( L log log N + Y/log Y ).
```
The `π(Y)` term is unavoidable in this approach: every prime up to `Y` must be touched at
least once to decide whether it has a multiple in the window. So the deterministic
correction exponent is `max(λ, y)`. Feeding that into the LP:
```
θ ≥ y   and   θ ≥ 2/3 − y   ⟹   θ ≥ 1/3,
```
attained (grid minimum `0.33347`, i.e. `1/3`) at `y = 1/3`, `λ ∈ [5/18, 1/3]`. Hence:

> **Derandomising the correction by sieving pins this architecture at exactly the classical
> `1/3` and no better.** The expected-time qualifier in the `3/10` theorem is not cosmetic;
> randomized factorization is the specific ingredient that buys `3/10 < 1/3`.

---

## 3. The `4/15` paired compact-bump correction

Different object, different scale. Here `Hw = ⌊N^{2/5}⌋`, `n₀ = N − Hw`,
`n₁ = N + Hw + 1`, `Δ = n₁ − n₀ = 2Hw + 1`, `P = ⌈N/Hw²⌉ ≍ N^{1/5}`. The correction weight
is product-only and supported in the band `n₀ < xy ≤ n₁`. **Do not import `L = N^{3/10}`
here**; the two corrections share no parameter.

Notation, following `4-15_paired_rectangle_spine_drift.md` §1. A post-strip node has Farey
data `F = ((a₁,b₁),(a₂,b₂))`, determinant `1`, products `p = a₁b₁`, `q = a₂b₂`,
`K = a₁b₂ + a₂b₁`, mediant `(a₃,b₃) = (a₁+a₂, b₁+b₂)` and `D = a₃b₃ = p + q + K`. The chart
is `t = a₁x + b₁y`, `s = a₂x + b₂y`, `x = b₂t − b₁s`, `y = a₁s − a₂t`,
`H_F = xy = Kts − qt² − ps²`. Global split coordinates
`U = u₄ + c₁ = u4Raw(n)`, `V₀ = v₄ + c₂`, `V₁ = v₅ + c₂`, and the two diagonal intercepts
`A = U + V₀`, `B = U + 1 + V₁`.

### 3.1 The cover cone (a useful reformulation of `hCover`)

In global coordinates, with `r := t + s`, the four unfiltered pieces of
`nodeWeightSum_branch` are
```
Π_L = { T₀ ≤ t ≤ U,                   r ≤ A }                   ∩ R
Π_R = { U < t ≤ T₁,  S₀ ≤ s ≤ V₁,     r ≤ B }                   ∩ R
G₁  = { T₀ ≤ t ≤ U,                   A < r ≤ T₀ + S₁ − 1 }     ∩ R
G₂  = { S₀ ≤ s ≤ V₁,                  B < r ≤ T₁ + S₀ − 1 }     ∩ R
```
with `R = [T₀,T₁] × [S₀,S₁]`. `G₁` and `G₂` are exactly the left and right child regions
written in the parent chart — their `r`-ceilings `T₀+S₁−1` and `T₁+S₀−1` are the parent
conditions `u+v ≤ h` and `u+v ≤ w`, and the endpoints agree with (1.1) and (1.2) of the
drift note. Set `𝒞 := Π_L ⊎ Π_R ⊎ G₁ ⊎ G₂`. Then `hCover` is precisely

```
R ∩ { H ≤ n }  =  𝒞 ∩ { H ≤ n },        but   R ≠ 𝒞.
```

Brute-force verified at every paired state examined. **`𝒞` is not all of `R`**: points with
`H > n` may lie outside `𝒞`, and the band consists entirely of such points. This is the
crux of §3.2.

Also worth noting: the left child's chart is `(t, r)` and the right child's is `(r, s)`,
both unimodular shears of `(t,s)`, which is exactly why the branch partition uses only the
three functionals `t`, `s`, `r` — the two Farey directions and their mediant.

### 3.2 The branch-partition overlay does not work as proposed

The proposal was to overlay the two endpoints' unfiltered partitions and hope the nine
pairwise intersections split into recursive, thin and moment-summable classes. The
polygon-polygon cells are indeed trivial: `Π^0 ⊆ {H ≤ n₀}`, so all four of
`Π^i_{L,R} ∩ Π^j_{L,R}` miss the band entirely. But the hoped-for containment

```
Π^1 ∩ band ∩ R^0  ⊆  G₁^0 ∪ G₂^0
```
is **false**, and fails at essentially every paired state. Concrete witness: `N = 10^9`,
the paired state with `F.p = 146`, `F.q = 145`, `D = 582`, `w = 14`, `h = 13`,
`ΔU = 2`, `ΔA = ΔB = 5`. The point `(t,s) = (2416612, 2408321)` lies in `Π^1`, lies in the
band, lies in `R^0`, and lies in none of `Π^0, G₁^0, G₂^0`. Fifteen such points occur at
that node alone; 120 out of 120 paired states tested produced violations. The reason is
§3.1: `𝒞^0` only covers the *sub-`n₀`* part of `R^0`, and the band is above `n₀` by
definition. Repairing the identity requires the extra cells `Π^1 \ 𝒞^0`, and those are
bounded by the differences of the cover cones' outer `r`-ceilings, `Δ(T₀+S₁)` and
`Δ(T₁+S₀)` — which along a spine grow linearly in the spine length by (3.2)–(3.3) of the
drift note. So the overlay buys nothing that the rectangle-difference analysis in
`Paired/NodeRegion.lean` does not already give.

There is also a simpler reason not to pursue it: for a weight supported in the band,
`W₁ − W₀ = Σ_{R^1 ∩ band} F` identically, because `R^0 ∩ {H ≤ n₀} ∩ band = ∅`. **The lower
endpoint's partition is irrelevant.** The real question is not how the two partitions
overlay, but how `R^1 ∩ band` splits along the *upper* partition — and that is what §3.3
answers.

### 3.3 Mediant localisation (new; the replacement)

Split the upper endpoint's region by its own branch partition:
```
R^1 ∩ band  =  (Π^1 ∩ band)  ⊎  (G₁^1 ∩ band)  ⊎  (G₂^1 ∩ band).
```
The two child cells recurse. The problem was the polygon cell: `Π^1` has constant
combinatorial complexity but its lattice points are not cheap, and a band-restricted weight
on it is not a polynomial, so `triMoments` does not apply. The following removes it.

> **Lemma 3.1 (mediant AM–GM, exact and unconditional).** For a Farey pair of determinant
> `1`, with mediant `(a₃,b₃)`, `D = a₃b₃`, and `r = t + s = a₃x + b₃y`,
> ```
> 4 · D · H_F(u,v)  ≤  r²        for every lattice point.
> ```
> *Proof.* `a₃x + b₃y = (a₁b₂ − a₂b₁)(t+s) = t+s`, by direct expansion. Then
> `r² − 4D·xy = (a₃x + b₃y)² − 4a₃b₃xy = (a₃x − b₃y)² ≥ 0`. ∎

> **Theorem 3.2 (the branch polygon meets the band in a bounded number of mediant lines).**
> At a branch with split data `(u₄,v₄,v₅)` and thresholds `n₀ < n₁`,
> ```
> branchPoly ∩ { n₀ < H_F ≤ n₁ }  ⊆  { isqrt(4·D·n₀) < r ≤ max(A,B) },
> ```
> an interval of values of the single integer functional `r`. With the intercept bound
> `max(A,B) ≤ isqrt(4·D·n₁) + 1` this is at most
> ```
> isqrt(4·D·n₁) − isqrt(4·D·n₀) + 2  =  2√D(√n₁ − √n₀) + O(1)  =  O(1 + Δ√(D/N))
> ```
> integer lines. Each line `r = const` is an integer-affine slice on which `H_F` is a
> quadratic, so by §§2–3 and §8 of
> [4-15_three_direction_thin_slices.md](4-15_three_direction_thin_slices.md) it meets the
> band in at most two integer intervals and a degree-`d` polynomial weight is summed
> exactly by Faulhaber moments. Total cost `O((1 + Δ√(D/N))·poly(d))`.

The set inclusion is unconditional: the lower bound is Lemma 3.1 applied with `H > n₀`, and
the upper bound is the definition of `branchPoly` (`u ≤ u₄ ∧ u+v ≤ u₄+v₄` or
`u > u₄ ∧ v ≤ v₅ ∧ u+v ≤ u₄+1+v₅`, i.e. `r ≤ A` or `r ≤ B`). Only the *count* needs the
intercept estimate, which is (2.3) of the drift note, resting in turn on the curvature
estimate of [4-15_farey_tangent_cap_count.md](4-15_farey_tangent_cap_count.md).

**Why this is the right dichotomy.** `A ≈ 2√(Dn₁)` is the mediant tangent intercept: it is
where the mediant functional is minimised on the hyperbola `xy = n₁`, by the same AM–GM.
The branch polygon is the part of the node *below* that intercept and the children are the
part *above* it. The band sits immediately above `2√(Dn₀)`. So the polygon and the band
overlap only in the sliver between the two intercepts, whose width is the full content of
the `4/15` displacement estimate. The children, by contrast, start at the intercept and run
to the node's far corner: measured `r`-extent above the polygon ceiling has median 15–48
and maximum 10654, against a polygon strip of at most 6. The split by `r` is exactly the
split into "thin" and "recursive", with nothing left over.

### 3.4 Numerical verification

A Python transcription of `Sladkey/Recursion.lean` (`floorLinSqrt`, `Node.H`, `Vfloor`,
`u4Raw`, `strip1`, `strip2`, `stepCore`, `child1`, `child2`) and of the root loop of
`cuberoot/weighted_sladkey.py::weighted_half_region`. The transcription was validated by
checking that the branch partition exactly tiles the sublevel set at every root:
`#{(u,v) ∈ R : H ≤ n}` equals polygon + children + strips at `n = 2·10^5` and `n = 10^6+3`,
for all roots, exactly.

Then, over 5152 paired branch states at `N = 10^9, 10^11, 10^13`, in integer arithmetic
only:

| claim | violations | sharpness |
|---|---|---|
| `4·D·H_F(u,v) ≤ (t+s)²` | 0 | — |
| `max(A,B) ≤ isqrt(4·D·n₁) + 1` | 0 | attained (slack reaches 0) |
| `#{r-lines} ≤ isqrt(4Dn₁) − isqrt(4Dn₀) + 2` | 0 | tight to within 1 |

and on 180 fully enumerated nodes, the number of occupied `r`-lines equalled the strip size
exactly, with `#lines / (1 + 2√D(√n₁−√n₀)) ≤ 0.99`. Measured
`max(A,B) − 2√(D n₁) ∈ (−1, 0.2]` across 8351 nodes.

### 3.5 The intra-state gap `v₄ − v₅`

`stepCore` sets `v₄ = Vfloor n u₄` and `v₅ = Vfloor n (u₄+1)` — the hyperbola heights at
*adjacent* columns, with `u₄ + c₁ = u4Raw n` the diagonal tangent column, where the real
slope is `−1`. So the one-column drop should be `1 + O(curvature)`. Measured over
90 962 branch nodes for `n` up to `3·10^14`:

```
n = 10^10        v4−v5 ∈ {0:7,    1:904,   2:9}
n = 10^12        v4−v5 ∈ {0:91,   1:5568,  2:116}
n = 10^14        v4−v5 ∈ {0:625,  1:32354, 2:702}
n = 3·10^14      v4−v5 ∈ {0:929,  1:48907, 2:1126}
```
never outside `{0,1,2}`. Hence `A − B = v₄ − v₅ − 1 ∈ {−1,0,1}`, i.e.

> **the two diagonal boundaries of the branch polygon differ by at most one line.**

This matters because `max(A,B)` appears in Theorem 3.2: if the gap could grow, the polygon
strip would widen by it regardless of any paired displacement — the gap is an *intra-state*
quantity, not a paired one. Status:

- `v₅ ≤ v₄` is immediate from `weightedVfloor_step_mono_of_OffInv_BoxAt`
  (`Sladkey/WeightedDiagonalGeometry.lean`), giving `B ≤ A + 1` unconditionally.
- `v₄ ≤ v₅ + 2` (i.e. `A ≤ B + 1`) is **not in the repo**. It is the missing half, and it
  is a clean statement about one step of `Vfloor` at the tangent column.

### 3.6 Dependence on the descendant Farey data: the thinness claim is false as stated

The quantity controlling everything above — the polygon strip width of Theorem 3.2, and the
split-coordinate displacements `ΔU`, `ΔA`, `ΔB` of (2.4) in the drift note — is the same:
```
width  ≍  Δ · √(D/N)  =  √(D/P) ,        P = N/Hw².
```
Since `Δ ≍ 2Hw` and `P = N/Hw²`, we get `Δ·√(P/N) ≍ 2Hw·(1/Hw) = 2`, which makes the
frontier parameter's role exact:
**`P = N/Hw²` is precisely the Farey depth at which the paired band becomes two lattice
lines wide.** Below it the band is a sliver; above it the band is genuinely
two-dimensional.

Measured over the whole paired forest (same transcription, descending to both children
whenever both endpoints branch):

```
N = 10^10   P=100    paired states 904     max|Δ| : D≤P → 2    max(p,q)≤P → 4    min(p,q)≤P → 6
N = 10^12   P=252    paired states 5622    max|Δ| : D≤P → 2    max(p,q)≤P → 4    min(p,q)≤P → 8
N = 10^14   P=631    paired states 32888   max|Δ| : D≤P → 2    max(p,q)≤P → 4    min(p,q)≤P → 12
N = 10^15   P=1000   paired states 78015   max|Δ| : D≤P → 2    max(p,q)≤P → 4    min(p,q)≤P → 14
```
and among states with `min(p,q) ≤ P`, `max D/P` grows `8.1 → 16.4 → 31.3 → 43.6`.

The low forest retains nodes along `lowProductPath P`, i.e. with **smaller** product
`m = min(p,q) ≤ P` (`Sladkey/LowProductCutoff.lean`,
[4-15_spine_length_charge.md](4-15_spine_length_charge.md) §1). Along a smaller-product
spine `m` is *constant* while the other product becomes `D = p + q + K`; since
`√D ≈ √p + √q`, the growing product satisfies `q_k ≈ k²·m` after `k` spine steps. So
`min(p,q) ≤ P` permits `D ≈ k²P` for spines of length `k`, and:

> **The proposed descendant-uniform thinness statement is false under the frontier
> hypothesis actually in force.** With `min(p,q) ≤ P` the width is
> `Θ(√(D/P)) = Θ(k)` in the spine length, equivalently `O(N^{1/15})` under the
> `D ≤ 0.62 N^{1/3}` survival bound — which is exactly the conclusion (2.5) of the drift
> note, and not `O(1)`. It becomes `O(1)` (constant `4`, measured; `2` under `D ≤ P`) only
> under the strictly stronger frontier `max(p,q) ≤ P`.

This is not a counterexample to the geometry but to the hypothesis set. The design tension
it exposes should be recorded: tightening the frontier to `max(p,q) ≤ P` makes the paired
band provably `O(1)`-thin, but truncates every smaller-product spine at length
`≈ √(P/m)` instead of at its certified fallback, and therefore moves more of the region
onto the high side. Whether that trade is affordable is a ledger question, not a geometry
question, and I have not resolved it. The alternative is to keep the existing frontier and
carry the `O(1 + √(D/P))` width through the frontier charge — which is what the drift note
already does, and which is summable there.

---

## 4. Scales, in one place

| symbol | `3/10` window correction | `4/15` paired bump |
|---|---|---|
| smoothing / window radius | `L = N^{3/10}` | `Hw = ⌊N^{2/5}⌋`, `Δ = 2Hw+1` |
| column cutoff | `Y = N^{11/30}` | — |
| slope cutoff | `Q = N/Y² = N^{4/15}` | — |
| dual product cutoff | `M ≍ N/h² = N^{2/5+o(1)}` | — |
| frontier | `P = Q = N^{4/15}` | `P = ⌈N/Hw²⌉ ≍ N^{1/5}` |
| correction cost | `L·N^{o(1)} = N^{3/10+o(1)}` expected | `O(P·polylog) = N^{1/5+o(1)}` at the root; per-node `O((1 + √(D/P))·poly(d))` |
| the hard object | divisor data of `2L+1` integers | the product band in the common rectangle |

---

## 5. The next Lean theorem

Ordered smallest first. Nothing here was written or compiled.

**(1) `Paired/MediantBand.lean`** (new file, importing
`DirichletDivisor.Paired.GeneralWeightPartition`). Pure algebra, no analysis, no floors:

```
theorem four_D_H_le_mediant_sq (N : Node) (u v : ℕ) :
    4 * (N.F.D : ℤ) * N.H u v ≤ (N.tt u + N.ss v) ^ 2
```
proved from `Farey.det` (`a₁b₂ = a₂b₁ + 1`) and
`sq_nonneg ((a₃ : ℤ) * N.weightedX u v − (b₃ : ℤ) * N.weightedY u v)`, via
`Node.H_eq_weightedX_mul_weightedY`; the step
`(a₃ : ℤ) * weightedX + (b₃ : ℤ) * weightedY = N.tt u + N.ss v` is `linear_combination`
on `det`. Then the corollary that makes Theorem 3.2 usable:

```
theorem branchPoly_band_mediant_strip
    (n0 : ℕ) (N : Node) (u4 v4 v5 : ℕ) (p : ℕ × ℕ)
    (hp : p ∈ branchPoly N u4 v4 v5) (hband : (n0 : ℤ) < N.H p.1 p.2) :
    Nat.sqrt (4 * N.F.D * n0) < p.1 + N.c1 + (p.2 + N.c2) ∧
      p.1 + p.2 ≤ max (u4 + v4) (u4 + 1 + v5)
```
The second conjunct is `omega` from the `branchPoly` membership unfolding; the first is
`four_D_H_le_mediant_sq` together with the `Nat.sqrt`/square comparison (whichever of the
`Nat.sqrt_lt`/`Nat.lt_succ_sqrt` family fits — I have not checked which closes it). This is
the smallest statement that converts
the branch polygon's band contribution into a bounded family of mediant slices, and it is
the one I would write first because it is unconditional and needs no new analysis.

**(2) the intra-state gap**, `Sladkey/WeightedDiagonalGeometry.lean` (next to
`weightedVfloor_step_mono_of_OffInv_BoxAt`):

```
theorem weightedVfloor_step_drop_le_two
    (n : ℕ) (N : Node) (u : ℕ)
    (hu : 1 ≤ u) (huw : u + 1 ≤ N.w)
    (hRaw : u + N.c1 ≤ N.u4Raw n)
    (hp : 0 < N.F.p) (hI : OffInv n N) (hBox : BoxAt n N) :
    N.Vfloor n u ≤ N.Vfloor n (u + 1) + 2
```
the converse of the existing step-monotonicity, at or before the tangent column. With both
it follows that `|A − B| ≤ 1`, which is what §3.5 measured and what Theorem 3.2's count
needs on top of the intercept estimate.

**(3) the slice count**, once (1) and (2) are in and the intercept bound (2.3) of the drift
note is formalised: the statement that the mediant-line count is
`≤ Nat.sqrt (4·D·n₁) − Nat.sqrt (4·D·n₀) + 2`, and the Faulhaber evaluator on each line
(the generic slice theorem already proposed in
[4-15_three_direction_thin_slices.md](4-15_three_direction_thin_slices.md) §6, specialised
to the direction `(1,−1)`, i.e. `r` fixed).

---

## 6. What this does not show

- §2.1 is a reduction, not a lower bound. It says a cheaper exact correction evaluator is
  equivalent to a faster algorithm, not that none exists.
- §2.5's `1/3` cap applies to the segmented-sieve substitute, not to every conceivable
  deterministic method.
- Theorem 3.2 handles the branch polygon only. The two child cells still carry the full
  product band and recurse; the dominant cost of the paired traversal is unchanged by
  anything here.
- Theorem 3.2 assumes **branch/branch** synchronisation. The one-sided branch/leaf mismatch
  is untouched: on the leaf side there is no polygon and no mediant intercept, so the
  warning in [4-15_three_direction_thin_slices.md](4-15_three_direction_thin_slices.md) §8
  stands in full — fallback leaves are not automatically thin, and
  `stepCore_fallback` gives only `C < N2.w`, `C < N2.h`.
- The frontier question raised in §3.6 (keep `min(p,q) ≤ P` and carry an `N^{1/15}` width,
  or tighten to `max(p,q) ≤ P` and pay on the high side) is left open.
- All numerics are at `N ≤ 3·10^14`, which is far below the thresholds `N ≥ 10^9` and
  `N ≥ 10^{25}` used in the root-stability estimates. They support the stated constants;
  they do not replace a proof.
