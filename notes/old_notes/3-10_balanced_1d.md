# The balanced dual as a 1-D sum: two attempts at exploiting its structure

**Status: Claude, 2026-12-09.**  Target:
`S_bal = Σ_{P<m≤M} d_Q(m) f(m)`, `f(m) = m^{-5/4} W_L(m) e(2√(Nm))`,
`d_Q(m) = #{n | m : m/Q ≤ n² ≤ mQ}`.
Two ideas: (A) group divisors by ratio band; (B) a Dirichlet-series identity for `d_Q`.
Verdict: both give exact, checkable reformulations; both land back on the same hard core.

## A. Grouping by ratio → primitive rays

Every `(n, k)` with `nk = m` is `g·(a, b)` with `(a, b)` primitive, so

  `S_bal = Σ_{(a,b) primitive, a/Q ≤ b ≤ aQ} Σ_{g ≥ 1, P < g²ab ≤ M} f(g²ab)`.

Along a ray the phase is **linear**: `2√(N g²ab) = g · 2√(Nab)` (the rank-one Hessian), and the
amplitude is `(g²ab)^{-5/4} W_L(g²ab)`, so each inner `g`-sum is a damped linear-phase sum,
evaluable in `O(polylog)` (closed-form geometric/Euler–Maclaurin, or Poisson in `g`).

Check (`balanced_rays.py`, `N = 10⁸`, `M = N^{0.4}`, box-spline `W_L`, `r = 6`): direct sum over
`(n,k)` and the ray regrouping agree to 15 digits.  Counts: 7060 terms, **4767 primitive rays**
(ratio ≈ `6/π²`).

Why it does not compress:
* the number of rays is a fixed fraction `6/π²` of the number of terms — the `g ≥ 2` multiples
  are only a constant-factor saving;
* Poisson in `g` makes the ray value a smooth function of `‖2√(Nab)‖` (distance to the nearest
  integer `ℓ`), resonant when `4Nab ≈ ℓ²` — that is the B-process back to the primal
  (`3-10_lens_bespoke_audit.md`): grouping rays by resonance re-creates the lattice problem;
* primitive rays are exactly the Farey directions of the Sladkey nodes
  (`3-10_lens_pairing.md` §1).  The primal recursion only needs directions with `ab ≲ N^{1/3}`
  (hull scale); the smoothed dual needs all `ab ≤ M`.  That asymmetry is the price of
  smoothing, not something the ray view removes.

## B. A Dirichlet-series / Mellin identity for `d_Q`

Hard cutoff: `Z_Q(s) = Σ_m d_Q(m) m^{-s} = Σ_n n^{-s} [ζ(s, ⌈n/Q⌉) − ζ(s, ⌊nQ⌋ + 1)]`
(Hurwitz zeta).  Smooth cutoff in the ratio: with `φ` a bump on `[−1, 1]`,

  `d_Q^φ(m) = Σ_{n|m} φ(log(n²/m)/log Q) = ∫ φ̂(τ) m^{-iu} σ_{2iu}(m) dτ`,  `u = τ/log Q`,

so the balanced sum becomes a `τ`-integral (bandwidth `O(log Q)`, polylog many nodes after
quadrature) of **twisted divisor sums** `Σ_m σ_{2iu}(m) m^{-iu} f(m)`.  Each of these has its own
Voronoï formula (Eisenstein series with spectral shift `u`) and is a divisor-type dual sum of
the same length and the same arithmetic.

Why it does not compress:
* the ratio cutoff is *not* the obstruction — it can be made smooth and spectrally local at
  polylog cost; what remains, for each `u`, is a full twisted divisor dual sum, Li-hard;
* evaluating via the Mellin side instead needs `Z_Q(s)` on `|t| ≲ 2π√(NM) = N^{7/10}`, sampled
  densely enough to resolve `e(2√(Nm))` — at least `N^{0.7}` samples, each a zeta-type
  evaluation.  Far worse.

## Conclusion

Both structures are real and exact, and both confirm the diagnosis: the balanced lens is
`Σ_m τ-like(m) · e(2√(Nm))` to accuracy `1/N`, i.e. the core of the divisor problem with the
cheap cones removed.  Neither ratio grouping (= Farey rays) nor Dirichlet-series smoothing of the
ratio (= twisted Voronoï) changes the cost below Li's table.  A `3/10` evaluator would need a new
way to sum a divisor-type coefficient against `e(2√(Nm))` — e.g. exploiting that, on each ray,
the phase is linear (so rays are characters `e(gθ_{ab})`) *and* that `θ_{ab} = 2√(Nab)` varies
slowly across nearby Farey directions — a 2-D table over `(a,b)` in which the ray sums are
looked up rather than computed.  That is Li's construction again, specialized to rays; whether
the ray-linearity lets the table be smaller than Li's is the one sharp question left.

## C. Grouping by product *and* character (follow-up)

Idea: group terms by a key that absorbs part of the summand, so each group is summed once.

* **Product already fixes the character.**  The character is `e(2√(Nm))`, a function of `m`
  alone, so the key "(product, character)" is just "product": that is the 1-D sum, `≍ M` keys.
  On rays, `(g²m₀)` gives `e(g·2√(Nm₀))`: keying by `m₀` absorbs `g` but leaves `≍ (6/π²)M`
  keys (§A).
* **Keying by the character *value* (bins of `{2√(Nm)}`).**  A bin
  `{m : 2√(Nm) ∈ ℓ + [α, α+δ]}` is `{m : 4Nm ∈ [(ℓ+α)², (ℓ+α+δ)²]}` — lattice points near
  `4Nm = ℓ²`, `ℓ ≤ 2√(NM) = N^{0.7}`: the primal problem (involution once more).  Consecutive
  `m` have phase jumps `√(N/m) ≫ 1`, so the character is aliased in `m` and bins are not
  intervals.  Precision is also fatal for plain binning: total absolute dual mass is
  `≍ N^{3/4}P^{-1/4} = N^{0.68}`, so a phase error `δ` costs `δN^{0.68}`, forcing `δ ≤ N^{-1.68}`;
  only Taylor moments within a bin are viable.
* **This is exactly Li's mechanism.**  Li's table groups blocks by the residues of their phase
  polynomial's coefficients `q_j mod K^j` — i.e. by the character the block induces — and sums
  each group once via table moments.  "Group by character" is the right idea; Li already
  implements it in the 2-D `(a,b)` block coordinates.  The only open variant is the ray version:
  key rays by `(m₀ mod …, θ_{m₀} mod 1)` with a 1-parameter character `e(gθ)` instead of a
  degree-4 polynomial.  The obstacle there is that across neighbouring rays `θ` varies by
  `≍ √(N/m₀)·(relative step) ≫ 1`, so nearby rays do not share characters unless one Taylor-
  expands `2√(Nab)` in a 2-D `(a,b)` block — which returns to Li's polynomial keys.

## D. Reordering ("shuffling") the rays so neighbours have close phases

Sort the terms (or rays) by `θ_m = {2√(Nm)}`; then consecutive terms have tiny phase gaps, and a
group of consecutive terms can be summed with one character plus Taylor moments.

* **Sorting itself costs a pass over all terms.**  Any gain needs the permutation to be
  described *implicitly*, so that the groups can be enumerated without listing their members.
* **The implicit description is the primal problem.**  The phase is a rotation by `√m`, not by
  `m`: `{m : θ_m ∈ [α, α+δ]}` = `{m : 4Nm ≈ (ℓ+α)²}`, `ℓ ≤ N^{0.7}` (§C).
* **Locally it is a linear rotation, and that is the known method.**  On a block of `K`
  consecutive `m` near `m₀`, `2√(Nm) ≈ θ₀ + α(m − m₀) + β(m − m₀)² + …` with
  `α = √(N/m₀)`.  For a linear phase `αm`, the continued fraction of `α` gives the shuffle that
  makes neighbours close (three-distance theorem / Beatty-sum algorithms).  This is the
  Diophantine-approximation step of the `N^{1/3}` methods (Tao–Croot–Helfgott / Polymath
  "local linear approximation").  Its block length is capped by the curvature term:
  `β K² ≲ 1`.  Li's quartic tables are the higher-order version of the same shuffle (keys
  `q_j mod K^j`).
* **The coefficient breaks under the shuffle.**  `d_Q(m)` is arithmetic, so a phase-sorted
  group of `m` carries the sum of `d_Q` over a Beatty/arithmetic-progression-type set.  Summing
  `d` over such sets is again a divisor problem (in progressions), not a lookup.  On rays the
  `g`-part of the coefficient is absorbed, but the ray index `m₀` keeps an arithmetic weight.

So "shuffle so neighbouring phases are close" is a correct description of the Polymath/Li
mechanism.  The phase being `√m` rather than linear means the shuffle is only valid locally,
with block size set by curvature, and that is exactly where the `1/3 → 9/28` exponents come
from.  To go further, the shuffle would need to be valid over longer stretches than a Taylor
block — a non-local rearrangement adapted to `√m` — together with a fast way to sum `d_Q` over
the resulting sets.

## §E. What breaks across Taylor blocks (why a shuffle can't be reused)

Block of K consecutive m near m₀: phase 2√(Nm) ≈ θ₀ + α(m−m₀) + β(m−m₀)²,
α = √(N/m₀), β = −¼√N m₀^{-3/2}. Block length is capped by |β|K² ≲ 1.

* **Drift between blocks.** From one block to the next, α (mod 1) shifts by ≈ 2βK ~ 1/K.
* **Precision a shuffle needs.** The phase-sorted order of {jα}, j < K, is fixed by α only
  to precision ~1/K² (three-gap / Farey structure: the order changes whenever α passes a
  fraction a/q with q < K).
* **Numerics** (K = 400, 30 random α, fraction of adjacent pairs keeping their order after α → α+d):

  | K²·d | 0.1 | 1 | 10 | 400 (= d·K: 1) | 4000 |
  |---|---|---|---|---|---|
  | order kept | 0.993 | 0.917 | 0.611 | 0.433 | 0.439 |

  Random ≈ 0.5. So a drift of 1/K (one block step) scrambles the order completely.
* **Interpretation.** Each block needs its own shuffle; equivalently the best rational
  approximant of the slope moves to the next convex-hull vertex. With Ω(N^{1/3}) hull
  vertices this is exactly the N^{1/3} barrier.
* **Only escape = Li's mechanism.** Reuse needs blocks whose α agree mod 1 to ~1/K²
  (and β, γ… to their own precisions). Distant blocks can share that; neighbours can't.
  Keying tables on Taylor coefficients mod K^{-j} is precisely Darren Li's table.
* **Coefficient.** d_Q(m) is arithmetic in m, not in the shuffled index, so a reorder also
  destroys any multiplicative structure the weight had.

Verdict: the shuffle idea collapses to (Li's table) ∘ (hull walk); no new saving.

## §F. Blocks of blocks = B-process (the recursion lands back on the hyperbola sum)

Level 1: block at m₀ has slope α(m₀) = √(N/m₀). Block sum depends on α only mod 1.
Level 2: group blocks with α ≡ c (mod 1) to precision 1/K². Write α = n + c, n ∈ ℤ.
Then m₀ = N/(n+c)², and the block's base phase is 2√(N m₀) = 2N/(n+c). The integer part n
drops out of e(αj) exactly. So each bin c contributes

    (shared block sum Σ_j e(cj)·…) × Σ_n w_n e(2N/(n+c)),

i.e. the level-2 outer sum is the original hyperbola-type sum in n (length ~ √(N/m),
here N^{3/10}..N^{11/30}) with shift c. Level 3 would Poisson that back to the m side.
The hierarchy alternates between the two dual sums (the inverse-B involution of the
bespoke audit). Arranging blocks to suppress neighbour phase differences IS van der Corput
A/B iteration.

Gain is possible only from reuse across *different* c (and n): blocks whose
(θ₀ mod 1, α mod 1, β, …) all coincide to their precisions. Counting those coincidences is
the Bombieri–Iwaniec first/second spacing problem; doing it with keys mod K^j is Li's table.
Open, concrete question: does Li's cost formula with degree-d keys (or multiple levels)
improve below 9/28 as d grows, or does it saturate? That is the real 3/10 test.

## §G. Li's table at general Taylor degree d: it saturates at 9/28

Script: `notes/old_notes/q1_q2_scripts/li_degree_d.py`. Model (worst, diagonal band a ~ b ~ √X;
shell X = N^x; block length K = N^k): scaled coefficient A_j = √N X^{(1-j)/2} K^j;
key choices per coordinate min(K^j, 1+A_j); table T = Σ_{j≤d} min(jk, a_j⁺); queries x − k;
residual a_{d+1} ≤ 0; each shell may instead be enumerated at cost x; balance against
L = N^{(1-m)/2}. Reproduces Li: K = N^{-1/22}X^{5/22}, shell cost (17x+1)/22, total 9/28.

| d | Li table | ideal (polylog per block, no table) | (d+3)/(2(2d+3)) |
|---|---|---|---|
| 3 | 0.3335 | 0.3335 | 1/3 |
| 4 | 0.3215 | 0.3183 | 7/22 |
| 5 | 0.3215 | 0.3077 | 4/13 |
| 6 | 0.3215 | **0.3000** at m = 0.400 | **3/10** |
| 7 | 0.3215 | 0.2943 | 5/17 |
| 8 | 0.3215 | 0.2895 | 11/38 |

**Saturation.** At the top shells x ≥ 6/19 the 5th coefficient is already below 1 at Li's
optimal K, so more degrees add nothing. The binding cost is the full residue set of the first
three coordinates, K^{1+2+3} = K^6. Making K larger to cut queries blows this up.

**What 3/10 needs (ideal column).** Block-count-only bound: degree-d blocks have
k ≤ (dx − 1)/(2(d+1)), cost ((d+2)x + 1)/(2(d+1)); balancing with L gives m = d/(2d+3),
exponent (d+3)/(2(2d+3)). d = 6 gives exactly 3/10 at m = 2/5 — the M = N^{2/5} the ThreeTen
ledger already uses. Concretely: N^{3/10} blocks of length K = N^{1/10}, degree-6 phase, each
evaluated in amortized N^{o(1)}.

**The gap.** At that point a_j = 0.7 − j/10, and the key space Π_j min(K^j, A_j) has size
N^{0.1+0.2+0.3+0.3+0.2+0.1} = N^{1.2}, against N^{0.3} queries. A full table is hopeless;
what's needed is a multipoint evaluator for {Σ_{t<K} w(t) e(θ·(t,t²,…,t⁶))} at N^{0.3} points θ
that lie (mod 1) on the 2-parameter surface θ(a,B) — not at arbitrary points.
Known tools: NUFFT costs ~ grid size (= the table again); Hiary-type iterated
Poisson/normalisation is polylog for degree 2 and sub-table for small-cubic degree 3 only.

## §H. 2-D blocks, the zeta analogy, and the missing symmetry

Script: `notes/old_notes/q1_q2_scripts/li_2d_blocks.py` (K×K blocks in (a, b), bivariate Taylor degree d,
e+1 monomials of degree e, keys min(K^e, A_e) each, queries X/K²).

| d | 2-D Li-type table | 2-D ideal (polylog per block) = 2/(d+3) |
|---|---|---|
| 3 | 1/3 | 1/3 |
| 4 | 0.3262 (worse than 9/28) | **2/7 ≈ 0.286** at m ≈ 3/7 |
| 5 | 0.3262 | 1/4 |

So two "ideal" routes reach 3/10: 1-D blocks of degree 6 (§G), or 2-D blocks of degree 4.
Both need polylog evaluation of polynomial exponential sums of degree ≥ 4. Tables can't do it
(the 2-D table is worse than Li's 1-D one).

**Zeta analogy.** For Riemann–Siegel, Σ_{n≤√t} n^{-it}, the same ideal bookkeeping gives
t^{1/(d+1)}. Degree 2 (Hiary's polylog theta algorithm) gives 1/3; Hiary's cubic algorithm
only handles a *small* cubic coefficient (c ≤ K^{μ−3}) and gives 4/13, not the ideal 1/4.
That 4/13 has stood since 2011. Our 3/10 target needs degree 4 (2-D) or 6 (1-D) — well past
the frontier where even general cubic sums have no fast algorithm. (Cai–Chen–Lipton–Lu,
arXiv:1005.2632: multivariate degree ≥ 3 sums mod N are #P-hard in general; not our setting,
but consistent with the picture that degree 2 is special.)

**Why degree 2 is special, and why the square-root family doesn't inherit it.**
Theta recursion = Poisson + two translations: the linear coefficient mod 1 *and* the quadratic
coefficient mod 1 (e(n²·integer) = 1). Together these generate SL₂(ℤ), which shrinks the length
geometrically.

Our blocks are exactly the family G = {Σ_b e(λ√b + βb)}. Poisson maps it to
{Σ_ℓ e(c/(ℓ − β))} with c = λ²/4, and Poisson of that maps back to G (λ' = −2√c). So the
family *is* closed under Poisson, and β is translatable mod 1. But the curvature ratio inverts:
if the b-sum has f'' ≍ ρ = λ/(4B^{3/2}) < 1, the dual has f'' ≍ 1/ρ > 1, and there is **no
translation of the curvature** (e(c/ℓ) has no periodicity in c). The recursion stalls after one
step. Taylor-expanding to restore polynomial periodicity is exactly Li's table, with the K^6
cost of §G.

**Status of the 3/10 balanced region.** Every route tried (rays, ratio bands, product+character,
shuffles, blocks of blocks, higher-degree tables, 2-D blocks) reduces either to Li's 9/28 table
or to a fast evaluator for degree ≥ 4 exponential sums / a curvature symmetry for the
square-root family. The latter would be a new result in computational number theory (it would
very likely also improve Hiary's 4/13 for ζ). 9/28 is the best exponent supported by known
primitives.

## §I. Natural coordinates on the key surface: which keys move fast, which crawl

Script: `notes/old_notes/q1_q2_scripts/block_key_moves.py` (N = 10^30, a = B = 10^6 = N^{1/5},
K = 10^3 = N^{1/10}, exact Taylor coefficients c_j of 2√(N a (B+t)) via mpmath).

Exact form: c_j = λ · binom(1/2, j) · h^j with λ = 2√(N a B), h = 1/B. So the key is
θ = λ·v(h) mod 1 with v(h) = (binom(1/2,j) h^j)_j: for a fixed block position B, the keys of all
rows lie on one straight line through the 6-torus, parametrised by λ.

"Cells moved" in coordinate j (cell = 1/K^j) by natural moves:

| move | θ₁ | θ₂ | θ₃ | θ₄ | θ₅ | θ₆ | θ₇ |
|---|---|---|---|---|---|---|---|
| next row a → a+1 | 0.06 | 31 | 6·10⁴ | 39 | 0.03 | 2·10⁻⁵ | 2·10⁻⁸ |
| block start B → B+1 | 0.3 | 470 | 3·10⁵ | 270 | 0.25 | 2·10⁻⁴ | 2·10⁻⁷ |
| next block B → B+K | 190 | 2·10⁵ | 3·10⁸ | 3·10⁵ | 250 | 0.2 | 2·10⁻⁴ |

Low coordinates (j ≤ 3–4) wrap many times per step: their cell is effectively random.
High coordinates (j ≥ 5) crawl: they stay in one cell for many rows. Scaling: per row step,
coordinate j moves ≈ N^{0.5−0.1j} cells once it stops wrapping.

Search over all combined moves |δa|, |δB| ≤ 150 (90 000 moves) for one that is slow in θ₁ and
θ₂ simultaneously: none, consistent with chance (expected ≈ 0.03). No hidden slow direction.

Consequence for a "natural" table: share the slow coordinates across rows, handle the fast ones
by an algorithm valid for arbitrary values. Fast-for-arbitrary-values exists only for degree ≤ 2
(Hiary). Here θ₃, θ₄ are fast (scrambled, and large: θ₃K³ ≈ N^{0.4}), so the split needs an
arbitrary-coefficient quartic evaluator. Making θ₃ slow forces K ≤ N^{1/30}, i.e.
N^{0.367} blocks, worse than 9/28. And per slow key, a table over the fast coordinates is the
full table again.
