# The cut-to-dual interface: the two partitions are indexed by the same rationals, but cut at different values

**Status.** §1 verifies the circularity diagnosis of
[4-15_polynomial_weight_extension.md](4-15_polynomial_weight_extension.md) §8.5
independently, and finds it tight. §§2–3 are new: an exact identification of the Farey
index set with the B-process stationary-frequency index set, and a quantitative
inconsistency between the two cutoffs that has to be resolved before any cut-to-dual
identity can be true. §4 says plainly what this does not give. No Lean was written and no
build was run. Numerics use the validated transcription in
[correction_region_scripts/](correction_region_scripts/).

Terminology, since the two sides use different vocabularies for the same objects:

- A **Farey pair** `F = ((a₁,b₁),(a₂,b₂))` with `a₁b₂ = a₂b₁ + 1`. Its **mediant** is
  `(a₃,b₃) = (a₁+a₂, b₁+b₂)`, and `D = a₃b₃` (`Farey.D`). A node localises the hyperbola arc
  whose slope `y/x` lies between `a₂/b₂` and `a₁/b₁`, which brackets `a₃/b₃`.
- A **B-process stationary point**: in `Σ_x x·e(−jN/x)`, the phase `f(x) = −jN/x` has
  `f'(x) = jN/x²`, and the Poisson/van der Corput step picks out integers `k` with
  `jN/x² = k`. The **stationary point** of the mode `(j,k)` is `x* = √(jN/k)`, where the
  hyperbola's slope is `N/x*² = k/j`.

Both sides are therefore indexed by a rational approximating the local slope of the
hyperbola. §2 says the indexing is the *same* rational.

---

## 1. The circularity is real, and the `A` versus `⌊√x̄⌋` mismatch does not rescue it

§8.5's limitation paragraph is correct. Working the substitution explicitly, with
`R_A(v) = Σ_{x≤A} Σ_{y ≤ v/x}(v − xy)` the partial first Riesz mean and
`A = ⌊√x₊⌋`:

(8.14) is `𝒞 = 2R_A(x̄) + E + D_sm(N,H)`, where
`E = −x̄²H_A + x̄A − A(A+1)/12 − Var(X)H_A − c(A²)` is explicit. The smoothing identity is
`R(x̄) = S_smooth + 𝒞`. The hyperbola trick at the root-half cutoff is
```
R(v) = 2·R_{⌊√v⌋}(v) − Box(v),        Box(v) = ⌊√v⌋²·v − (Σ_{x≤⌊√v⌋} x)²,
```
with `Box` in closed form. Substituting both:
```
2·R_{⌊√x̄⌋}(x̄) − Box(x̄)  =  S_smooth + 2·R_A(x̄) + E + D_sm.
```
If `A = ⌊√x̄⌋` the two Riesz means cancel identically and what is left,
```
−Box(x̄) − E  =  S_smooth + D_sm,
```
contains no Riesz mean at all. It is a true identity, and it computes `S_smooth`, which the
dual side could already compute. Nothing about the target survives. This is the same shape
as the `3/10` obstruction `Corr = S − R_Y`
([3-10_and_4-15_correction_region_cost.md](3-10_and_4-15_correction_region_cost.md) §2.1):
in both cases the correction, once transformed, reproduces the quantity whose computation it
was supposed to enable.

**Does the cutoff mismatch help?** `A = ⌊√x₊⌋` with `x₊ = (s+L)²`, so `A = ⌊s+L⌋`, whereas
`√x̄ ≈ s`. At the target scales `H ≍ N^{2/5}` and `L = H/(4√N)`, we get
`L ≍ N^{-1/10} < 1`, so `A` and `⌊√x̄⌋` differ by at most one. The residual is therefore at
most a single column,
```
R_A(x̄) − R_{⌊√x̄⌋}(x̄) = Σ_{y ≤ x̄/A}(x̄ − Ay)   (one column, closed form),
```
which is `O(1)` work to evaluate exactly. So the mismatch is explicitly computable and
**does not break the cancellation**. The circularity is tight. Any route through (8.14)
must do what §8.5's last paragraph says — split `R_A(x̄)` by the frontier and represent the
high part some other way — and that is what §§2–3 are about.

---

## 2. The two index sets are the same, exactly

> **Lemma 2.1 (the AM–GM equality case is the stationary point).** Let `(a₃,b₃)` be the
> mediant, `D = a₃b₃`. On the hyperbola `xy = n`, the mediant functional
> `r = t + s = a₃x + b₃y` attains its minimum `2√(Dn)` exactly at
> ```
> x* = √(b₃n/a₃),     y* = √(a₃n/b₃),      slope y*/x* = a₃/b₃,
> ```
> and this is precisely the B-process stationary point of the dual mode `(j,k) = (b₃,a₃)`.
> *Proof.* `r² − 4D·xy = (a₃x − b₃y)²` (Lemma 3.1 of the companion note), so on `xy = n` the
> minimum of `r` is `2√(Dn)`, attained iff `a₃x = b₃y`, i.e. iff `y/x = a₃/b₃`. The mode
> `(j,k)` is stationary where `N/x² = k/j`, i.e. at slope `k/j`; with `(j,k) = (b₃,a₃)` these
> coincide. Then `t* + s* = a₃x* + b₃y* = √(a₃b₃n) + √(a₃b₃n) = 2√(Dn)`. ∎

So the AM–GM inequality I filed as an "optional" band evaluator is the same statement as
"the dual mode `(b₃,a₃)` is stationary at the node's mediant tangency point". Under the
identification
```
(j, k) = (b₃, a₃),        D = a₃b₃ = j·k,
```
the Farey node's defining datum and the dual mode's defining datum are the same pair.

Three facts make this an identification of index *sets*, not just a formula:

1. **The map node → mediant is a bijection onto coprime pairs.** By Stern–Brocot every
   positive rational occurs exactly once as a mediant. Measured over the retained forest at
   `N = 10^14`: 28 512 branch nodes, 28 512 distinct mediants, all coprime, no duplicates.
2. **The stationary point of mode `(b₃,a₃)` lies inside the node whose mediant is
   `(a₃,b₃)`.** Checked in the node's own `(t,s)` rectangle: 8 920 of 8 920 nodes at
   `N = 10^10, 10^12, 10^14`, with `|t*+s* − 2√(Dn)|` at float noise (`< 5·10^-7`).
3. **The branch polygon's diagonal is the integer tangent line at that stationary point.**
   Measured `max(A,B) − 2√(Dn) ∈ [−0.997, 0.165]` over the same nodes, where
   `A = u₄+v₄+c₁+c₂`, `B = u₄+1+v₅+c₁+c₂`. This is the content of (2.3) of
   [4-15_paired_rectangle_spine_drift.md](4-15_paired_rectangle_spine_drift.md); the point
   here is *which* dual mode that intercept belongs to.

> **Lemma 2.2 (the dual cutoff is a cutoff on `jk`).** The mode count (8.12) is
> `K_X + (N/X²)K_X²` with `K_X ≪ (X/H)(log N)²`. Its dominant term is
> `(N/X²)K_X² ≪ N/H²·(log N)^4`, and it arises because a mode `(j,k)` surviving on the
> dyadic block `X` has `k ≍ jN/X²`, hence
> ```
> j·k ≍ j²N/X² ≤ K_X²·N/X² ≪ (N/H²)(log N)^4.
> ```
> So the retained dual modes are exactly the pairs with `jk ≲ N/H²·polylog`, and
> `N/H² = P*` is the *same* parameter as the Farey frontier's.

That the two counts are both `N^{1/5} polylog` is therefore not a coincidence: both sides are
counting coprime pairs with product below `P* = N/H²`. The number of coprime `(a,b)` with
`ab ≤ P*` is `(6/π²)·P*·log P* + O(P*)`, which is (8.13).

---

## 3. But the two cutoffs are not the same cutoff, and the gap is large

Here is the problem the index identification exposes, and it is the thing I would fix first.

- The **dual** side cuts on `jk = D ≲ P*` (Lemma 2.2).
- The **Farey** frontier (`Sladkey/LowProductCutoff.lean`, `lowProductPath`, and
  [4-15_spine_length_charge.md](4-15_spine_length_charge.md) §7) cuts on
  `m(F) = min(F.p, F.q) ≤ P*`.

Under the identification these are different cutoffs on the same index set, and they differ
by much more than a constant. Retained branch-node counts, same forest, same `P*`:

| `N` | `P*` | `min(p,q) ≤ P*` | `max(p,q) ≤ P*` | `D ≤ P*` | retained with `D > P*` |
|---|---|---|---|---|---|
| `10^10` | 100 | 827 | 259 | 80 | 840 / 920 = 91.3 %, max `D/P*` 8.6 |
| `10^12` | 251 | 4 342 | 788 | 269 | 5 328 / 5 597 = 95.2 %, max `D/P*` 16.7 |
| `10^14` | 631 | 20 059 | 2 344 | 857 | 27 655 / 28 512 = 97.0 %, max `D/P*` 32.3 |

So at `N = 10^14` the Farey frontier retains about 23 times as many nodes as the dual cutoff
does, and 97 % of retained nodes carry a mediant whose product is beyond the dual cutoff.
Growth rates confirm these are different exponents, not different constants: the
`min(p,q) ≤ P*` count tracks the spine charge `N^{1/6}√P* polylog = N^{4/15+o(1)}`, while the
`D ≤ P*` count tracks `P* log P* = N^{1/5+o(1)}` — exactly the dual mode count.

Two consequences.

**(a) The identity cannot be a term-by-term matching of cut subtrees to dual modes.** Under
the current frontier there are `≍ N^{4/15}` frontier cut points and only `≍ N^{1/5}` dual
modes. The dual expansion represents the *aggregate* contribution of the cut subtrees, so
there is no contradiction — but it does mean the missing theorem cannot be proved by pairing
up pieces. It has to be an aggregate identity, and its boundary terms live on the symmetric
difference of the two cutoff surfaces `{min(p,q) ≈ P*}` and `{D ≈ P*}`, which by the table
above is most of the retained forest.

**(b) Restating the frontier on `D` makes the two partitions tile, and three independent
lines now ask for that.** With the frontier on `D ≤ P*`:

1. the retained set is `≍ P* log P*` nodes, matching the dual mode count, so the cut set is
   exactly the complement of the dual's index range — the two partitions tile on the shared
   index;
2. the paired band width and split displacement become `O(1)` with constant 2
   ([3-10_and_4-15_correction_region_cost.md](3-10_and_4-15_correction_region_cost.md)
   §3.6, where the `min(p,q)` frontier gives a width growing like `√(D/P*)`);
3. the spine survival bound already in use, `D ≤ 0.62 N^{1/3}` ((2.2) of the drift note), is
   itself stated on `D`.

**The catch, stated plainly so it is not mistaken for a free improvement.** A `D`-frontier
drops the retained node count from `N^{4/15}` to `N^{1/5}`, which *looks* like a better
low-side cost. It is not a gain: `D = p + q + K` grows quadratically along a smaller-product
spine (`√D ≈ √p + √q`, so `q_k ≈ k²m` after `k` steps), so a `D`-frontier truncates every
spine after `≈ √(P*/m)` steps instead of letting it run to its certified fallback. The
contribution of the larger cut subtrees moves to the high side, and the high side is exactly
where §8.5's kink obstruction lives. Whether the existing survival-to-fallback machinery
even applies under a `D`-frontier is a separate question I have not checked — §5.2.1 of the
spine note derives the low-head scale hypotheses from `m ≤ P`, not from `D ≤ P`. So this is
a reconciliation proposal with a cost to be accounted, not a shortcut.

---

## 4. What this does not give

- **It is not the missing identity.** §§2–3 identify the index sets and expose a cutoff
  inconsistency. The theorem §8.5 asks for — the high-`m(F)` residual of the Farey
  decomposition equals a specified dual sum with correct multiplicities, boundary terms and
  error bounds — remains unproved, and nothing here bears on multiplicities or on the
  nonstationary and endpoint terms.
- **It does not touch the kink obstruction.** §1's circularity survives every frontier
  choice. Lemma 2.1 tells you which dual mode a node's tangent line belongs to; it says
  nothing about whether the root-half Riesz mean's high part is dually computable.
- **The numerics are small.** `N ≤ 10^14`, far below the thresholds used in the root and
  head certificates. The bijection in 2.1(1) is Stern–Brocot and needs no numerics; 2.1(2)
  and 2.1(3) and the §3 table are measurements.
- **Lemma 2.2 is a reading of (8.12), not a new estimate.** It reorganises the note's own
  count to exhibit `jk` as the cutoff parameter. The underlying B-process count is still
  subject to (8.13)'s caveats: endpoint terms, nonstationary integrals, certified amplitudes
  and bit complexity.

---

## 5. Suggested next steps

1. **Decide the frontier parameter.** Either restate `lowProductPath` on `D` and redo the
   spine charge and the low-head scale hypotheses (§5.2.1 of the spine note) under `D ≤ P*`,
   or keep `min(p,q) ≤ P*` and account explicitly for the symmetric-difference boundary
   terms in §3(a). This is a prerequisite for the cut-to-dual identity, not an optimisation,
   because the two sides currently cut at different places on the same index set.
2. **Then attempt the identity on the shared index.** With the frontier on `D`, the
   statement to aim at is: the contribution of nodes with `D > P*` equals the dual sum over
   modes `(j,k)` with `jk > P*`, plus boundary terms at `jk ≍ P*`. Lemma 2.1 supplies the
   term-by-term geometric anchor (each node's tangent line is the stationary point of its
   own mode), which is what a stationary-phase argument needs.
3. **`mediant_sq_sub_four_D_H`** (companion note §5) is now worth more than when I filed it
   as optional: it is the Lean form of Lemma 2.1's equality case. Still cheap and
   unconditional.
4. The intra-state gap lemma remains low priority.
