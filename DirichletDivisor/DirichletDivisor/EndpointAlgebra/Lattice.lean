module

public import DirichletDivisor.EndpointAlgebra.Coefficients

set_option linter.style.whitespace false

@[expose] public section

open Finset

namespace DirichletDivisor
namespace EndpointAlgebra

/-!
# The full-range endpoint evaluator, with exact band subtraction

This is the formal interface of §8 of `notes/old_notes/3-10_endpoint_pairing_all_orders.md`:
the off-band endpoint sum is the **full** lattice sum over every positive `k` minus
a finite correction over the transition band, with no artificial truncation
`[K₀, K₁]` anywhere.

The index convention matches the source. `ColumnPoisson.gcol_poisson` is a `HasSum`
over `fun k : ℕ => ... (k+1)` — that is, over every positive integer, with no
product cutoff — so `pairTerm x m k` below is the row `k+1`, and `tsum` over `k : ℕ`
is the full Poisson domain. The conditions `k ≥ Qn` (interior stationary dual) and
`nk ≤ M_prod` (bounded stationary symbol) are *not* truncations of this domain.

What is proved here is exact and unconditional:

* `tsum_offBand` : off-band `=` full `-` band, for any summable family.
* `tsum_offBand_order` : the same at order `j`, as the finite coefficient
  combination `∑_m C m * (S m - band m)`.
* `pairTerm_one_eq` : the algebraic identity behind the `m = 1` case.

What is *assumed*, as explicit `Summable` hypotheses: that each full-range lattice
sum converges. Supplying those — from the cotangent closed form for `m = 1` and
Hurwitz zeta for `m ≥ 2`, together with the integer-resonance regularization
`S_m^reg(M) = (1+(-1)^m) ζ(m) - M^{-m}` and `S_1^reg(M) = -1/M` — is the next
analytic module, not this one. Keeping them as hypotheses is deliberate: a theorem
that assumed them is useful infrastructure, and it is honest about what is still
owed.

`m = 1` is the interesting case, and `pairTerm` is built paired for that reason.
Each half of the first-order term behaves like `∓1/k` and diverges on its own; only
the pair converges, as `pairTerm_one_eq` shows by exhibiting it as
`2x / (x² - k²) = O(k^{-2})`. That is the algebraic shadow of the fact that the
minus-pairing diverges at `m = 1` while the plus-pairing converges, which is what
forces the sign at order zero.
-/

/-- The paired lattice summand of order `m`, for the Poisson row `k+1`.

The two terms are the contributions of the two phase derivatives `D₊ = x - k` and
`D₋ = x + k`; by `Coefficients.Q_add_eq_sum` they carry the *same* coefficient. -/
noncomputable def pairTerm (x : ℂ) (m k : ℕ) : ℂ :=
  ((x - ((k : ℂ) + 1))⁻¹) ^ m + ((x + ((k : ℂ) + 1))⁻¹) ^ m

/-- `f` with the finite transition band `B` zeroed out. -/
def offBand (B : Finset ℕ) (f : ℕ → ℂ) : ℕ → ℂ := fun k => if k ∈ B then 0 else f k

/-- `f` restricted to the finite transition band `B`. -/
def onBand (B : Finset ℕ) (f : ℕ → ℂ) : ℕ → ℂ := fun k => if k ∈ B then f k else 0

lemma summable_onBand (B : Finset ℕ) (f : ℕ → ℂ) : Summable (onBand B f) :=
  summable_of_ne_finset_zero (s := B) (by intro b hb; simp [onBand, hb])

lemma tsum_onBand (B : Finset ℕ) (f : ℕ → ℂ) :
    ∑' k, onBand B f k = ∑ k ∈ B, f k := by
  rw [tsum_eq_sum (s := B) (by intro b hb; simp [onBand, hb])]
  refine Finset.sum_congr rfl ?_
  intro k hk
  simp [onBand, hk]

lemma summable_offBand (B : Finset ℕ) (f : ℕ → ℂ) (hf : Summable f) :
    Summable (offBand B f) := by
  have heq : offBand B f = fun k => f k - onBand B f k := by
    funext k
    by_cases hk : k ∈ B <;> simp [offBand, onBand, hk]
  rw [heq]
  exact hf.sub (summable_onBand B f)

/-- **Exact band subtraction.**

The off-band sum is the full sum minus the finite band sum. This is the clean way
to avoid an artificial `[K₀, K₁]`: the band enters only as an explicit finite
correction to a sum over the whole Poisson domain. -/
theorem tsum_offBand (B : Finset ℕ) (f : ℕ → ℂ) (hf : Summable f) :
    ∑' k, offBand B f k = (∑' k, f k) - ∑ k ∈ B, f k := by
  have hoff : Summable (offBand B f) := summable_offBand B f hf
  have hon : Summable (onBand B f) := summable_onBand B f
  have hadd : ∑' k, offBand B f k + ∑' k, onBand B f k = ∑' k, f k := by
    rw [← hoff.tsum_add hon]
    refine tsum_congr ?_
    intro k
    by_cases hk : k ∈ B <;> simp [offBand, onBand, hk]
  rw [tsum_onBand B f] at hadd
  linear_combination hadd

/-- Exchanging a finite sum with a `tsum`.

Proved here by induction on the `Finset`, so that this module depends only on
`Summable.tsum_add` and `summable_sum`. -/
lemma tsum_finsetSum (g : ℕ → ℕ → ℂ) (s : Finset ℕ) :
    (∀ i ∈ s, Summable (g i)) →
      ∑' k, (∑ i ∈ s, g i k) = ∑ i ∈ s, ∑' k, g i k := by
  induction s using Finset.induction_on with
  | empty =>
    intro _
    simp
  | @insert i s hi ih =>
    intro hg
    have hgi : Summable (g i) := hg i (Finset.mem_insert_self i s)
    have hgs : ∀ j ∈ s, Summable (g j) := fun j hj =>
      hg j (Finset.mem_insert_of_mem hj)
    have hsum : Summable (fun k => ∑ j ∈ s, g j k) := summable_sum hgs
    calc ∑' k, (∑ j ∈ insert i s, g j k)
        = ∑' k, (g i k + ∑ j ∈ s, g j k) := by
          refine tsum_congr ?_
          intro k
          rw [Finset.sum_insert hi]
      _ = (∑' k, g i k) + ∑' k, (∑ j ∈ s, g j k) := hgi.tsum_add hsum
      _ = (∑' k, g i k) + ∑ j ∈ s, ∑' k, g j k := by rw [ih hgs]
      _ = ∑ j ∈ insert i s, ∑' k, g j k := by rw [Finset.sum_insert hi]

/-- **The full-range evaluator, order by order.**

The off-band order-`j` endpoint sum is the finite coefficient combination of the
full-range lattice sums, each corrected by its finite band sum. The coefficients
`C` are the `Cf` of `Coefficients.Q_add_eq_sum`, evaluated at the endpoint; the
range `n` is `2j+2`, within which `Cf_support` confines them to
`j+1 ≤ m ≤ 2j+1`.

No `K₀`, no `K₁`: every `k ≥ 1` is in the `tsum`, and the band is subtracted
explicitly.

The `m = 0` term has to be excluded from the summability hypothesis, and cannot
simply be assumed away: `pairTerm x 0 k = 2` for every `k`, so it is *not* summable
and a hypothesis `∀ m ∈ range n, Summable (pairTerm x m)` would be unsatisfiable,
making the theorem vacuous. It is harmless because the coefficient vanishes —
`Cf_right_zero` gives `Cf d A x v j 0 = 0` — so `hC0` is exactly what the
application supplies. -/
theorem tsum_offBand_order (C : ℕ → ℂ) (x : ℂ) (n : ℕ) (B : Finset ℕ)
    (hC0 : C 0 = 0)
    (hsum : ∀ m ∈ range n, m ≠ 0 → Summable (pairTerm x m)) :
    ∑' k, offBand B (fun k => ∑ m ∈ range n, C m * pairTerm x m k) k
      = ∑ m ∈ range n, C m * ((∑' k, pairTerm x m k) - ∑ k ∈ B, pairTerm x m k) := by
  have hptwise : ∀ k,
      offBand B (fun k => ∑ m ∈ range n, C m * pairTerm x m k) k
        = ∑ m ∈ range n, C m * offBand B (pairTerm x m) k := by
    intro k
    by_cases hk : k ∈ B <;> simp [offBand, hk]
  have hsummable : ∀ m ∈ range n,
      Summable (fun k => C m * offBand B (pairTerm x m) k) := by
    intro m hm
    by_cases hm0 : m = 0
    · subst hm0
      simp [hC0]
    · exact (summable_offBand B (pairTerm x m) (hsum m hm hm0)).mul_left (C m)
  calc ∑' k, offBand B (fun k => ∑ m ∈ range n, C m * pairTerm x m k) k
      = ∑' k, ∑ m ∈ range n, C m * offBand B (pairTerm x m) k := tsum_congr hptwise
    _ = ∑ m ∈ range n, ∑' k, C m * offBand B (pairTerm x m) k :=
        tsum_finsetSum _ _ hsummable
    _ = ∑ m ∈ range n, C m * ∑' k, offBand B (pairTerm x m) k := by
        refine Finset.sum_congr rfl ?_
        intro m _
        exact tsum_mul_left
    _ = ∑ m ∈ range n, C m * ((∑' k, pairTerm x m k)
          - ∑ k ∈ B, pairTerm x m k) := by
        refine Finset.sum_congr rfl ?_
        intro m hm
        by_cases hm0 : m = 0
        · subst hm0
          simp [hC0]
        · rw [tsum_offBand B (pairTerm x m) (hsum m hm hm0)]

/-- The first-order pair, in the form that shows why it converges.

Each half is `O(k^{-1})` and diverges when summed alone; the pair is `O(k^{-2})`.
This is the algebraic content of the fact that the *minus*-pairing diverges at
`m = 1`, which forces the plus sign at order zero. -/
lemma pairTerm_one_eq (x : ℂ) (k : ℕ) (hp : x - ((k : ℂ) + 1) ≠ 0)
    (hm : x + ((k : ℂ) + 1) ≠ 0) :
    pairTerm x 1 k = 2 * x / (x ^ 2 - ((k : ℂ) + 1) ^ 2) := by
  have hfac : x ^ 2 - ((k : ℂ) + 1) ^ 2
      = (x - ((k : ℂ) + 1)) * (x + ((k : ℂ) + 1)) := by ring
  simp only [pairTerm, pow_one]
  rw [hfac]
  field_simp
  ring

end EndpointAlgebra
end DirichletDivisor
