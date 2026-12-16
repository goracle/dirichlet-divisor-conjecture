module

public import DirichletDivisor.FrequencyLocalized.Hyperbola
public import Mathlib.NumberTheory.Divisors

@[expose] public section

set_option linter.style.whitespace false

/-!
# The local correction lives on `≤ 2L + 1` integers (`3-10_conditional_case.md` (2.2)–(2.3))

`corrSum` (in `Hyperbola.lean`) is indexed by divisor pairs `(a, b)`.  Grouping pairs by
their product `m = ab`:

* `corrSum_eq_window` : `Corr = Σ_{m ∈ W} d_{Y,X}(m) · E(N - m)`, where
  `W = {m : |N - m| < L}` and `d_{Y,X}(m) = #{(a, b) : a ≤ Y, b ≤ X, ab = m}`;
* `card_window_le`    : `#W ≤ 2L + 1`.

So the correction needs the divisor data of at most `2L + 1` integers — one factorization
each (Lenstra–Pomerance), which is the `hcorr` cost model of `Conditional.lean`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset MeasureTheory

/-- The correction window `W = {m ≤ ⌊N + L⌋₊ : |N - m| < L}`. -/
noncomputable def window (N L : ℝ) : Finset ℕ :=
  (range (⌊N + L⌋₊ + 1)).filter (fun m => |N - (m : ℝ)| < L)

/-- Restricted divisor-pair count `d_{Y,X}(m) = #{(a, b) ∈ [1,Y] × [1,X] : ab = m}`. -/
def dYX (Y X m : ℕ) : ℕ :=
  ((Icc 1 Y ×ˢ Icc 1 X).filter (fun p => p.1 * p.2 = m)).card


/-- Every restricted divisor pair is a member of the full divisor
antidiagonal. Thus the restricted fiber count is at most the ordinary
divisor-pair count, which is exactly tau(m). -/
theorem dYX_le_divisorsAntidiagonal_card (Y X m : ℕ) :
    dYX Y X m ≤ (m.divisorsAntidiagonal).card := by
  unfold dYX
  apply Finset.card_le_card
  intro p hp
  have hp' := Finset.mem_filter.mp hp
  have hpair := Finset.mem_product.mp hp'.1
  have ha : p.1 ≠ 0 := by
    have h := (Finset.mem_Icc.mp hpair.1).1
    omega
  have hb : p.2 ≠ 0 := by
    have h := (Finset.mem_Icc.mp hpair.2).1
    omega
  have hm : m ≠ 0 := by
    intro hm
    have hzero : p.1 * p.2 = 0 := by rw [hp'.2, hm]
    exact (Nat.mul_ne_zero ha hb) hzero
  exact Nat.mem_divisorsAntidiagonal.mpr ⟨hp'.2, hm⟩

/-- The divisor antidiagonal is in bijection with the ordinary divisor
set via its first coordinate, so the restricted fiber is bounded by tau(m). -/
theorem dYX_le_divisor_card (Y X m : ℕ) :
    dYX Y X m ≤ (m.divisors).card := by
  calc
    dYX Y X m ≤ (m.divisorsAntidiagonal).card :=
      dYX_le_divisorsAntidiagonal_card Y X m
    _ = (m.divisors).card := by
      rw [← Nat.map_div_right_divisors]
      simp

theorem mem_window {N L : ℝ} {m : ℕ} (hm : m ∈ window N L) : |N - (m : ℝ)| < L := by
  unfold window at hm
  exact (mem_filter.mp hm).2

/-- Real-valued form of the restricted-to-full divisor fiber bound. -/
theorem dYX_le_divisor_card_real (Y X m : ℕ) :
    (dYX Y X m : ℝ) ≤ ((m.divisors).card : ℝ) := by
  exact_mod_cast dYX_le_divisor_card Y X m

/-- Every correction pair has its product in the window. -/
theorem prod_mem_window (N L : ℝ) (Y X : ℕ) :
    ∀ p ∈ (Icc 1 Y ×ˢ Icc 1 X).filter (fun p => |N - ((p.1 * p.2 : ℕ) : ℝ)| < L),
      p.1 * p.2 ∈ window N L := by
  intro p hp
  have hlt : |N - ((p.1 * p.2 : ℕ) : ℝ)| < L := (mem_filter.mp hp).2
  have hup : ((p.1 * p.2 : ℕ) : ℝ) < N + L := by
    have := (abs_lt.mp hlt).1
    linarith
  have hle : p.1 * p.2 ≤ ⌊N + L⌋₊ := Nat.le_floor hup.le
  unfold window
  rw [mem_filter, mem_range]
  exact ⟨Nat.lt_succ_of_le hle, hlt⟩

/-- On the window, the fiber of the correction filter over `m` is the full divisor-pair
fiber. -/
theorem card_fiber (N L : ℝ) (Y X m : ℕ) (hm : m ∈ window N L) :
    (((Icc 1 Y ×ˢ Icc 1 X).filter (fun p => |N - ((p.1 * p.2 : ℕ) : ℝ)| < L)).filter
      (fun p => p.1 * p.2 = m)).card = dYX Y X m := by
  have hmW := mem_window hm
  unfold dYX
  rw [Finset.filter_filter]
  congr 1
  apply Finset.filter_congr
  intro p _
  constructor
  · intro hp
    exact hp.2
  · intro hp
    refine ⟨?_, hp⟩
    rw [hp]
    exact hmW

/-- **Grouping by product.**  `Corr = Σ_{m ∈ W} d_{Y,X}(m) E(N - m)`. -/
theorem corrSum_eq_window (ψ : Measure ℝ) (L N : ℝ) (Y X : ℕ) :
    corrSum ψ L N Y X = ∑ m ∈ window N L, (dYX Y X m : ℝ) * defect ψ (N - (m : ℝ)) := by
  unfold corrSum
  rw [← Finset.sum_fiberwise_of_maps_to' (prod_mem_window N L Y X)
    (fun m : ℕ => defect ψ (N - (m : ℝ)))]
  refine Finset.sum_congr rfl (fun m hm => ?_)
  rw [Finset.sum_const, nsmul_eq_mul, card_fiber N L Y X m hm]

/-- **Window size.**  `#W ≤ 2L + 1` (for `N ≥ 0`, `L ≥ 0`). -/
theorem card_window_le (N L : ℝ) (hN : 0 ≤ N) (hL : 0 ≤ L) :
    ((window N L).card : ℝ) ≤ 2 * L + 1 := by
  have hsub : window N L ⊆ Icc ⌈N - L⌉₊ ⌊N + L⌋₊ := by
    intro m hm
    have hmW := mem_window hm
    have hm' := hm
    unfold window at hm'
    rw [mem_filter, mem_range] at hm'
    have hlow : N - L ≤ (m : ℝ) := by
      have := (abs_lt.mp hmW).2
      linarith
    rw [mem_Icc]
    exact ⟨Nat.ceil_le.mpr hlow, Nat.lt_succ_iff.mp hm'.1⟩
  have hc := Finset.card_le_card hsub
  rw [Nat.card_Icc] at hc
  have ha : N - L ≤ (⌈N - L⌉₊ : ℝ) := Nat.le_ceil (N - L)
  have hb : (⌊N + L⌋₊ : ℝ) ≤ N + L := Nat.floor_le (by linarith)
  have hcast : ((⌊N + L⌋₊ + 1 - ⌈N - L⌉₊ : ℕ) : ℝ) ≤ 2 * L + 1 := by
    by_cases hab : ⌈N - L⌉₊ ≤ ⌊N + L⌋₊ + 1
    · rw [Nat.cast_sub hab]
      push_cast
      linarith
    · rw [Nat.sub_eq_zero_of_le (show ⌊N + L⌋₊ + 1 ≤ ⌈N - L⌉₊ by omega), Nat.cast_zero]
      linarith
  calc ((window N L).card : ℝ) ≤ ((⌊N + L⌋₊ + 1 - ⌈N - L⌉₊ : ℕ) : ℝ) := by exact_mod_cast hc
    _ ≤ 2 * L + 1 := hcast


/-- The finite set of divisor pairs whose product lies in the correction
window. -/
noncomputable def windowPairSet (N L : ℝ) (Y X : ℕ) : Finset (ℕ × ℕ) :=
  ((Icc 1 Y ×ˢ Icc 1 X).filter
    (fun p : ℕ × ℕ => |N - ((p.1 * p.2 : ℕ) : ℝ)| < L))

/-- The distinct integer products represented by the window pair set.
This is the set of factorization inputs: each product occurs once, regardless
of how many divisor pairs or dyadic bands lead to it. -/
noncomputable def windowProductSet (N L : ℝ) (Y X : ℕ) : Finset ℕ :=
  (windowPairSet N L Y X).image (fun p : ℕ × ℕ => p.1 * p.2)

/-- The product map sends the finite pair set into the common correction
window. -/
theorem windowPairSet_product_mem (N L : ℝ) (Y X : ℕ) :
    ∀ p ∈ windowPairSet N L Y X, p.1 * p.2 ∈ window N L := by
  intro p hp
  unfold windowPairSet at hp
  exact prod_mem_window N L Y X p hp

/-- Every distinct interior product is a member of the common window. -/
theorem windowProductSet_subset (N L : ℝ) (Y X : ℕ) :
    windowProductSet N L Y X ⊆ window N L := by
  intro m hm
  obtain ⟨p, hp, rfl⟩ := Finset.mem_image.mp hm
  exact windowPairSet_product_mem N L Y X p hp

/-- Once-per-product count: the number of distinct products represented
by all eligible divisor pairs is at most the number of integers in the
common correction window. -/
theorem windowProductSet_card_le (N L : ℝ) (Y X : ℕ) :
    (windowProductSet N L Y X).card ≤ (window N L).card :=
  Finset.card_le_card (windowProductSet_subset N L Y X)

/-- The pair set is partitioned by its product, with the exact fiber size
dYX; this is the finite combinatorial statement behind factoring each
window integer once and then enumerating its restricted divisors. -/
theorem windowPairSet_card_eq_sum_dYX (N L : ℝ) (Y X : ℕ) :
    (windowPairSet N L Y X).card =
      ∑ m ∈ window N L, dYX Y X m := by
  unfold windowPairSet
  rw [Finset.card_eq_sum_card_fiberwise (f := fun p : ℕ × ℕ => p.1 * p.2)
    (t := window N L) (prod_mem_window N L Y X)]
  refine Finset.sum_congr rfl (fun m hm => ?_)
  exact card_fiber N L Y X m hm

/-- A weighted divisor-pair sum can be grouped by its product without
assuming that the weight depends only on the product. Each product fiber
retains the full pair-dependent weight. -/
theorem windowPairSet_sum_eq_sum_product_fibers
    (N L : ℝ) (Y X : ℕ) (w : ℕ × ℕ → ℝ) :
    (∑ p ∈ windowPairSet N L Y X, w p) =
      ∑ m ∈ window N L,
        ∑ p ∈ (Icc 1 Y ×ˢ Icc 1 X).filter
          (fun p : ℕ × ℕ => p.1 * p.2 = m), w p := by
  classical
  have hfiber (m : ℕ) (hm : m ∈ window N L) :
      (((Icc 1 Y ×ˢ Icc 1 X).filter
          (fun p : ℕ × ℕ => |N - ((p.1 * p.2 : ℕ) : ℝ)| < L)).filter
        (fun p : ℕ × ℕ => p.1 * p.2 = m)) =
      (Icc 1 Y ×ˢ Icc 1 X).filter
        (fun p : ℕ × ℕ => p.1 * p.2 = m) := by
    ext p
    simp only [mem_filter]
    constructor
    · rintro ⟨⟨hp, _⟩, hprod⟩
      exact ⟨hp, hprod⟩
    · rintro ⟨hp, hprod⟩
      refine ⟨⟨hp, ?_⟩, hprod⟩
      rw [hprod]
      exact mem_window hm
  unfold windowPairSet
  rw [← Finset.sum_fiberwise_of_maps_to
    (prod_mem_window N L Y X) w]
  refine Finset.sum_congr rfl ?_
  intro m hm
  rw [hfiber m hm]

/-- The distinct-product factorization request set has the standard
2L+1 cardinality envelope. -/
theorem windowProductSet_card_le_radius (N L : ℝ) (Y X : ℕ)
    (hN : 0 ≤ N) (hL : 0 ≤ L) :
    ((windowProductSet N L Y X).card : ℝ) ≤ 2 * L + 1 := by
  exact (Nat.cast_le.mpr (windowProductSet_card_le N L Y X)).trans
    (card_window_le N L hN hL)

/-- The once-per-integer factorization call set itself is exactly the common
window; no divisor-pair or band multiplicity occurs in its cardinality. -/
theorem factorization_window_card_le (N L : ℝ)
    (hN : 0 ≤ N) (hL : 0 ≤ L) :
    ((window N L).card : ℝ) ≤ 2 * L + 1 :=
  card_window_le N L hN hL


end ThreeTen
end DirichletDivisor
