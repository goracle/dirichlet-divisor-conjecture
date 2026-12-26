module

public import Mathlib

@[expose] public section



set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Paired

/-!
# Four cumulative thresholds suffice

Formalizes the exact algebra of §7 of `notes/old_notes/4-15_spine_length_charge.md`
(also §6.1 of the polynomial-weight note).  A product-only weight supported on
`a < x*y ≤ b`, given by `Pm` on `(a, m]` and by `Pp` on `(m, b]`, sums to a
signed combination of four cumulative hyperbola sums.  No paired recursion is
involved.  This is only the identity: it says nothing about the cost of the
cumulative sums, the approximation of the true correction by `Pm`, `Pp`, or the
high-`m` residual.
-/

variable {R : Type*} [AddCommGroup R]

/-- Positive pairs with `x*y ≤ r`. -/
def cumSet (r : ℕ) : Finset (ℕ × ℕ) :=
  (Finset.Icc 1 r ×ˢ Finset.Icc 1 r).filter (fun p => p.1 * p.2 ≤ r)

/-- Cumulative product-weighted sum `W_f(r)`. -/
def cumSum (f : ℕ → R) (r : ℕ) : R :=
  ∑ p ∈ cumSet r, f (p.1 * p.2)

/-- Positive pairs with `a < x*y ≤ b`. -/
def bandSet (a b : ℕ) : Finset (ℕ × ℕ) :=
  (Finset.Icc 1 b ×ˢ Finset.Icc 1 b).filter
    (fun p => a < p.1 * p.2 ∧ p.1 * p.2 ≤ b)

/-- The cumulative region may be cut out of any larger box. -/
theorem cumSet_eq_filter_box (r M : ℕ) (h : r ≤ M) :
    cumSet r =
      (Finset.Icc 1 M ×ˢ Finset.Icc 1 M).filter (fun p => p.1 * p.2 ≤ r) := by
  ext ⟨x, y⟩
  simp only [cumSet, Finset.mem_filter, Finset.mem_product, Finset.mem_Icc]
  constructor
  · rintro ⟨⟨⟨hx, hxr⟩, hy, hyr⟩, hxy⟩
    exact ⟨⟨⟨hx, hxr.trans h⟩, hy, hyr.trans h⟩, hxy⟩
  · rintro ⟨⟨⟨hx, _⟩, hy, _⟩, hxy⟩
    have h1 : x ≤ x * y := Nat.le_mul_of_pos_right x hy
    have h2 : y ≤ x * y := Nat.le_mul_of_pos_left y hx
    exact ⟨⟨⟨hx, h1.trans hxy⟩, hy, h2.trans hxy⟩, hxy⟩

theorem cumSum_split (f : ℕ → R) (a b : ℕ) (hab : a ≤ b) :
    cumSum f b = cumSum f a + ∑ p ∈ bandSet a b, f (p.1 * p.2) := by
  have hb : cumSet b =
      (Finset.Icc 1 b ×ˢ Finset.Icc 1 b).filter (fun p => p.1 * p.2 ≤ b) := rfl
  unfold cumSum bandSet
  rw [hb, cumSet_eq_filter_box a b hab, Finset.sum_filter, Finset.sum_filter,
    Finset.sum_filter, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl (fun p _ => ?_)
  by_cases h1 : p.1 * p.2 ≤ a
  · have h2 : p.1 * p.2 ≤ b := h1.trans hab
    have h3 : ¬ a < p.1 * p.2 := not_lt.mpr h1
    simp [h1, h2, h3]
  · have h3 : a < p.1 * p.2 := not_le.mp h1
    by_cases h2 : p.1 * p.2 ≤ b
    · simp [h1, h2, h3]
    · simp [h1, h2]

/-- A band sum is the difference of two cumulative sums. -/
theorem bandSum_eq_cumSum_sub (f : ℕ → R) (a b : ℕ) (hab : a ≤ b) :
    ∑ p ∈ bandSet a b, f (p.1 * p.2) = cumSum f b - cumSum f a := by
  rw [cumSum_split f a b hab, add_sub_cancel_left]

/-- **Four-threshold reduction.** -/
theorem cumSum_eq_four_thresholds (c Pm Pp : ℕ → R) (a m b : ℕ)
    (ham : a ≤ m) (hmb : m ≤ b)
    (hzero : ∀ k, k ≤ a → c k = 0)
    (hlow : ∀ k, a < k → k ≤ m → c k = Pm k)
    (hhigh : ∀ k, m < k → k ≤ b → c k = Pp k) :
    cumSum c b =
      (cumSum Pm m - cumSum Pm a) + (cumSum Pp b - cumSum Pp m) := by
  have h0 : cumSum c a = 0 := by
    refine Finset.sum_eq_zero (fun p hp => ?_)
    exact hzero _ (Finset.mem_filter.mp hp).2
  have h1 : ∑ p ∈ bandSet a m, c (p.1 * p.2) =
      ∑ p ∈ bandSet a m, Pm (p.1 * p.2) := by
    refine Finset.sum_congr rfl (fun p hp => ?_)
    have h := (Finset.mem_filter.mp hp).2
    exact hlow _ h.1 h.2
  have h2 : ∑ p ∈ bandSet m b, c (p.1 * p.2) =
      ∑ p ∈ bandSet m b, Pp (p.1 * p.2) := by
    refine Finset.sum_congr rfl (fun p hp => ?_)
    have h := (Finset.mem_filter.mp hp).2
    exact hhigh _ h.1 h.2
  rw [cumSum_split c m b hmb, cumSum_split c a m ham, h0, zero_add, h1, h2,
    bandSum_eq_cumSum_sub Pm a m ham, bandSum_eq_cumSum_sub Pp m b hmb]

end Paired
end DirichletDivisor
