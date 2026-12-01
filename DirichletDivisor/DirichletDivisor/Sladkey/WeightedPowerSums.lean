import DirichletDivisor.Sladkey.WeightedAlgebra

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/-!
# Exact summation identities for the weighted closed forms

The row, column, and terminal formulas use shifted first and second power
sums.  We express the closed forms through binomial coefficients so their
exact summation recurrences are available without side conditions about
truncated natural-number division.
-/

/-- The first shifted power sum is exactly its finite definition. -/
theorem weightedP1_eq_sum (q c : ℕ) :
    weightedP1 q c = ∑ j ∈ Finset.Icc 1 q, (j + c) := by
  induction q with
  | zero =>
      simp [weightedP1]
  | succ q ih =>
      rw [Finset.sum_Icc_succ_top (by omega), ← ih]
      simp only [weightedP1]
      rw [Nat.choose_succ_succ' (q + 1) 1]
      simp only [Nat.choose_one_right]
      ring

/-- The second shifted power sum is exactly its finite definition. -/
theorem weightedP2_eq_sum (q c : ℕ) :
    weightedP2 q c = ∑ j ∈ Finset.Icc 1 q, (j + c) ^ 2 := by
  induction q with
  | zero =>
      simp [weightedP2]
  | succ q ih =>
      rw [Finset.sum_Icc_succ_top (by omega), ← ih]
      simp only [weightedP2]
      rw [Nat.choose_succ_succ' (q + 1) 1,
        Nat.choose_succ_succ' (q + 1) 2]
      simp only [Nat.choose_one_right]
      ring

/-- Integer-cast form of the first shifted power-sum identity. -/
theorem weightedP1_int_eq_sum (q c : ℕ) :
    (weightedP1 q c : ℤ) =
      ∑ j ∈ Finset.Icc 1 q, ((j : ℤ) + (c : ℤ)) := by
  exact_mod_cast weightedP1_eq_sum q c

/-- Integer-cast form of the second shifted power-sum identity. -/
theorem weightedP2_int_eq_sum (q c : ℕ) :
    (weightedP2 q c : ℤ) =
      ∑ j ∈ Finset.Icc 1 q, ((j : ℤ) + (c : ℤ)) ^ 2 := by
  exact_mod_cast weightedP2_eq_sum q c

end Sladkey
end DirichletDivisor
