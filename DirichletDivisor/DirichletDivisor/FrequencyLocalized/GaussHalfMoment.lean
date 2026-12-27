import Mathlib

/-!
# Half-line Gaussian moments in closed form

`∫_0^∞ y^k e^{-b y²} dy = (1/2) b^{-(k+1)/2} Γ((k+1)/2)`; used for the exact series of the
edge coefficient `e_0` in the pole cell.
-/

open MeasureTheory Set Real

namespace DirichletDivisor
namespace ThreeTen

theorem gauss_half_moment (b : ℝ) (hb : 0 < b) (k : ℕ) :
    ∫ y in Ioi (0 : ℝ), y ^ k * Real.exp (-b * y ^ 2) =
      b ^ (-((k : ℝ) + 1) / 2) * (1 / 2) * Real.Gamma (((k : ℝ) + 1) / 2) := by
  have h := integral_rpow_mul_exp_neg_mul_rpow (p := 2) (q := (k : ℝ)) (b := b) (by norm_num)
    (by have : (0 : ℝ) ≤ k := Nat.cast_nonneg k; linarith) hb
  have e1 : ∀ y : ℝ, y ^ (k : ℝ) = y ^ k := fun y => Real.rpow_natCast y k
  have e2 : ∀ y : ℝ, y ^ (2 : ℝ) = y ^ 2 := fun y => by
    rw [show (2 : ℝ) = ((2 : ℕ) : ℝ) by norm_num, Real.rpow_natCast]
  simp only [e1, e2] at h
  exact h

end ThreeTen
end DirichletDivisor
