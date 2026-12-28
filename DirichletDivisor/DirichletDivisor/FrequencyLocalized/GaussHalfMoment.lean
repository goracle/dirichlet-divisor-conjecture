module

public import Mathlib

@[expose] public section

set_option linter.style.whitespace false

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

theorem gamma_half_sq_le (m : ℕ) (hm : 3 ≤ m) :
    Real.Gamma (((m : ℝ) + 1) / 2) ^ 2 ≤ Real.sqrt Real.pi * (m.factorial : ℝ) / 2 ^ m := by
  have hz : (0 : ℝ) < ((m : ℝ) + 1) / 2 := by positivity
  have hd := Real.Gamma_mul_Gamma_add_half_of_pos hz
  have hm3 : (3 : ℝ) ≤ m := by exact_mod_cast hm
  have hmono : Real.Gamma (((m : ℝ) + 1) / 2) ≤ Real.Gamma (((m : ℝ) + 1) / 2 + 1 / 2) :=
    (Real.Gamma_strictMonoOn_Ici.monotoneOn (by simp [Set.mem_Ici]; linarith)
      (by simp [Set.mem_Ici]; linarith) (by linarith))
  have h2 : 2 * (((m : ℝ) + 1) / 2) = (m : ℝ) + 1 := by ring
  rw [h2] at hd
  have hG : Real.Gamma ((m : ℝ) + 1) = m.factorial := Real.Gamma_nat_eq_factorial m
  rw [hG] at hd
  have hp : 0 < Real.Gamma (((m : ℝ) + 1) / 2) := Real.Gamma_pos_of_pos hz
  have hpow : (2 : ℝ) ^ (1 - ((m : ℝ) + 1)) = 1 / 2 ^ m := by
    rw [show 1 - ((m : ℝ) + 1) = -(m : ℝ) by ring, Real.rpow_neg (by norm_num), Real.rpow_natCast]
    simp
  rw [hpow] at hd
  calc Real.Gamma (((m : ℝ) + 1) / 2) ^ 2 = Real.Gamma (((m : ℝ) + 1) / 2) * Real.Gamma (((m : ℝ) + 1) / 2) := by ring
    _ ≤ Real.Gamma (((m : ℝ) + 1) / 2) * Real.Gamma (((m : ℝ) + 1) / 2 + 1 / 2) :=
        mul_le_mul_of_nonneg_left hmono hp.le
    _ = Real.sqrt Real.pi * (m.factorial : ℝ) / 2 ^ m := by rw [hd]; ring

end ThreeTen
end DirichletDivisor
