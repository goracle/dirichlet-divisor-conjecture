import DirichletDivisor.Sladkey.LamBound

set_option linter.style.whitespace false

/-!
# Sladkey: the crossing ratio `κ_{j+1} ≤ 1.16 κ_j`  (`h1_removed` Thm 7, "crossing"; LCO erratum)

On a spine the retained product `m = a` is tiny against the long one `b ≥ 400 a`.  Then
`D' = D + 3a + K ≤ 1.1033 · D`, so `D'³ ≤ 1.16² D³` (`κ = D^{3/2}/√n`), without `rpow`.
-/

namespace DirichletDivisor
namespace Sladkey

theorem crossing_core (a b K : ℝ) (ha : 1 ≤ a) (hb : 400 * a ≤ b) (hK : 0 < K)
    (hK2 : K ^ 2 = 4 * a * b + 1) :
    (a + b + K) + 3 * a + K ≤ 11033 / 10000 * (a + b + K) := by
  have hb400 : 400 ≤ b := by linarith
  have hKle : K ≤ b / 10 + 1 / 80 := by
    by_contra h
    push_neg at h
    have h0 : 0 ≤ b / 10 + 1 / 80 := by positivity
    have := mul_self_lt_mul_self h0 h
    nlinarith [this, hK2, mul_le_mul_of_nonneg_right hb (by linarith : (0 : ℝ) ≤ b)]
  linarith

theorem leftChild_D_le (F : Farey) (hp : 1 ≤ F.p) (hq : 400 * F.p ≤ F.q) :
    (F.leftChild.D : ℝ) ≤ 11033 / 10000 * (F.D : ℝ) := by
  have hK : (0 : ℝ) < F.K := by exact_mod_cast F.K_pos
  have hK2 : (F.K : ℝ) ^ 2 = 4 * (F.p : ℝ) * (F.q : ℝ) + 1 := by exact_mod_cast F.K_sq
  have h := crossing_core (F.p : ℝ) (F.q : ℝ) (F.K : ℝ) (by exact_mod_cast hp)
    (by exact_mod_cast hq) hK hK2
  have e1 : (F.leftChild.D : ℝ) = (F.p : ℝ) + F.q + F.K + 3 * F.p + F.K := by
    rw [Farey.leftChild_D]; push_cast; ring
  have e2 : (F.D : ℝ) = (F.p : ℝ) + F.q + F.K := by
    rw [F.D_eq]; push_cast; ring
  rw [e1, e2]; exact h

theorem rightChild_D_le (F : Farey) (hq1 : 1 ≤ F.q) (hp : 400 * F.q ≤ F.p) :
    (F.rightChild.D : ℝ) ≤ 11033 / 10000 * (F.D : ℝ) := by
  have hK : (0 : ℝ) < F.K := by exact_mod_cast F.K_pos
  have hK2 : (F.K : ℝ) ^ 2 = 4 * (F.q : ℝ) * (F.p : ℝ) + 1 := by
    have : (F.K : ℝ) ^ 2 = 4 * (F.p : ℝ) * (F.q : ℝ) + 1 := by exact_mod_cast F.K_sq
    linarith
  have h := crossing_core (F.q : ℝ) (F.p : ℝ) (F.K : ℝ) (by exact_mod_cast hq1)
    (by exact_mod_cast hp) hK hK2
  have e1 : (F.rightChild.D : ℝ) = (F.q : ℝ) + F.p + F.K + 3 * F.q + F.K := by
    rw [Farey.rightChild_D]; push_cast; ring
  have e2 : (F.D : ℝ) = (F.q : ℝ) + F.p + F.K := by
    rw [F.D_eq]; push_cast; ring
  rw [e1, e2]; exact h

/-- Cubed form of the crossing ratio: `D'³ ≤ 1.16² D³`. -/
theorem cube_of_ratio (D D' : ℝ) (hD : 0 ≤ D') (h : D' ≤ 11033 / 10000 * D) :
    D' ^ 3 ≤ (116 / 100 : ℝ) ^ 2 * D ^ 3 := by
  have h1 := pow_le_pow_left₀ hD h 3
  have h2 : (11033 / 10000 * D) ^ 3 = (11033 / 10000 : ℝ) ^ 3 * D ^ 3 := by ring
  rw [h2] at h1
  have hD0 : 0 ≤ D := by
    by_contra hneg
    push_neg at hneg
    linarith
  have h3 : (11033 / 10000 : ℝ) ^ 3 ≤ (116 / 100 : ℝ) ^ 2 := by norm_num
  have h4 := mul_le_mul_of_nonneg_right h3 (pow_nonneg hD0 3)
  linarith

theorem leftChild_D_cube (F : Farey) (hp : 1 ≤ F.p) (hq : 400 * F.p ≤ F.q) :
    (F.leftChild.D : ℝ) ^ 3 ≤ (116 / 100 : ℝ) ^ 2 * (F.D : ℝ) ^ 3 :=
  cube_of_ratio _ _ (Nat.cast_nonneg _) (leftChild_D_le F hp hq)

theorem rightChild_D_cube (F : Farey) (hq1 : 1 ≤ F.q) (hp : 400 * F.q ≤ F.p) :
    (F.rightChild.D : ℝ) ^ 3 ≤ (116 / 100 : ℝ) ^ 2 * (F.D : ℝ) ^ 3 :=
  cube_of_ratio _ _ (Nat.cast_nonneg _) (rightChild_D_le F hq1 hp)

end Sladkey
end DirichletDivisor
