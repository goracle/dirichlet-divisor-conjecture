module

public import DirichletDivisor.ThreeTen.GlobalSymbolUniform

set_option linter.style.whitespace false

@[expose] public section

/-!
# Termwise estimates in the order-16 rho-chain expansion

This module combines the uniform coefficient and symbol constants into
the two endpoint estimates needed for the finite sum:
O(R^16 rho^16) on 0 < rho <= 1, and O(R^16 rho^-12) on rho >= 1.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Small-rho: a single term of the order-16 chain sum is O(R^16 rho^16). -/
theorem rho_symbol_term_small
    (Cc Cg : ℝ) (hCc : 0 ≤ Cc) (hCg : 0 ≤ Cg)
    (R j : ℕ) (α ρ : ℝ) (hR : 1 ≤ R) (hj : j ≤ 16)
    (hρ : ρ ∈ Set.Icc (0 : ℝ) 1) (hρpos : 0 < ρ)
    (hc : |rhoDerivCoeff 16 j ρ| ≤ Cc * ρ ^ (16 + j))
    (hg : |iteratedDeriv j (symG α R) ρ| ≤
      Cg * (R : ℝ) ^ j * ((1 + ρ) ^ 4 * (ρ⁻¹) ^ j)) :
    |rhoDerivCoeff 16 j ρ| * |iteratedDeriv j (symG α R) ρ| ≤
      16 * Cc * Cg * (R : ℝ) ^ 16 * ρ ^ 16 := by
  have hsum : 1 + ρ ≤ 2 := by linarith [hρ.2]
  have hsum4 : (1 + ρ) ^ 4 ≤ 16 := by
    calc
      (1 + ρ) ^ 4 ≤ (2 : ℝ) ^ 4 :=
        pow_le_pow_left₀ (by positivity) hsum 4
      _ = 16 := by norm_num
  have hRpow : (R : ℝ) ^ j ≤ (R : ℝ) ^ 16 :=
    pow_le_pow_right₀ (by exact_mod_cast hR) hj
  have hpower : ρ ^ (16 + j) * (ρ⁻¹) ^ j = ρ ^ 16 := by
    calc
      ρ ^ (16 + j) * (ρ⁻¹) ^ j = ρ ^ 16 * (ρ ^ j * (ρ⁻¹) ^ j) := by
        rw [pow_add]
        ring
      _ = ρ ^ 16 * (ρ * ρ⁻¹) ^ j := by rw [← mul_pow]
      _ = ρ ^ 16 := by
        rw [mul_inv_cancel₀ hρpos.ne', one_pow, mul_one]
  have hprod := mul_le_mul hc hg (abs_nonneg _) (mul_nonneg hCc (pow_nonneg hρ.1 _))
  calc
    |rhoDerivCoeff 16 j ρ| * |iteratedDeriv j (symG α R) ρ|
        ≤ (Cc * ρ ^ (16 + j)) *
            (Cg * (R : ℝ) ^ j * ((1 + ρ) ^ 4 * (ρ⁻¹) ^ j)) := hprod
    _ = Cc * Cg * (R : ℝ) ^ j *
          ((1 + ρ) ^ 4 * (ρ ^ (16 + j) * (ρ⁻¹) ^ j)) := by ring
    _ = Cc * Cg * (R : ℝ) ^ j * ((1 + ρ) ^ 4 * ρ ^ 16) := by
          rw [hpower]
    _ ≤ Cc * Cg * (R : ℝ) ^ j * (16 * ρ ^ 16) :=
          mul_le_mul_of_nonneg_left
            (mul_le_mul_of_nonneg_right hsum4 (pow_nonneg hρ.1 16))
            (by positivity)
    _ ≤ Cc * Cg * (R : ℝ) ^ 16 * (16 * ρ ^ 16) :=
          mul_le_mul_of_nonneg_right
            (mul_le_mul_of_nonneg_left hRpow (mul_nonneg hCc hCg))
            (by positivity)
    _ = 16 * Cc * Cg * (R : ℝ) ^ 16 * ρ ^ 16 := by ring

/-- Large-rho: a single off-diagonal term is O(R^16 rho^-12). -/
theorem rho_symbol_term_large_off
    (Cc Cg : ℝ) (hCc : 0 ≤ Cc) (hCg : 0 ≤ Cg)
    (R j : ℕ) (α ρ : ℝ) (hR : 1 ≤ R) (hj : j ≤ 16)
    (hρ : 1 ≤ ρ)
    (hc : |rhoDerivCoeff 16 j ρ| ≤ Cc / ρ ^ (16 - j + 2))
    (hg : |iteratedDeriv j (symG α R) ρ| ≤
      Cg * (R : ℝ) ^ j * ((1 + ρ) ^ 4 * (ρ⁻¹) ^ j)) :
    |rhoDerivCoeff 16 j ρ| * |iteratedDeriv j (symG α R) ρ| ≤
      16 * Cc * Cg * (R : ℝ) ^ 16 * (ρ⁻¹) ^ 12 := by
  have hρpos : 0 < ρ := lt_of_lt_of_le (by norm_num) hρ
  have hsum : 1 + ρ ≤ 2 * ρ := by linarith
  have hsum4 : (1 + ρ) ^ 4 ≤ 16 * ρ ^ 4 := by
    calc
      (1 + ρ) ^ 4 ≤ (2 * ρ) ^ 4 :=
        pow_le_pow_left₀ (by positivity) hsum 4
      _ = 16 * ρ ^ 4 := by ring
  have hRpow : (R : ℝ) ^ j ≤ (R : ℝ) ^ 16 :=
    pow_le_pow_right₀ (by exact_mod_cast hR) hj
  have hinv : ρ⁻¹ ≤ 1 := by
    rw [← one_div]
    exact (div_le_one hρpos).2 hρ
  have hinvpow : (ρ⁻¹) ^ 14 ≤ (ρ⁻¹) ^ 12 :=
    pow_le_pow_of_le_one (by positivity) hinv (by norm_num : 12 ≤ 14)
  have hexp : 16 - j + 2 + j = 18 := by
    calc
      16 - j + 2 + j = (16 - j + j) + 2 := by ac_rfl
      _ = 16 + 2 := by rw [Nat.sub_add_cancel hj]
      _ = 18 := by norm_num
  have hcombine :
      (ρ ^ (16 - j + 2))⁻¹ * ρ ^ 4 * (ρ⁻¹) ^ j = (ρ⁻¹) ^ 14 := by
    calc
      (ρ ^ (16 - j + 2))⁻¹ * ρ ^ 4 * (ρ⁻¹) ^ j =
          ρ ^ 4 * ((ρ⁻¹) ^ (16 - j + 2) * (ρ⁻¹) ^ j) := by
            rw [← inv_pow]
            ring
      _ = ρ ^ 4 * (ρ⁻¹) ^ (16 - j + 2 + j) := by rw [← pow_add]
      _ = ρ ^ 4 * (ρ⁻¹) ^ 18 := by rw [hexp]
      _ = (ρ⁻¹) ^ 14 := by
        field_simp [hρpos.ne']
        <;> ring
  have hprod := mul_le_mul hc hg (abs_nonneg _)
    (by positivity : 0 ≤ Cc / ρ ^ (16 - j + 2))
  calc
    |rhoDerivCoeff 16 j ρ| * |iteratedDeriv j (symG α R) ρ|
        ≤ (Cc / ρ ^ (16 - j + 2)) *
            (Cg * (R : ℝ) ^ j * ((1 + ρ) ^ 4 * (ρ⁻¹) ^ j)) := hprod
    _ = Cc * Cg * (R : ℝ) ^ j *
          ((1 + ρ) ^ 4 * ((ρ ^ (16 - j + 2))⁻¹ * (ρ⁻¹) ^ j)) := by
          simp only [div_eq_mul_inv]
          ring
    _ ≤ Cc * Cg * (R : ℝ) ^ j *
          (16 * ρ ^ 4 * ((ρ ^ (16 - j + 2))⁻¹ * (ρ⁻¹) ^ j)) :=
          mul_le_mul_of_nonneg_left
            (mul_le_mul_of_nonneg_right hsum4
              (mul_nonneg (inv_nonneg.mpr (by positivity)) (pow_nonneg (by positivity) _)))
            (by positivity)
    _ = Cc * Cg * (R : ℝ) ^ j *
          (16 * ((ρ ^ (16 - j + 2))⁻¹ * ρ ^ 4 * (ρ⁻¹) ^ j)) := by ring
    _ = Cc * Cg * (R : ℝ) ^ j * (16 * (ρ⁻¹) ^ 14) := by
          rw [hcombine]
    _ ≤ Cc * Cg * (R : ℝ) ^ j * (16 * (ρ⁻¹) ^ 12) :=
          mul_le_mul_of_nonneg_left
            (mul_le_mul_of_nonneg_left hinvpow (by norm_num))
            (by positivity)
    _ ≤ Cc * Cg * (R : ℝ) ^ 16 * (16 * (ρ⁻¹) ^ 12) :=
          mul_le_mul_of_nonneg_right
            (mul_le_mul_of_nonneg_left hRpow (mul_nonneg hCc hCg))
            (by positivity)
    _ = 16 * Cc * Cg * (R : ℝ) ^ 16 * (ρ⁻¹) ^ 12 := by ring

/-- The diagonal term has the same large-rho envelope. -/
theorem rho_symbol_term_large_diag
    (Cg : ℝ) (hCg : 0 ≤ Cg) (R : ℕ) (α ρ : ℝ)
    (hρ : 1 ≤ ρ)
    (hc : |rhoDerivCoeff 16 16 ρ| ≤ 1)
    (hg : |iteratedDeriv 16 (symG α R) ρ| ≤
      Cg * (R : ℝ) ^ 16 * ((1 + ρ) ^ 4 * (ρ⁻¹) ^ 16)) :
    |rhoDerivCoeff 16 16 ρ| * |iteratedDeriv 16 (symG α R) ρ| ≤
      16 * Cg * (R : ℝ) ^ 16 * (ρ⁻¹) ^ 12 := by
  have hρpos : 0 < ρ := lt_of_lt_of_le (by norm_num) hρ
  have hsum : 1 + ρ ≤ 2 * ρ := by linarith
  have hsum4 : (1 + ρ) ^ 4 ≤ 16 * ρ ^ 4 := by
    calc
      (1 + ρ) ^ 4 ≤ (2 * ρ) ^ 4 :=
        pow_le_pow_left₀ (by positivity) hsum 4
      _ = 16 * ρ ^ 4 := by ring
  have hcombine : ρ ^ 4 * (ρ⁻¹) ^ 16 = (ρ⁻¹) ^ 12 := by
    field_simp [hρpos.ne']
    <;> ring
  have hprod := mul_le_mul hc hg (abs_nonneg _) (by norm_num : 0 ≤ (1 : ℝ))
  calc
    |rhoDerivCoeff 16 16 ρ| * |iteratedDeriv 16 (symG α R) ρ|
        ≤ 1 * (Cg * (R : ℝ) ^ 16 * ((1 + ρ) ^ 4 * (ρ⁻¹) ^ 16)) := hprod
    _ = Cg * (R : ℝ) ^ 16 * ((1 + ρ) ^ 4 * (ρ⁻¹) ^ 16) := by ring
    _ ≤ Cg * (R : ℝ) ^ 16 * (16 * ρ ^ 4 * (ρ⁻¹) ^ 16) := by
        apply mul_le_mul_of_nonneg_left
        · exact mul_le_mul_of_nonneg_right hsum4 (by positivity)
        · positivity
    _ = 16 * (Cg * (R : ℝ) ^ 16 * (ρ ^ 4 * (ρ⁻¹) ^ 16)) := by ring
    _ = 16 * Cg * (R : ℝ) ^ 16 * (ρ⁻¹) ^ 12 := by
        rw [hcombine]
        ring

end ThreeTen
end DirichletDivisor
