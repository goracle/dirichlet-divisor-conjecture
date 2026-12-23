module

public import DirichletDivisor.FrequencyLocalized.CubicQueryCoeffRecurrence

@[expose] public section

set_option linter.style.whitespace false

/-!
# Integer-width bound for the query coefficient table

On a grid cell (`2π(|δ₁|+|δ₂|+|δ₃|) ≤ 1/2`) every exact coefficient satisfies
`‖cubicQueryCoeff n r‖ ≤ (1/2)^n ≤ 1`, and every computed table entry with local rounding error
`ρ ≤ 1/2` satisfies `‖g n r‖ ≤ 2`.  Thus each table word needs only `e + 2` bits (plus sign), a
constant number of integer bits: this discharges the integer-width contract of the table-fill bit
cost for the coefficient table.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem cubicQueryCoeff_norm_le (δ₁ δ₂ δ₃ : ℝ)
    (hL : 2 * Real.pi * (|δ₁| + |δ₂| + |δ₃|) ≤ 1 / 2) :
    ∀ n r, ‖cubicQueryCoeff δ₁ δ₂ δ₃ n r‖ ≤ (1 / 2 : ℝ) ^ n := by
  intro n
  induction n with
  | zero =>
    intro r
    unfold cubicQueryCoeff
    by_cases hr : r = 0
    · subst hr
      simp
    · simp [hr, Polynomial.coeff_one, Ne.symm hr]
  | succ n ih =>
    intro r
    have hB : 0 ≤ (1 / 2 : ℝ) ^ n := by positivity
    rw [cubicQueryCoeff_succ]
    unfold coeffStep
    have t1 := norm_ite_omega_le n 1 r δ₁ _ _ (ih (r - 1)) hB
    have t2 := norm_ite_omega_le n 2 r δ₂ _ _ (ih (r - 2)) hB
    have t3 := norm_ite_omega_le n 3 r δ₃ _ _ (ih (r - 3)) hB
    have hn1 : (1 : ℝ) ≤ (n : ℝ) + 1 := by
      have : (0 : ℝ) ≤ n := Nat.cast_nonneg n
      linarith
    have hle : 2 * Real.pi / ((n : ℝ) + 1) ≤ 2 * Real.pi :=
      div_le_self (by positivity) hn1
    have hL0 : 0 ≤ |δ₁| + |δ₂| + |δ₃| := by positivity
    have hc : 2 * Real.pi / ((n : ℝ) + 1) * (|δ₁| + |δ₂| + |δ₃|) ≤ 1 / 2 :=
      (mul_le_mul_of_nonneg_right hle hL0).trans hL
    have key : 2 * Real.pi / ((n : ℝ) + 1) * |δ₁| * (1 / 2 : ℝ) ^ n +
        2 * Real.pi / ((n : ℝ) + 1) * |δ₂| * (1 / 2 : ℝ) ^ n +
        2 * Real.pi / ((n : ℝ) + 1) * |δ₃| * (1 / 2 : ℝ) ^ n ≤ (1 / 2 : ℝ) ^ (n + 1) := by
      have := mul_le_mul_of_nonneg_right hc hB
      rw [pow_succ]
      nlinarith [this]
    refine (norm_add_le _ _).trans ?_
    have h12 := norm_add_le
      (if 1 ≤ r then coeffOmega n δ₁ * cubicQueryCoeff δ₁ δ₂ δ₃ n (r - 1) else 0)
      (if 2 ≤ r then coeffOmega n δ₂ * cubicQueryCoeff δ₁ δ₂ δ₃ n (r - 2) else 0)
    linarith [t1, t2, t3, h12, key]

theorem cubicQueryCoeff_norm_le_one (δ₁ δ₂ δ₃ : ℝ)
    (hL : 2 * Real.pi * (|δ₁| + |δ₂| + |δ₃|) ≤ 1 / 2) (n r : ℕ) :
    ‖cubicQueryCoeff δ₁ δ₂ δ₃ n r‖ ≤ 1 :=
  (cubicQueryCoeff_norm_le δ₁ δ₂ δ₃ hL n r).trans
    (pow_le_one₀ (by norm_num) (by norm_num))

/-- Computed table entries with local error `ρ ≤ 1/2` have norm at most `2`. -/
theorem coeffTable_norm_le_two (δ₁ δ₂ δ₃ : ℝ)
    (hL : 2 * Real.pi * (|δ₁| + |δ₂| + |δ₃|) ≤ 1 / 2)
    (g : ℕ → ℕ → ℂ) (ρ : ℝ) (hρ : 0 ≤ ρ) (hρ2 : ρ ≤ 1 / 2)
    (h0 : ∀ r, g 0 r = if r = 0 then 1 else 0)
    (hstep : ∀ n r, ‖g (n + 1) r - coeffStep n δ₁ δ₂ δ₃ (g n) r‖ ≤ ρ) (n r : ℕ) :
    ‖g n r‖ ≤ 2 := by
  have h1 := coeffRecurrence_error δ₁ δ₂ δ₃ hL g ρ hρ h0 hstep n r
  have h2 := cubicQueryCoeff_norm_le_one δ₁ δ₂ δ₃ hL n r
  have h3 : ‖g n r‖ ≤ ‖g n r - cubicQueryCoeff δ₁ δ₂ δ₃ n r‖ +
      ‖cubicQueryCoeff δ₁ δ₂ δ₃ n r‖ := by
    have := norm_add_le (g n r - cubicQueryCoeff δ₁ δ₂ δ₃ n r) (cubicQueryCoeff δ₁ δ₂ δ₃ n r)
    simpa using this
  linarith

end ThreeTen
end DirichletDivisor
