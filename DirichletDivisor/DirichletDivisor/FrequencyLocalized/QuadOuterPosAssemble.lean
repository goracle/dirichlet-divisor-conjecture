module

public import DirichletDivisor.FrequencyLocalized.QuadOuterSmoothBound

@[expose] public section

set_option linter.style.whitespace false

/-!
# Outer piece with `α - θy ≥ g > 0`: reduction to the Airy-type integral (5.27)

`∫ y^j e(cy³) V(α-θy,β) dy` differs from `2 F∞ ∫ y^j e(cy³) e((α-θy)²/4β) dy` by at most
`K^j (b-a) (2(4πβ)⁻²/(g/2β)³ + 1/(2πg))`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem quadOuter_pos_reduce_to_airy (α β θ c K : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (a b g : ℝ) (ha : 0 ≤ a) (hab : a ≤ b) (hbK : b ≤ K) (hg : 0 < g)
    (hgap : ∀ y ∈ Set.uIcc a b, g ≤ α - θ * y) :
    ‖(∫ y in a..b,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
            quadHalfLineValue (α - θ * y) β) -
        ∫ y in a..b,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
            (2 * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
                ((((α - θ * y) ^ 2 / (4 * β) : ℝ)) : ℂ)) * fresnelInf β)‖ ≤
      K ^ j * (2 * (1 / (4 * Real.pi * β) ^ 2) / (g / (2 * β)) ^ 3) * (b - a) +
        K ^ j * (1 / (2 * Real.pi * g)) * (b - a) := by
  set f : ℝ → ℂ := fun y =>
    ((y : ℂ) ^ j) *
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3)) with hf
  set T : ℝ → ℂ := fun y =>
    2 * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
        ((((α - θ * y) ^ 2 / (4 * β) : ℝ)) : ℂ)) * fresnelInf β with hT
  set S : ℝ → ℂ := fun y =>
    1 / (2 * (Real.pi : ℂ) * Complex.I * (((α - θ * y : ℝ)) : ℂ)) with hS
  have hfc : Continuous f := by rw [hf]; fun_prop
  have hTc : Continuous T := by rw [hT]; fun_prop
  have hSc : ContinuousOn S (Set.uIcc a b) := by
    rw [hS]
    refine continuousOn_const.div (by fun_prop) fun y hy => ?_
    have h := hgap y hy
    have hne : (α - θ * y : ℝ) ≠ 0 := by linarith
    have hπ : (Real.pi : ℂ) ≠ 0 := by exact_mod_cast Real.pi_pos.ne'
    have hne' : (((α - θ * y : ℝ)) : ℂ) ≠ 0 := by exact_mod_cast hne
    exact mul_ne_zero (mul_ne_zero (mul_ne_zero (by norm_num) hπ) Complex.I_ne_zero) hne'
  have hrep := quadOuter_leadingPos_replace α β θ c K j hβ hK a b g ha hab hbK hg hgap
  have hsm := quadOuter_smooth_integral_le α θ g (K ^ j) f a b hab hg (by positivity)
    (fun y hy => by
      have := hgap y hy
      rw [abs_of_pos (by linarith)]; exact this)
    (fun y hy => by
      have hy0 : 0 ≤ y := by
        rw [Set.uIcc_of_le hab] at hy; exact ha.trans hy.1
      have hyK : y ≤ K := by
        rw [Set.uIcc_of_le hab] at hy; exact hy.2.trans hbK
      rw [hf]
      show ‖((y : ℂ) ^ j) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))‖ ≤ K ^ j
      rw [norm_mul, quadOuter_cubic_phase_norm, mul_one, norm_pow, Complex.norm_real,
        Real.norm_eq_abs, abs_of_nonneg hy0]
      exact pow_le_pow_left₀ hy0 hyK j)
  have hI1 : IntervalIntegrable (fun y => f y * T y) MeasureTheory.volume a b :=
    (hfc.mul hTc).intervalIntegrable a b
  have hI2 : IntervalIntegrable (fun y => f y * S y) MeasureTheory.volume a b :=
    (hfc.continuousOn.mul hSc).intervalIntegrable
  have hL : (∫ y in a..b, f y * quadLeadingTermPos α β θ y) =
      (∫ y in a..b, f y * T y) - ∫ y in a..b, f y * S y := by
    rw [← intervalIntegral.integral_sub hI1 hI2]
    refine intervalIntegral.integral_congr (fun y _ => ?_)
    simp only [quadLeadingTermPos, hT, hS, mul_sub]
  have hsplit :
      (∫ y in a..b, f y * quadHalfLineValue (α - θ * y) β) -
          (∫ y in a..b, f y * T y) =
        ((∫ y in a..b, f y * quadHalfLineValue (α - θ * y) β) -
          ∫ y in a..b, f y * quadLeadingTermPos α β θ y) -
        ∫ y in a..b, f y * S y := by
    rw [hL]; ring
  show ‖(∫ y in a..b, f y * quadHalfLineValue (α - θ * y) β) -
      ∫ y in a..b, f y * T y‖ ≤ _
  rw [hsplit]
  calc
    _ ≤ ‖(∫ y in a..b, f y * quadHalfLineValue (α - θ * y) β) -
          ∫ y in a..b, f y * quadLeadingTermPos α β θ y‖ +
        ‖∫ y in a..b, f y * S y‖ := norm_sub_le _ _
    _ ≤ _ := by
      have h1 : ‖(∫ y in a..b, f y * quadHalfLineValue (α - θ * y) β) -
          ∫ y in a..b, f y * quadLeadingTermPos α β θ y‖ ≤
          K ^ j * (2 * (1 / (4 * Real.pi * β) ^ 2) / (g / (2 * β)) ^ 3) * (b - a) := hrep
      have h2 : ‖∫ y in a..b, f y * S y‖ ≤
          K ^ j * (1 / (2 * Real.pi * g)) * (b - a) := hsm
      linarith

end ThreeTen
end DirichletDivisor
