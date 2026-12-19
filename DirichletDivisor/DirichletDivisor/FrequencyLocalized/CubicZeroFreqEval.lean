module

public import DirichletDivisor.FrequencyLocalized.CubicFarEval
public import DirichletDivisor.FrequencyLocalized.CubicZeroFreq

@[expose] public section

set_option linter.style.whitespace false

/-!
# Zero-frequency moment evaluator with explicit error budget (WP C5)

`∫ F(s+1; a-x, b) x^l dx` equals an explicit polynomial term plus a unit-modulus multiple of the
`t = -1` far integral with shifted linear frequency `a + 2b` (`CubicZeroFreq`).  The far evaluator
therefore also evaluates the zero-frequency moments, with the same error budget (the unit-modulus
prefactor does not change it).
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

/-- **Zero-frequency moment evaluator.** -/
theorem zero_freq_integral_eval_error (K s D e l : ℕ) (hK : 0 < K) (hs : s ≤ K)
    (a b w z : ℝ) (k₀ : ℂ) (hτ : (((-1 : ℝ)) : ℂ) ≠ k₀)
    {ρ : ℝ} (hρ0 : 0 ≤ ρ) (hρ : ρ < 1)
    (hk : ∀ k < s, ‖((k : ℂ) - k₀) / (((-1 : ℝ) : ℂ) - k₀)‖ ≤ ρ)
    (W : ℝ) (hW0 : 0 ≤ W) (hW : ∀ k < s, ‖1 / (((-1 : ℝ) : ℂ) - (k : ℂ))‖ ≤ W)
    (qz₁ qz₂ qw₁ qw₂ : ℤ) :
    ‖(∫ x in w..z, quadSumF (s + 1) a b x * ((x : ℂ) ^ l)) -
        (((z : ℂ) ^ (l + 1) - (w : ℂ) ^ (l + 1)) / ((l : ℂ) + 1) +
          unitPhase (a + b) * ∑ i ∈ range (l + 1), farCoeff l i *
            ((z : ℂ) ^ i * unitPhase ((-1 : ℝ) * z) *
                poleEval K s D e (l - i + 1) (((-1 : ℝ)) : ℂ) k₀ qz₁ qz₂ -
              (w : ℂ) ^ i * unitPhase ((-1 : ℝ) * w) *
                poleEval K s D e (l - i + 1) (((-1 : ℝ)) : ℂ) k₀ qw₁ qw₂))‖ ≤
      ∑ i ∈ range (l + 1), ‖farCoeff l i‖ *
        (|z| ^ i * poleBound K s D e (l - i + 1) ρ W (((-1 : ℝ)) : ℂ) k₀
            (a + 2 * b - z) b qz₁ qz₂ +
          |w| ^ i * poleBound K s D e (l - i + 1) ρ W (((-1 : ℝ)) : ℂ) k₀
            (a + 2 * b - w) b qw₁ qw₂) := by
  have hfar := far_integral_eval_error K s D e l hK hs (a + 2 * b) b (-1) w z k₀
    (fun m _ => by
      have : (0 : ℝ) ≤ (m : ℝ) := Nat.cast_nonneg m
      intro h
      linarith)
    hτ hρ0 hρ hk W hW0 hW qz₁ qz₂ qw₁ qw₂
  rw [zero_freq_integral_reduction, add_sub_add_left_eq_sub, ← mul_sub, norm_mul,
    unitPhase_norm, one_mul]
  exact hfar

end ThreeTen
end DirichletDivisor
