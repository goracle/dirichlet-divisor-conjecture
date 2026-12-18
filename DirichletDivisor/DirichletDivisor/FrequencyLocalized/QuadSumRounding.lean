module

public import DirichletDivisor.FrequencyLocalized.CubicBoundaryIntegral

@[expose] public section

set_option linter.style.whitespace false

/-!
# Rounding the frequencies of a weighted quadratic sum (WP C5 bridge)

The weighted prefix-moment evaluator (`momentEval`, `lowMomentEval`) takes *rational* frequencies
`a = q₁/K`, `b = q₂/K²`.  The sums produced by the Lemma 5.3 reduction have real `a, b`.  This file
gives the unconditional perturbation bound used to round them:

  `‖∑_{k<s} w_k (e(a k + b k²) - e(a' k + b' k²))‖ ≤ s W · 4π (|a-a'| s + |b-b'| s²)`

for weights with `‖w_k‖ ≤ W`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset

/-- Global Lipschitz bound `‖e(x) - e(y)‖ ≤ 4π |x - y|` (constant 2 from the unit-ball lemma,
then trivially `≤ 2` outside the ball). -/
theorem norm_unitPhase_sub_le_two_pi (x y : ℝ) :
    ‖unitPhase x - unitPhase y‖ ≤ 4 * Real.pi * |x - y| := by
  have hz : ‖(2 * (Real.pi : ℂ) * Complex.I * ((x - y : ℝ) : ℂ))‖ = 2 * Real.pi * |x - y| := by
    have h1 : ‖(2 * (Real.pi : ℂ) * Complex.I)‖ = 2 * Real.pi := by
      simp [abs_of_pos Real.pi_pos]
    rw [norm_mul, h1, Complex.norm_real, Real.norm_eq_abs]
  by_cases h : ‖(2 * (Real.pi : ℂ) * Complex.I * ((x - y : ℝ) : ℂ))‖ ≤ 1
  · have := norm_unitPhase_sub_le x y h
    rw [hz] at this
    linarith
  · have h1 : 1 < 2 * Real.pi * |x - y| := by rw [← hz]; exact not_le.mp h
    calc ‖unitPhase x - unitPhase y‖ ≤ ‖unitPhase x‖ + ‖unitPhase y‖ := norm_sub_le _ _
      _ = 2 := by rw [unitPhase_norm, unitPhase_norm]; norm_num
      _ ≤ 4 * Real.pi * |x - y| := by linarith

/-- Phase perturbation for the quadratic phase at index `k`. -/
theorem norm_quadPhase_sub_le (a b a' b' : ℝ) (k : ℕ) :
    ‖unitPhase (a * (k : ℝ) + b * (k : ℝ) ^ 2) - unitPhase (a' * (k : ℝ) + b' * (k : ℝ) ^ 2)‖ ≤
      4 * Real.pi * (|a - a'| * (k : ℝ) + |b - b'| * (k : ℝ) ^ 2) := by
  refine (norm_unitPhase_sub_le_two_pi _ _).trans ?_
  have h : a * (k : ℝ) + b * (k : ℝ) ^ 2 - (a' * (k : ℝ) + b' * (k : ℝ) ^ 2) =
      (a - a') * (k : ℝ) + (b - b') * (k : ℝ) ^ 2 := by ring
  rw [h]
  have hk : (0 : ℝ) ≤ (k : ℝ) := Nat.cast_nonneg k
  have h1 : |(a - a') * (k : ℝ) + (b - b') * (k : ℝ) ^ 2| ≤
      |a - a'| * (k : ℝ) + |b - b'| * (k : ℝ) ^ 2 := by
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_mul, abs_of_nonneg hk, abs_of_nonneg (by positivity : (0 : ℝ) ≤ (k : ℝ) ^ 2)]
  exact mul_le_mul_of_nonneg_left h1 (by positivity)

/-- **Rounding error of a weighted quadratic sum.** -/
theorem quadSum_rounding_error (s : ℕ) (w : ℕ → ℂ) (W : ℝ) (hw : ∀ k, ‖w k‖ ≤ W)
    (a b a' b' : ℝ) :
    ‖∑ k ∈ range s, w k * (unitPhase (a * (k : ℝ) + b * (k : ℝ) ^ 2) -
        unitPhase (a' * (k : ℝ) + b' * (k : ℝ) ^ 2))‖ ≤
      (s : ℝ) * W * (4 * Real.pi * (|a - a'| * (s : ℝ) + |b - b'| * (s : ℝ) ^ 2)) := by
  have hW : 0 ≤ W := (norm_nonneg _).trans (hw 0)
  calc _ ≤ ∑ k ∈ range s, ‖w k * (unitPhase (a * (k : ℝ) + b * (k : ℝ) ^ 2) -
        unitPhase (a' * (k : ℝ) + b' * (k : ℝ) ^ 2))‖ := norm_sum_le _ _
    _ ≤ ∑ k ∈ range s, W * (4 * Real.pi * (|a - a'| * (s : ℝ) + |b - b'| * (s : ℝ) ^ 2)) := by
      refine sum_le_sum fun k hk => ?_
      have hks : (k : ℝ) ≤ (s : ℝ) := by
        exact_mod_cast (Finset.mem_range.mp hk).le
      have hk0 : (0 : ℝ) ≤ (k : ℝ) := Nat.cast_nonneg k
      rw [norm_mul]
      refine mul_le_mul (hw k) ((norm_quadPhase_sub_le a b a' b' k).trans ?_)
        (norm_nonneg _) hW
      have e1 : |a - a'| * (k : ℝ) ≤ |a - a'| * (s : ℝ) :=
        mul_le_mul_of_nonneg_left hks (abs_nonneg _)
      have e2 : |b - b'| * (k : ℝ) ^ 2 ≤ |b - b'| * (s : ℝ) ^ 2 :=
        mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hk0 hks 2) (abs_nonneg _)
      exact mul_le_mul_of_nonneg_left (add_le_add e1 e2) (by positivity)
    _ = _ := by
      rw [sum_const, card_range, nsmul_eq_mul]
      ring

end ThreeTen
end DirichletDivisor
