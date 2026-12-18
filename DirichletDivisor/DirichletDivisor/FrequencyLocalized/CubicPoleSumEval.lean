module

public import DirichletDivisor.FrequencyLocalized.CubicWeightPoly

@[expose] public section

set_option linter.style.whitespace false

/-!
# Evaluator for the pole-weighted quadratic sum (Hiary Lemma 5.3 far part, `l = 0`; WP C5)

Composes `inv_pole_poly_approx` (polynomial approximation of `1/(τ - k)`) with
`quadWeighted_eval_error` (real-frequency weighted quadratic sum via `lowMomentEval`):

  `∑_{k<s} e(a k + b k²)/(τ - k)  ≈  ∑_{m ≤ D} polyCoeff_m · lowMomentEval e D K s m q₁ q₂`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset

theorem pole_sum_eval_error (K s D e : ℕ) (hK : 0 < K) (hs : s ≤ K) (τ k₀ : ℂ) (hτ : τ ≠ k₀)
    {ρ : ℝ} (hρ : ρ < 1) (hk : ∀ k < s, ‖((k : ℂ) - k₀) / (τ - k₀)‖ ≤ ρ)
    (W : ℝ) (hW0 : 0 ≤ W) (hW : ∀ k < s, ‖1 / (τ - (k : ℂ))‖ ≤ W)
    (a b : ℝ) (q₁ q₂ : ℤ) :
    ‖∑ k ∈ range s, 1 / (τ - (k : ℂ)) * unitPhase (a * (k : ℝ) + b * (k : ℝ) ^ 2) -
        ∑ m ∈ range (D + 1), polyCoeff K (D + 1) τ k₀ m * lowMomentEval e D K s m q₁ q₂‖ ≤
      (s : ℝ) * W * (4 * Real.pi * (|a - (q₁ : ℝ) / K| * (s : ℝ) +
        |b - (q₂ : ℝ) / (K : ℝ) ^ 2| * (s : ℝ) ^ 2)) +
        (s : ℝ) * (ρ ^ (D + 1) / ((1 - ρ) * ‖τ - k₀‖)) +
        (∑ m ∈ range (D + 1), ‖polyCoeff K (D + 1) τ k₀ m‖) * (1 / 2 : ℝ) ^ e := by
  classical
  have hKc : (K : ℂ) ≠ 0 := by exact_mod_cast hK.ne'
  have h := quadWeighted_eval_error K s D e hs
    (fun k => if k < s then 1 / (τ - (k : ℂ)) else 0)
    (fun m => polyCoeff K (D + 1) τ k₀ m) W (ρ ^ (D + 1) / ((1 - ρ) * ‖τ - k₀‖))
    (fun k => by
      by_cases hks : k < s
      · simp only [if_pos hks]
        exact hW k hks
      · simp only [if_neg hks, norm_zero]
        exact hW0)
    (fun k hks => by
      simp only [if_pos hks]
      rw [← geom_partial_eq_poly K (D + 1) hKc τ k₀ (k : ℂ)]
      exact inv_pole_poly_approx τ k₀ (k : ℂ) hτ hρ (hk k hks) (D + 1))
    a b q₁ q₂
  have hsum : ∑ k ∈ range s, (if k < s then 1 / (τ - (k : ℂ)) else 0) *
        unitPhase (a * (k : ℝ) + b * (k : ℝ) ^ 2) =
      ∑ k ∈ range s, 1 / (τ - (k : ℂ)) * unitPhase (a * (k : ℝ) + b * (k : ℝ) ^ 2) := by
    refine sum_congr rfl fun k hk' => ?_
    rw [if_pos (mem_range.mp hk')]
  rw [hsum] at h
  exact h

end ThreeTen
end DirichletDivisor
