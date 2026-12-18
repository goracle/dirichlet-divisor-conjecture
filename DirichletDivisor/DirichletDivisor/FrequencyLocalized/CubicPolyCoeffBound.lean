module

public import DirichletDivisor.FrequencyLocalized.CubicPoleSumEval

@[expose] public section

set_option linter.style.whitespace false

/-!
# Size of the pole-weight polynomial coefficients (WP C5)

The coefficients `polyCoeff K J τ k₀ m` of `∑_{j<J} (k-k₀)^j/(τ-k₀)^{j+1}` in the monomials
`(k/K)^m` satisfy, by the binomial theorem,

  `∑_{m<J} ‖polyCoeff m‖ ≤ ∑_{j<J} (K + ‖k₀‖)^j / ‖τ - k₀‖^{j+1}`.

When the pole is far (`‖τ - k₀‖ ≥ 2 (K + ‖k₀‖)`) this is `≤ 2/‖τ - k₀‖`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset

theorem polyCoeff_norm_sum_le (K J : ℕ) (τ k₀ : ℂ) :
    ∑ m ∈ range J, ‖polyCoeff K J τ k₀ m‖ ≤
      ∑ j ∈ range J, ((K : ℝ) + ‖k₀‖) ^ j / ‖τ - k₀‖ ^ (j + 1) := by
  have hterm : ∀ m : ℕ, ‖polyCoeff K J τ k₀ m‖ ≤ ∑ j ∈ range J,
      (if m ≤ j then ((K : ℝ) ^ m * (j.choose m : ℝ) * ‖k₀‖ ^ (j - m)) / ‖τ - k₀‖ ^ (j + 1)
        else 0) := by
    intro m
    unfold polyCoeff
    refine (norm_sum_le _ _).trans (sum_le_sum fun j _ => ?_)
    by_cases hmj : m ≤ j
    · simp only [if_pos hmj]
      refine le_of_eq ?_
      simp [norm_div, norm_mul, norm_pow]
    · simp [hmj]
  calc ∑ m ∈ range J, ‖polyCoeff K J τ k₀ m‖
      ≤ ∑ m ∈ range J, ∑ j ∈ range J,
        (if m ≤ j then ((K : ℝ) ^ m * (j.choose m : ℝ) * ‖k₀‖ ^ (j - m)) / ‖τ - k₀‖ ^ (j + 1)
          else 0) := sum_le_sum fun m _ => hterm m
    _ = ∑ j ∈ range J, ∑ m ∈ range J,
        (if m ≤ j then ((K : ℝ) ^ m * (j.choose m : ℝ) * ‖k₀‖ ^ (j - m)) / ‖τ - k₀‖ ^ (j + 1)
          else 0) := Finset.sum_comm
    _ = ∑ j ∈ range J, ((K : ℝ) + ‖k₀‖) ^ j / ‖τ - k₀‖ ^ (j + 1) := by
      refine sum_congr rfl fun j hj => ?_
      rw [← Finset.sum_filter]
      have hf : (range J).filter (fun m => m ≤ j) = range (j + 1) := by
        ext m
        have := mem_range.mp hj
        simp only [Finset.mem_filter, Finset.mem_range]
        omega
      rw [hf, ← Finset.sum_div, add_pow]
      congr 1
      refine sum_congr rfl fun m _ => ?_
      ring

/-- **Pole-sum evaluator with an explicit coefficient-size bound.** -/
theorem pole_sum_eval_error_explicit (K s D e : ℕ) (hK : 0 < K) (hs : s ≤ K) (τ k₀ : ℂ)
    (hτ : τ ≠ k₀) {ρ : ℝ} (hρ : ρ < 1) (hk : ∀ k < s, ‖((k : ℂ) - k₀) / (τ - k₀)‖ ≤ ρ)
    (W : ℝ) (hW0 : 0 ≤ W) (hW : ∀ k < s, ‖1 / (τ - (k : ℂ))‖ ≤ W)
    (a b : ℝ) (q₁ q₂ : ℤ) :
    ‖∑ k ∈ range s, 1 / (τ - (k : ℂ)) * unitPhase (a * (k : ℝ) + b * (k : ℝ) ^ 2) -
        ∑ m ∈ range (D + 1), polyCoeff K (D + 1) τ k₀ m * lowMomentEval e D K s m q₁ q₂‖ ≤
      (s : ℝ) * W * (4 * Real.pi * (|a - (q₁ : ℝ) / K| * (s : ℝ) +
        |b - (q₂ : ℝ) / (K : ℝ) ^ 2| * (s : ℝ) ^ 2)) +
        (s : ℝ) * (ρ ^ (D + 1) / ((1 - ρ) * ‖τ - k₀‖)) +
        (∑ j ∈ range (D + 1), ((K : ℝ) + ‖k₀‖) ^ j / ‖τ - k₀‖ ^ (j + 1)) * (1 / 2 : ℝ) ^ e := by
  have h := pole_sum_eval_error K s D e hK hs τ k₀ hτ hρ hk W hW0 hW a b q₁ q₂
  refine h.trans ?_
  have hb := polyCoeff_norm_sum_le K (D + 1) τ k₀
  have h2 : (0 : ℝ) ≤ (1 / 2 : ℝ) ^ e := by positivity
  have := mul_le_mul_of_nonneg_right hb h2
  linarith

end ThreeTen
end DirichletDivisor
