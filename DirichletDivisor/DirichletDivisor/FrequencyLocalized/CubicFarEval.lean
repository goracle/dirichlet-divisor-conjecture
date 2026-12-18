module

public import DirichletDivisor.FrequencyLocalized.CubicFarPart
public import DirichletDivisor.FrequencyLocalized.CubicPolePowEval

@[expose] public section

set_option linter.style.whitespace false

/-!
# Far-part evaluator with explicit error budget (Hiary Lemma 5.3, WP C5)

Plugs `pole_pow_sum_eval_error` into `far_integral_poleSums` /
`far_eval_error_of_pole_bounds`.  The evaluator uses only rational frequencies `q₁/K`, `q₂/K²`
and polynomial weights, via `lowMomentEval`.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

/-- The `lowMomentEval`-based evaluator for the pole sum of order `r`. -/
noncomputable def poleEval (K s D e r : ℕ) (τ k₀ : ℂ) (q₁ q₂ : ℤ) : ℂ :=
  ∑ m ∈ range (r * D + 1), ((polePoly K D τ k₀) ^ r).coeff m *
    lowMomentEval e (r * D) K s m q₁ q₂

/-- The error budget of `pole_pow_sum_eval_error`. -/
noncomputable def poleBound (K s D e r : ℕ) (ρ W : ℝ) (τ k₀ : ℂ) (a b : ℝ) (q₁ q₂ : ℤ) : ℝ :=
  (s : ℝ) * W ^ r * (4 * Real.pi * (|a - (q₁ : ℝ) / K| * (s : ℝ) +
        |b - (q₂ : ℝ) / (K : ℝ) ^ 2| * (s : ℝ) ^ 2)) +
    (s : ℝ) * ((r : ℝ) * (W + poleTail ρ D τ k₀) ^ (r - 1) * poleTail ρ D τ k₀) +
    (∑ m ∈ range (r * D + 1), ‖((polePoly K D τ k₀) ^ r).coeff m‖) * (1 / 2 : ℝ) ^ e

/-- Single pole-sum evaluator accuracy, restated with `poleSum`, `poleEval`, `poleBound`. -/
theorem poleSum_eval_error (K s D e r : ℕ) (hK : 0 < K) (hs : s ≤ K) (τ k₀ : ℂ)
    (hτ : τ ≠ k₀) {ρ : ℝ} (hρ0 : 0 ≤ ρ) (hρ : ρ < 1)
    (hk : ∀ k < s, ‖((k : ℂ) - k₀) / (τ - k₀)‖ ≤ ρ)
    (W : ℝ) (hW0 : 0 ≤ W) (hW : ∀ k < s, ‖1 / (τ - (k : ℂ))‖ ≤ W)
    (a b : ℝ) (q₁ q₂ : ℤ) :
    ‖poleSum s r τ a b - poleEval K s D e r τ k₀ q₁ q₂‖ ≤
      poleBound K s D e r ρ W τ k₀ a b q₁ q₂ :=
  pole_pow_sum_eval_error K s D e r hK hs τ k₀ hτ hρ0 hρ hk W hW0 hW a b q₁ q₂

/-- **Far-part evaluator.**  For `s ≤ K` terms, the far boundary integral
`∫_w^z F(s; a-x, b) x^l e(t x) dx` is approximated by the finite combination of
`poleEval`s below, with the explicit error budget on the right. -/
theorem far_integral_eval_error (K s D e l : ℕ) (hK : 0 < K) (hs : s ≤ K)
    (a b t w z : ℝ) (k₀ : ℂ) (hnz : ∀ m < s, t - (m : ℝ) ≠ 0) (hτ : (t : ℂ) ≠ k₀)
    {ρ : ℝ} (hρ0 : 0 ≤ ρ) (hρ : ρ < 1)
    (hk : ∀ k < s, ‖((k : ℂ) - k₀) / ((t : ℂ) - k₀)‖ ≤ ρ)
    (W : ℝ) (hW0 : 0 ≤ W) (hW : ∀ k < s, ‖1 / ((t : ℂ) - (k : ℂ))‖ ≤ W)
    (qz₁ qz₂ qw₁ qw₂ : ℤ) :
    ‖(∫ x in w..z, quadSumF s a b x * (((x : ℂ)) ^ l * unitPhase (t * x))) -
        ∑ i ∈ range (l + 1), farCoeff l i *
          ((z : ℂ) ^ i * unitPhase (t * z) *
              poleEval K s D e (l - i + 1) (t : ℂ) k₀ qz₁ qz₂ -
            (w : ℂ) ^ i * unitPhase (t * w) *
              poleEval K s D e (l - i + 1) (t : ℂ) k₀ qw₁ qw₂)‖ ≤
      ∑ i ∈ range (l + 1), ‖farCoeff l i‖ *
        (|z| ^ i * poleBound K s D e (l - i + 1) ρ W (t : ℂ) k₀ (a - z) b qz₁ qz₂ +
          |w| ^ i * poleBound K s D e (l - i + 1) ρ W (t : ℂ) k₀ (a - w) b qw₁ qw₂) := by
  rw [far_integral_poleSums s l a b t w z hnz]
  exact far_eval_error_of_pole_bounds s l t w z
    (fun i => poleEval K s D e (l - i + 1) (t : ℂ) k₀ qz₁ qz₂)
    (fun i => poleEval K s D e (l - i + 1) (t : ℂ) k₀ qw₁ qw₂)
    (fun i => poleBound K s D e (l - i + 1) ρ W (t : ℂ) k₀ (a - z) b qz₁ qz₂)
    (fun i => poleBound K s D e (l - i + 1) ρ W (t : ℂ) k₀ (a - w) b qw₁ qw₂)
    a b
    (fun i _ => poleSum_eval_error K s D e (l - i + 1) hK hs (t : ℂ) k₀ hτ hρ0 hρ hk W hW0 hW
      (a - z) b qz₁ qz₂)
    (fun i _ => poleSum_eval_error K s D e (l - i + 1) hK hs (t : ℂ) k₀ hτ hρ0 hρ hk W hW0 hW
      (a - w) b qw₁ qw₂)

end ThreeTen
end DirichletDivisor
