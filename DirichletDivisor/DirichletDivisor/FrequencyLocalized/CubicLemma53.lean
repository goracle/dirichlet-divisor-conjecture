module

public import DirichletDivisor.FrequencyLocalized.CubicParamChoice

@[expose] public section

set_option linter.style.whitespace false

/-!
# Lemma 5.3, accuracy part (WP C5)

Existence of evaluator parameters achieving any prescribed accuracy, in the two regimes:

* `lemma53_far_accuracy`: `t` is separated from the poles `0, …, s-1` (by `δ`) and the poles lie in
  a ball of radius `R < |t - k₀|`; a single closed-form far evaluation is accurate to `η`;
* `lemma53_near_accuracy`: no hypothesis on `t`; a midpoint-rule partition of the interval with
  zero-frequency corrections is accurate to `η` (`near_partition_accuracy`).

The cost bounds and the `ν`, `Λ` parameter ranges of the paper are not formalized here.
-/

open Finset Filter

namespace DirichletDivisor
namespace ThreeTen

/-- **Lemma 5.3, far regime.** -/
theorem lemma53_far_accuracy (s l : ℕ) (a b t w z k₀ R δ : ℝ) (hR0 : 0 ≤ R)
    (hR : ∀ k : ℕ, k < s → |(k : ℝ) - k₀| ≤ R) (hd : R < |t - k₀|) (hδ0 : 0 < δ)
    (hδ : ∀ k : ℕ, k < s → δ ≤ |t - (k : ℝ)|) (η : ℝ) (hη : 0 < η) :
    ∃ K D e : ℕ, 0 < K ∧ s ≤ K ∧
      ‖(∫ x in w..z, quadSumF s a b x * (((x : ℂ)) ^ l * unitPhase (t * x))) -
        farEval K s D e l t w z (k₀ : ℂ) ⌊(a - z) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋
          ⌊(a - w) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋‖ ≤ η := by
  have hpos : 0 < |t - k₀| := lt_of_le_of_lt hR0 hd
  have hρ0 : 0 ≤ R / |t - k₀| := div_nonneg hR0 hpos.le
  have hρ : R / |t - k₀| < 1 := (div_lt_one hpos).2 hd
  have hW0 : 0 ≤ 1 / δ := by positivity
  obtain ⟨K, D, e, hK, hs, hb⟩ :=
    far_budget_small s l (R / |t - k₀|) (1 / δ) hρ0 hρ hW0 a b t w z (k₀ : ℂ) η hη
  exact ⟨K, D, e, hK, hs,
    (far_piece_eval_error_of_dist K s D e l hK hs a b t w z k₀ R δ hR0 hR hd hδ0 hδ _ _ _ _).trans
      hb⟩

/-- **Lemma 5.3, near regime** (no hypothesis on `t`). -/
theorem lemma53_near_accuracy (s l : ℕ) (hs1 : 1 ≤ s) (a b t w z R : ℝ) (hwz : w ≤ z)
    (hR : ∀ x ∈ Set.Icc w z, |x| ≤ R) (η : ℝ) (hη : 0 < η) :
    ∃ N K D e : ℕ, 0 < N ∧ 0 < K ∧ s ≤ K ∧
      ‖(∫ x in w..z, quadSumF (s + 1) a b x * (((x : ℂ)) ^ l * unitPhase (t * x))) -
        ∑ i ∈ range N, nearEval K s D e l 1 a b t (w + ((i : ℝ) + 1 / 2) * ((z - w) / N))
          (w + (i : ℝ) * ((z - w) / N)) (w + ((i : ℝ) + 1) * ((z - w) / N))
          ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)
          ⌊(a + 2 * b - (w + ((i : ℝ) + 1) * ((z - w) / N))) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋
          ⌊(a + 2 * b - (w + (i : ℝ) * ((z - w) / N))) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋‖ ≤ η :=
  near_partition_accuracy s l hs1 a b t w z R hwz hR η hη

end ThreeTen
end DirichletDivisor
