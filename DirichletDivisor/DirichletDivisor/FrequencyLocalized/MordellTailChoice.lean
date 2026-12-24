module

public import DirichletDivisor.FrequencyLocalized.MordellTruncTail

@[expose] public section

set_option linter.style.whitespace false

/-!
# Choosing the truncation width `Y` from the target accuracy `η`

The tail majorant integrates to `e^{-πσY²/4} · M` with `M = e^{(πR)²/(πσ/2)} · ∫ e^{-πσy²/4}`
independent of `Y`.  For `η > 0` the explicit choice
`Y = √(max(log((M+1)/η), 0) / b)`, with `b = πσ/4`, makes the tail at most `η`.
So `Y = O(√log(1/η))`.
-/

open MeasureTheory

namespace DirichletDivisor
namespace ThreeTen

/-- The `Y`-independent constant `M` in the tail bound. -/
noncomputable def tailConst (σ R : ℝ) : ℝ :=
  Real.exp ((Real.pi * R) ^ 2 / (Real.pi * σ / 2)) *
    ∫ y : ℝ, Real.exp (-(Real.pi * σ / 4) * y ^ 2)

theorem tailConst_nonneg (σ R : ℝ) (hσ : 0 < σ) : 0 ≤ tailConst σ R := by
  unfold tailConst
  refine mul_nonneg (Real.exp_pos _).le (integral_nonneg fun y => (Real.exp_pos _).le)

theorem integral_tailMajor (σ R Y : ℝ) (hσ : 0 < σ) :
    ∫ y : ℝ, tailMajor σ R Y y = Real.exp (-(Real.pi * σ / 4) * Y ^ 2) * tailConst σ R := by
  unfold tailMajor tailConst
  rw [integral_const_mul, integral_const_mul]

/-- **Explicit truncation width.** For `η > 0` there is an explicit `Y ≥ 0` whose tail majorant
integrates to at most `η`. -/
theorem exists_tail_width_le (σ R η : ℝ) (hσ : 0 < σ) (hη : 0 < η) :
    ∃ Y : ℝ, 0 ≤ Y ∧ ∫ y : ℝ, tailMajor σ R Y y ≤ η := by
  set M := tailConst σ R with hM
  have hM0 : 0 ≤ M := tailConst_nonneg σ R hσ
  have hb : 0 < Real.pi * σ / 4 := by positivity
  set L := max (Real.log ((M + 1) / η)) 0 with hL
  have hL0 : 0 ≤ L := le_max_right _ _
  refine ⟨Real.sqrt (L / (Real.pi * σ / 4)), Real.sqrt_nonneg _, ?_⟩
  rw [integral_tailMajor σ R _ hσ]
  have hsq : (Real.sqrt (L / (Real.pi * σ / 4))) ^ 2 = L / (Real.pi * σ / 4) :=
    Real.sq_sqrt (div_nonneg hL0 hb.le)
  have hbY : (Real.pi * σ / 4) * (Real.sqrt (L / (Real.pi * σ / 4))) ^ 2 = L := by
    rw [hsq]; field_simp
  have hexp : Real.exp (-(Real.pi * σ / 4) * (Real.sqrt (L / (Real.pi * σ / 4))) ^ 2) ≤
      η / (M + 1) := by
    have hlog : Real.log ((M + 1) / η) ≤ L := le_max_left _ _
    have h1 : -(Real.pi * σ / 4) * (Real.sqrt (L / (Real.pi * σ / 4))) ^ 2 = -L := by
      linear_combination -hbY
    have hpos : 0 < (M + 1) / η := by positivity
    have h2 : (M + 1) / η ≤ Real.exp L := by
      have := Real.exp_le_exp.mpr hlog
      rwa [Real.exp_log hpos] at this
    rw [h1, Real.exp_neg, inv_eq_one_div, div_le_div_iff₀ (Real.exp_pos _) (by linarith)]
    nlinarith [(div_le_iff₀ hη).mp h2]
  calc Real.exp (-(Real.pi * σ / 4) * (Real.sqrt (L / (Real.pi * σ / 4))) ^ 2) * M
      ≤ (η / (M + 1)) * M := mul_le_mul_of_nonneg_right hexp hM0
    _ ≤ η := by
      rw [div_mul_eq_mul_div, div_le_iff₀ (by linarith)]
      nlinarith

end ThreeTen
end DirichletDivisor
