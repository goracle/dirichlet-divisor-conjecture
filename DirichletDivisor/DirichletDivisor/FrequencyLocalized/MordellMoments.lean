module

public import DirichletDivisor.FrequencyLocalized.MordellSeries
public import Mathlib.MeasureTheory.Integral.Gamma
public import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral

@[expose] public section

set_option linter.style.whitespace false

/-!
# Half-line Gaussian moments

`gaussMoment σ n = ∫_{y>0} y^n e^{-πσy²} dy`, with the closed form
`(πσ)^{-(n+1)/2} Γ((n+1)/2) / 2` and the recursion `M_{n+2} = (n+1)/(2πσ) · M_n`.
These are the coefficients of the entire (in `v`) series for `E(σ,v)` used by the Mordell
evaluator in the regime `v² ≲ σ log(1/ε)`.
-/

namespace DirichletDivisor
namespace ThreeTen

open MeasureTheory Set

/-- `M_n(σ) = ∫_{y>0} y^n e^{-πσy²} dy`. -/
noncomputable def gaussMoment (σ : ℝ) (n : ℕ) : ℝ :=
  ∫ y in Ioi (0 : ℝ), y ^ n * Real.exp (-(Real.pi * σ) * y ^ 2)

theorem gaussMoment_eq (σ : ℝ) (hσ : 0 < σ) (n : ℕ) :
    gaussMoment σ n =
      (Real.pi * σ) ^ (-((n : ℝ) + 1) / 2) * (1 / 2) * Real.Gamma (((n : ℝ) + 1) / 2) := by
  have hb : 0 < Real.pi * σ := mul_pos Real.pi_pos hσ
  have hq : (-1 : ℝ) < (n : ℝ) := by
    have : (0 : ℝ) ≤ n := Nat.cast_nonneg n
    linarith
  have h := integral_rpow_mul_exp_neg_mul_rpow (p := 2) (q := (n : ℝ)) (b := Real.pi * σ)
    two_pos hq hb
  have h2 : gaussMoment σ n =
      ∫ y in Ioi (0 : ℝ), y ^ (n : ℝ) * Real.exp (-(Real.pi * σ) * y ^ (2 : ℝ)) := by
    unfold gaussMoment
    refine setIntegral_congr_fun measurableSet_Ioi (fun y _ => ?_)
    simp only [Real.rpow_natCast, Real.rpow_two]
  rw [h2, h]

theorem gaussMoment_succ_succ (σ : ℝ) (hσ : 0 < σ) (n : ℕ) :
    gaussMoment σ (n + 2) = ((n : ℝ) + 1) / (2 * Real.pi * σ) * gaussMoment σ n := by
  have hb : 0 < Real.pi * σ := mul_pos Real.pi_pos hσ
  rw [gaussMoment_eq σ hσ, gaussMoment_eq σ hσ]
  have hexp : -(((n + 2 : ℕ) : ℝ) + 1) / 2 = -((n : ℝ) + 1) / 2 + (-1) := by
    push_cast; ring
  have hG : (((n + 2 : ℕ) : ℝ) + 1) / 2 = ((n : ℝ) + 1) / 2 + 1 := by
    push_cast; ring
  have hne : ((n : ℝ) + 1) / 2 ≠ 0 := by positivity
  rw [hexp, hG, Real.rpow_add hb, Real.rpow_neg_one, Real.Gamma_add_one hne]
  have hp : Real.pi * σ ≠ 0 := hb.ne'
  field_simp

theorem gaussMoment_zero (σ : ℝ) (hσ : 0 < σ) : gaussMoment σ 0 = 1 / (2 * Real.sqrt σ) := by
  rw [gaussMoment_eq σ hσ]
  have hb : 0 < Real.pi * σ := mul_pos Real.pi_pos hσ
  have hG : Real.Gamma ((((0 : ℕ) : ℝ) + 1) / 2) = Real.sqrt Real.pi := by
    have h : (((0 : ℕ) : ℝ) + 1) / 2 = 1 / 2 := by norm_num
    rw [h, Real.Gamma_one_half_eq]
  rw [hG]
  have : (Real.pi * σ) ^ (-(((0 : ℕ) : ℝ) + 1) / 2) = (Real.sqrt Real.pi * Real.sqrt σ)⁻¹ := by
    rw [← Real.sqrt_mul Real.pi_pos.le, Real.sqrt_eq_rpow, ← Real.rpow_neg hb.le]
    congr 1
    push_cast; ring
  rw [this]
  have hs : 0 < Real.sqrt σ := Real.sqrt_pos.2 hσ
  have hp : 0 < Real.sqrt Real.pi := Real.sqrt_pos.2 Real.pi_pos
  field_simp

theorem gaussMoment_one (σ : ℝ) (hσ : 0 < σ) : gaussMoment σ 1 = 1 / (2 * Real.pi * σ) := by
  rw [gaussMoment_eq σ hσ]
  have hb : 0 < Real.pi * σ := mul_pos Real.pi_pos hσ
  have hG : Real.Gamma ((((1 : ℕ) : ℝ) + 1) / 2) = 1 := by
    norm_num
  rw [hG]
  have : (Real.pi * σ) ^ (-(((1 : ℕ) : ℝ) + 1) / 2) = (Real.pi * σ)⁻¹ := by
    rw [← Real.rpow_neg_one]
    congr 1
    push_cast; ring
  rw [this]
  have hp : Real.pi * σ ≠ 0 := hb.ne'
  field_simp

end ThreeTen
end DirichletDivisor
