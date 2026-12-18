module

public import DirichletDivisor.FrequencyLocalized.CubicZeroFreq
public import DirichletDivisor.ThreeTen.ReciprocalMomentTable

@[expose] public section

set_option linter.style.whitespace false

/-!
# Near-part Taylor expansion on a short subinterval (Hiary (5.11), WP C5)

On `[w, z] ⊂ [x₀ - h, x₀ + h]`, replace `e(t x) = e(t x₀) e(t (x - x₀))` by `e(t x₀)` times the
degree-`D` Taylor polynomial of `e(t (x - x₀))`.  The `F x^l`-weighted integral changes by at most
`n R^l · 2 (2π |t| h)^D / D! · |z - w|`, and the approximant is a linear combination of the
phase-free moments `∫ F x^l (x - x₀)^r`, each of which is a closed-form quadratic-sum integral
(`CubicZeroFreq`).
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

theorem unitPhaseTaylor_continuous (D : ℕ) : Continuous fun y : ℝ => unitPhaseTaylor D y := by
  unfold unitPhaseTaylor
  refine continuous_finite_sum_aux _ _ fun m _ => ?_
  fun_prop

/-- **Taylor error for the near part**, as a comparison of two integrals. -/
theorem near_taylor_integral_error (n l D : ℕ) (a b t w z x₀ h R : ℝ) (hwz : w ≤ z)
    (hw : x₀ - h ≤ w) (hz : z ≤ x₀ + h) (hR : ∀ x ∈ Set.Icc w z, |x| ≤ R)
    (hD : 2 * Real.pi * |t| * h / ((D : ℝ) + 1) ≤ 1 / 2) :
    ‖(∫ x in w..z, quadSumF n a b x * (((x : ℂ)) ^ l * unitPhase (t * x))) -
        ∫ x in w..z, quadSumF n a b x *
          (((x : ℂ)) ^ l * (unitPhase (t * x₀) * unitPhaseTaylor D (t * (x - x₀))))‖ ≤
      (n : ℝ) * R ^ l * (2 * (2 * Real.pi * |t| * h) ^ D / (D.factorial : ℝ)) * |z - w| := by
  have hF := quadSumF_continuous n a b
  have hp : Continuous fun x : ℝ => ((x : ℂ)) ^ l := by fun_prop
  have h1 : Continuous fun x : ℝ => quadSumF n a b x * (((x : ℂ)) ^ l * unitPhase (t * x)) :=
    hF.mul (hp.mul (unitPhase_continuous.comp (continuous_const.mul continuous_id)))
  have h2 : Continuous fun x : ℝ => quadSumF n a b x *
      (((x : ℂ)) ^ l * (unitPhase (t * x₀) * unitPhaseTaylor D (t * (x - x₀)))) :=
    hF.mul (hp.mul (continuous_const.mul ((unitPhaseTaylor_continuous D).comp
      (continuous_const.mul (continuous_id.sub continuous_const)))))
  rw [← intervalIntegral.integral_sub (h1.intervalIntegrable _ _) (h2.intervalIntegrable _ _)]
  have hbound := intervalIntegral.norm_integral_le_of_norm_le_const (a := w) (b := z)
    (f := fun x : ℝ => quadSumF n a b x * (((x : ℂ)) ^ l * unitPhase (t * x)) -
      quadSumF n a b x *
        (((x : ℂ)) ^ l * (unitPhase (t * x₀) * unitPhaseTaylor D (t * (x - x₀)))))
    (C := (n : ℝ) * R ^ l * (2 * (2 * Real.pi * |t| * h) ^ D / (D.factorial : ℝ)))
    (by
      intro x hx
      rw [Set.uIoc_of_le hwz] at hx
      have hxI : x ∈ Set.Icc w z := ⟨hx.1.le, hx.2⟩
      have hdx : |x - x₀| ≤ h := by
        rw [abs_le]
        constructor <;> linarith [hx.1, hx.2]
      have hy : |t * (x - x₀)| ≤ |t| * h := by
        rw [abs_mul]
        exact mul_le_mul_of_nonneg_left hdx (abs_nonneg t)
      have hy2 : 2 * Real.pi * |t * (x - x₀)| ≤ 2 * Real.pi * |t| * h := by
        have := mul_le_mul_of_nonneg_left hy (by positivity : (0 : ℝ) ≤ 2 * Real.pi)
        linarith
      have hTay := norm_unitPhase_sub_taylor_le D (t * (x - x₀)) (by
        rw [norm_twoPiI_real]
        rw [Nat.cast_succ]
        exact (div_le_div_of_nonneg_right hy2 (by positivity)).trans hD)
      rw [norm_twoPiI_real] at hTay
      have hsplit : quadSumF n a b x * (((x : ℂ)) ^ l * unitPhase (t * x)) -
          quadSumF n a b x *
            (((x : ℂ)) ^ l * (unitPhase (t * x₀) * unitPhaseTaylor D (t * (x - x₀)))) =
          quadSumF n a b x * (((x : ℂ)) ^ l * (unitPhase (t * x₀) *
            (unitPhase (t * (x - x₀)) - unitPhaseTaylor D (t * (x - x₀))))) := by
        have : unitPhase (t * x) = unitPhase (t * x₀) * unitPhase (t * (x - x₀)) := by
          rw [← unitPhase_add]; congr 1; ring
        rw [this]; ring
      rw [hsplit, norm_mul, norm_mul, norm_mul, unitPhase_norm, one_mul, norm_pow,
        Complex.norm_real, Real.norm_eq_abs]
      have hxR : |x| ^ l ≤ R ^ l := pow_le_pow_left₀ (abs_nonneg x) (hR x hxI) l
      have hFn := quadSumF_norm_le n a b x
      have hT2 : ‖unitPhase (t * (x - x₀)) - unitPhaseTaylor D (t * (x - x₀))‖ ≤
          2 * (2 * Real.pi * |t| * h) ^ D / (D.factorial : ℝ) := by
        refine hTay.trans ?_
        have hpow : (2 * Real.pi * |t * (x - x₀)|) ^ D ≤ (2 * Real.pi * |t| * h) ^ D :=
          pow_le_pow_left₀ (by positivity) hy2 D
        have hfac : (0 : ℝ) < (D.factorial : ℝ) := by exact_mod_cast Nat.factorial_pos D
        rw [div_mul_eq_mul_div, div_le_div_iff_of_pos_right hfac]
        nlinarith [hpow]
      calc ‖quadSumF n a b x‖ * (|x| ^ l * ‖unitPhase (t * (x - x₀)) -
              unitPhaseTaylor D (t * (x - x₀))‖)
          ≤ (n : ℝ) * (R ^ l * (2 * (2 * Real.pi * |t| * h) ^ D / (D.factorial : ℝ))) := by
            apply mul_le_mul hFn _ (by positivity) (by positivity)
            exact mul_le_mul hxR hT2 (norm_nonneg _)
              (le_trans (pow_nonneg (abs_nonneg x) l) hxR)
        _ = _ := by ring)
  exact hbound

/-- The Taylor-approximant integral as a finite combination of phase-free moments
`∫ F x^l (x - x₀)^r`. -/
theorem near_taylor_integral_expand (n l D : ℕ) (a b t w z x₀ : ℝ) :
    (∫ x in w..z, quadSumF n a b x *
          (((x : ℂ)) ^ l * (unitPhase (t * x₀) * unitPhaseTaylor D (t * (x - x₀))))) =
      unitPhase (t * x₀) * ∑ r ∈ range D,
        ((2 * (Real.pi : ℂ) * Complex.I * (t : ℂ)) ^ r / (r.factorial : ℂ)) *
          ∫ x in w..z, quadSumF n a b x * (((x : ℂ)) ^ l * ((x : ℂ) - (x₀ : ℂ)) ^ r) := by
  have hF := quadSumF_continuous n a b
  have hp : Continuous fun x : ℝ => ((x : ℂ)) ^ l := by fun_prop
  have hterm : ∀ r : ℕ, Continuous fun x : ℝ =>
      quadSumF n a b x * (((x : ℂ)) ^ l * ((x : ℂ) - (x₀ : ℂ)) ^ r) := fun r => by
    have : Continuous fun x : ℝ => ((x : ℂ) - (x₀ : ℂ)) ^ r := by fun_prop
    exact hF.mul (hp.mul this)
  have e : ∀ x : ℝ, quadSumF n a b x *
        (((x : ℂ)) ^ l * (unitPhase (t * x₀) * unitPhaseTaylor D (t * (x - x₀)))) =
      unitPhase (t * x₀) * ∑ r ∈ range D,
        ((2 * (Real.pi : ℂ) * Complex.I * (t : ℂ)) ^ r / (r.factorial : ℂ)) *
          (quadSumF n a b x * (((x : ℂ)) ^ l * ((x : ℂ) - (x₀ : ℂ)) ^ r)) := by
    intro x
    unfold unitPhaseTaylor
    simp only [Finset.mul_sum]
    refine Finset.sum_congr rfl fun r _ => ?_
    have hpow : (2 * (Real.pi : ℂ) * Complex.I * ((t * (x - x₀) : ℝ) : ℂ)) ^ r =
        (2 * (Real.pi : ℂ) * Complex.I * (t : ℂ)) ^ r * ((x : ℂ) - (x₀ : ℂ)) ^ r := by
      rw [← mul_pow]
      congr 1
      push_cast
      ring
    rw [hpow]
    ring
  simp only [e]
  rw [intervalIntegral.integral_const_mul]
  first
    | rw [intervalIntegral.integral_finset_sum]
    | rw [intervalIntegral.integral_finsetSum]
  · congr 1
    refine Finset.sum_congr rfl fun r _ => ?_
    rw [intervalIntegral.integral_const_mul]
  · intro r _
    exact (continuous_const.mul (hterm r)).intervalIntegrable _ _

end ThreeTen
end DirichletDivisor
