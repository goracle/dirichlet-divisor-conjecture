import DirichletDivisor.BandKernelTaylor
import DirichletDivisor.BandCentral

set_option linter.style.whitespace false

open MeasureTheory

namespace DirichletDivisor
namespace ThreeTen

/-- Coefficients of the polynomial evaluator: `((2πi)^m / m!).re · dilMom m`. -/
noncomputable def dilCoef (m : ℕ) : ℝ :=
  (((2 * Real.pi * Complex.I) ^ m / (m.factorial : ℂ)).re) * dilMom m

/-- `∫_{1/2}^{1} s^{-m} ds`, a closed-form constant. -/
noncomputable def sInt (m : ℕ) : ℝ := ∫ s in (1 / 2 : ℝ)..1, (s⁻¹) ^ m

theorem dilTaylor_eq (n : ℕ) (ζ : ℝ) :
    dilTaylor n ζ = ∑ m ∈ Finset.range n, dilCoef m * ζ ^ m := by
  unfold dilTaylor dilCoef
  apply Finset.sum_congr rfl
  intro m _
  have h : (2 * (Real.pi : ℂ) * Complex.I * (ζ : ℂ)) ^ m / (m.factorial : ℂ)
      = ((2 * (Real.pi : ℂ) * Complex.I) ^ m / (m.factorial : ℂ)) * ((ζ ^ m : ℝ) : ℂ) := by
    push_cast
    rw [mul_pow]
    ring
  rw [h]
  have hre : (((2 * (Real.pi : ℂ) * Complex.I) ^ m / (m.factorial : ℂ)) * ((ζ ^ m : ℝ) : ℂ)).re
      = ((2 * (Real.pi : ℂ) * Complex.I) ^ m / (m.factorial : ℂ)).re * ζ ^ m := by
    first
      | exact Complex.re_mul_ofReal _ _
      | simp [Complex.mul_re]
  rw [hre]
  ring

theorem hb_of_Tl (N A T : ℝ) (hA : 0 ≤ A) (hN : 1 ≤ N)
    (hTl : 2 * (2 * A * Real.log N / dilC) ^ 2 ≤ T) :
    A * Real.log N ≤ (dilC / 2) * Real.sqrt (T / 2) := by
  have hd := dilC_pos
  have hlog : 0 ≤ Real.log N := Real.log_nonneg hN
  have hsq : (2 * A * Real.log N / dilC) ^ 2 ≤ T / 2 := by linarith
  have hs : 2 * A * Real.log N / dilC ≤ Real.sqrt (T / 2) := Real.le_sqrt_of_sq_le hsq
  have := mul_le_mul_of_nonneg_left hs (show 0 ≤ dilC / 2 by linarith)
  have e : dilC / 2 * (2 * A * Real.log N / dilC) = A * Real.log N := by field_simp
  linarith

open Classical in
/-- The fast column evaluation: a polynomial in `T x` (`x = colDist`) with the explicit
coefficients `dilCoef m · sInt m`; `0` for far columns. -/
noncomputable def colFast (T N A : ℝ) (n : ℕ) (a : ℕ) : ℝ :=
  if colDist N a < nearThreshold T N A then
    T⁻¹ * ∑ m ∈ Finset.range n, dilCoef m * (T * colDist N a) ^ m * sInt m
  else 0

theorem near_poly_integral (T x : ℝ) (n : ℕ) :
    ∫ s in (1 / 2 : ℝ)..1, dilTaylor n (T / s * x)
      = ∑ m ∈ Finset.range n, dilCoef m * (T * x) ^ m * sInt m := by
  have hne : ∀ s ∈ Set.uIcc (1 / 2 : ℝ) 1, s ≠ 0 := by
    intro s hs
    rw [Set.uIcc_of_le (by norm_num)] at hs
    have := hs.1
    intro h0
    rw [h0] at this
    norm_num at this
  have hcont : ∀ m : ℕ, ContinuousOn (fun s : ℝ => (s⁻¹) ^ m) (Set.uIcc (1 / 2 : ℝ) 1) :=
    fun m => (continuousOn_id.inv₀ hne).pow m
  have e1 : ∀ s : ℝ, s ≠ 0 → dilTaylor n (T / s * x)
      = ∑ m ∈ Finset.range n, (dilCoef m * (T * x) ^ m) * (s⁻¹) ^ m := by
    intro s hs
    rw [dilTaylor_eq]
    apply Finset.sum_congr rfl
    intro m _
    rw [show T / s * x = (T * x) * s⁻¹ by field_simp, mul_pow]
    ring
  have hcongr : ∫ s in (1 / 2 : ℝ)..1, dilTaylor n (T / s * x)
      = ∫ s in (1 / 2 : ℝ)..1, ∑ m ∈ Finset.range n, (dilCoef m * (T * x) ^ m) * (s⁻¹) ^ m := by
    apply intervalIntegral.integral_congr
    intro s hs
    exact e1 s (hne s hs)
  rw [hcongr]
  have hfs : ∫ s in (1 / 2 : ℝ)..1, ∑ m ∈ Finset.range n, (dilCoef m * (T * x) ^ m) * (s⁻¹) ^ m
      = ∑ m ∈ Finset.range n, ∫ s in (1 / 2 : ℝ)..1, (dilCoef m * (T * x) ^ m) * (s⁻¹) ^ m := by
    first
      | exact intervalIntegral.integral_finsetSum
          (fun m _ => ((continuousOn_const.mul (hcont m))).intervalIntegrable)
      | exact intervalIntegral.integral_finset_sum
          (fun m _ => ((continuousOn_const.mul (hcont m))).intervalIntegrable)
  rw [hfs]
  apply Finset.sum_congr rfl
  intro m _
  rw [intervalIntegral.integral_const_mul]
  unfold sInt
  ring

end ThreeTen
end DirichletDivisor
