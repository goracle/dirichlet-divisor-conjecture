module

public import DirichletDivisor.FrequencyLocalized.QuadOuterPolyWeight

@[expose] public section

set_option linter.style.whitespace false

/-!
# Glue: polynomial-weighted outer integral = `∑ p_r quadPowInt r j`

If the `x`-weight `F` is within `ε` of `∑_{r<d} p_r x^r` on `[0,w]`, the full double integral
`∫_0^K y^j e(cy³+ηy) ∫_0^w F(x) e((α-θy)x - βx²) dx dy` differs from `∑ p_r · quadPowInt r j` by at
most `ε w K^{j+1}`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem quadOuter_poly_glue (η α β θ c w K ε : ℝ) (hβ : β ≠ 0) (hw : 0 ≤ w) (hK : 0 ≤ K)
    (p : ℕ → ℂ) (d : ℕ) (F : ℝ → ℂ) (hF : Continuous F)
    (hε : ∀ x ∈ Set.Icc (0 : ℝ) w, ‖F x - ∑ r ∈ Finset.range d, p r * (x : ℂ) ^ r‖ ≤ ε)
    (j : ℕ) :
    ‖(∫ y in (0 : ℝ)..K, (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
          ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
        ∫ x in (0 : ℝ)..w, F x * quadPhase (α - θ * y) β (x : ℂ)) -
      ∑ r ∈ Finset.range d, p r * quadPowInt η α β θ c w K r j‖ ≤ ε * w * K ^ (j + 1) := by
  have hpow : ∀ r ∈ Finset.range d, p r * quadPowInt η α β θ c w K r j =
      ∫ y in (0 : ℝ)..K, p r * quadOuterTermPow η α β θ c w j r y := by
    intro r _
    rw [intervalIntegral.integral_const_mul, quadOuterTermPow_integral_eq η α β θ c w K hβ]
  rw [Finset.sum_congr rfl hpow, ← intervalIntegral.integral_finsetSum
    (fun r _ => ((quadOuterTermPow_continuous η α β θ c w j r).const_mul (p r)).intervalIntegrable _ _)]
  have hF' : ∀ y : ℝ, Continuous fun x : ℝ => F x * quadPhase (α - θ * y) β (x : ℂ) :=
    fun y => hF.mul (quadPhase_real_continuous _ _)
  have hcont1 : Continuous fun y : ℝ => (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) *
      Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
        ∫ x in (0 : ℝ)..w, F x * quadPhase (α - θ * y) β (x : ℂ) := by
    have hjoint : Continuous (Function.uncurry fun (y x : ℝ) =>
        F x * quadPhase (α - θ * y) β (x : ℂ)) := by
      have : Continuous fun q : ℝ × ℝ => F q.2 := hF.comp continuous_snd
      refine this.mul ?_
      unfold quadPhase
      fun_prop
    have hin : Continuous fun y : ℝ => ∫ x in (0 : ℝ)..w,
        F x * quadPhase (α - θ * y) β (x : ℂ) :=
      intervalIntegral.continuous_parametric_intervalIntegral_of_continuous' hjoint 0 w
    refine Continuous.mul ?_ hin
    fun_prop
  rw [← intervalIntegral.integral_sub (hcont1.intervalIntegrable _ _)
    (Continuous.intervalIntegrable (continuous_finsetSum _ fun r _ =>
      (quadOuterTermPow_continuous η α β θ c w j r).const_mul (p r)) _ _)]
  have hbound := intervalIntegral.norm_integral_le_of_norm_le_const (a := 0) (b := K)
    (C := ε * w * K ^ j)
    (f := fun y : ℝ => (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
          ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
        (∫ x in (0 : ℝ)..w, F x * quadPhase (α - θ * y) β (x : ℂ)) -
      ∑ r ∈ Finset.range d, p r * quadOuterTermPow η α β θ c w j r y)
    (fun y hy => by
      rw [Set.uIoc_of_le hK] at hy
      have hpoly : (∑ r ∈ Finset.range d, p r * quadOuterTermPow η α β θ c w j r y) =
          (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
          quadPolyInner (α - θ * y) β w p d := by
        rw [quadPolyInner_eq, Finset.mul_sum]
        refine Finset.sum_congr rfl fun r _ => ?_
        unfold quadOuterTermPow
        ring
      rw [hpoly, ← mul_sub, norm_mul]
      have h1 := quadPoly_approx_err (α - θ * y) β w ε hw p d F hF hε
      have h2 : ‖((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))‖ ≤ K ^ j := by
        rw [norm_mul, Complex.norm_exp, norm_pow, Complex.norm_real]
        have : (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ))).re
            = 0 := by
          simp [Complex.mul_re, Complex.mul_im, ← Complex.ofReal_pow]
        rw [this, Real.exp_zero, mul_one]
        exact pow_le_pow_left₀ (abs_nonneg y)
          (by rw [abs_of_nonneg hy.1.le]; exact hy.2) j
      calc _ ≤ K ^ j * (ε * w) :=
            mul_le_mul h2 h1 (norm_nonneg _) (by positivity)
        _ = ε * w * K ^ j := by ring)
  refine hbound.trans ?_
  rw [sub_zero, abs_of_nonneg hK]
  have : ε * w * K ^ j * K = ε * w * K ^ (j + 1) := by ring
  linarith

end ThreeTen
end DirichletDivisor
