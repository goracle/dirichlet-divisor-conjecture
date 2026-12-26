module

public import DirichletDivisor.FrequencyLocalized.MordellKernelLink
public import DirichletDivisor.FrequencyLocalized.MordellPeeledBound

@[expose] public section

set_option linter.style.whitespace false

/-!
# Base bound for the Mordell kernel on `|u| ≤ 1/2`

`‖mordellK τ u‖ ≤ 3 / √(2τ)` for `|u| ≤ 1/2`, `τ > 0`.  This is the `Bhalf` hypothesis of the
boundary evaluators, and (with `mordellK_integerShift_norm_le`) bounds every boundary term of the
reciprocity iteration.  Proof: `|cosh(πθy)| ≥ e^{|a|}/3` with `a = πy√2/2`, and the numerator has
modulus `≤ e^{-πσy² + |a|}` when `|u| ≤ 1/2`.
-/

open MeasureTheory

namespace DirichletDivisor
namespace ThreeTen

theorem norm_cosh_mordell_ge (y : ℝ) :
    Real.exp (Real.pi * |y| * (Real.sqrt 2 / 2)) / 3 ≤
      ‖Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))‖ := by
  set a : ℝ := Real.pi * y * (Real.sqrt 2 / 2) with ha
  have hz : (Real.pi : ℂ) * mordellTheta * (y : ℂ) = (a : ℂ) + (a : ℂ) * Complex.I := by
    rw [mordellTheta_eq, ha]
    push_cast
    ring
  have habs : Real.pi * |y| * (Real.sqrt 2 / 2) = |a| := by
    rw [ha, abs_mul, abs_mul, abs_of_pos Real.pi_pos, abs_of_pos (by positivity : 0 < Real.sqrt 2 / 2)]
  rw [habs, hz]
  have hc : Complex.cosh ((a : ℂ) + (a : ℂ) * Complex.I) =
      ((Real.cosh a * Real.cos a : ℝ) : ℂ) + ((Real.sinh a * Real.sin a : ℝ) : ℂ) * Complex.I := by
    rw [Complex.cosh_add, Complex.cosh_mul_I, Complex.sinh_mul_I, ← Complex.ofReal_cosh,
      ← Complex.ofReal_sinh, ← Complex.ofReal_cos, ← Complex.ofReal_sin]
    push_cast
    ring
  have hone : 1 ≤ ‖Complex.cosh ((a : ℂ) + (a : ℂ) * Complex.I)‖ := by
    rw [← hz]; exact one_le_norm_cosh_mordell y
  have hsq : ‖Complex.cosh ((a : ℂ) + (a : ℂ) * Complex.I)‖ ^ 2 =
      Real.sinh a ^ 2 + Real.cos a ^ 2 := by
    rw [hc, Complex.sq_norm, Complex.normSq_add_mul_I]
    have hcosh : Real.cosh a ^ 2 = Real.sinh a ^ 2 + 1 := Real.cosh_sq a
    have hcos : Real.cos a ^ 2 = 1 - Real.sin a ^ 2 := Real.cos_sq' a
    calc (Real.cosh a * Real.cos a) ^ 2 + (Real.sinh a * Real.sin a) ^ 2
        = Real.cosh a ^ 2 * Real.cos a ^ 2 + Real.sinh a ^ 2 * Real.sin a ^ 2 := by ring
      _ = (Real.sinh a ^ 2 + 1) * (1 - Real.sin a ^ 2) + Real.sinh a ^ 2 * Real.sin a ^ 2 := by
          rw [hcosh, hcos]
      _ = Real.sinh a ^ 2 + Real.cos a ^ 2 := by
          rw [hcos]; ring
  have hge : Real.sinh a ^ 2 ≤ ‖Complex.cosh ((a : ℂ) + (a : ℂ) * Complex.I)‖ ^ 2 := by
    rw [hsq]; nlinarith [sq_nonneg (Real.cos a)]
  by_cases h1 : |a| ≤ 1
  · have : Real.exp |a| ≤ 3 := by
      calc Real.exp |a| ≤ Real.exp 1 := Real.exp_le_exp.mpr h1
        _ ≤ 3 := by
          have := Real.exp_one_lt_d9
          linarith
    linarith
  · push Not at h1
    -- |sinh a| ≥ e^{|a|}(1 - e^{-2})/2 ≥ e^{|a|}/3
    have hs : Real.exp |a| / 3 ≤ |Real.sinh a| := by
      rcases le_total 0 a with h0 | h0
      · rw [abs_of_nonneg h0] at h1 ⊢
        rw [abs_of_nonneg (Real.sinh_nonneg_iff.mpr h0), Real.sinh_eq]
        have he : Real.exp (-a) ≤ Real.exp (-1) := Real.exp_le_exp.mpr (by linarith)
        have he1 : Real.exp (-1) ≤ 1 / 2 := by
          rw [Real.exp_neg]
          have := Real.exp_one_gt_d9
          rw [inv_le_comm₀ (Real.exp_pos 1) (by norm_num)]
          linarith
        have : Real.exp a * Real.exp (-a) = 1 := by rw [← Real.exp_add]; simp
        have hp := Real.exp_pos a
        nlinarith
      · rw [abs_of_nonpos h0] at h1 ⊢
        have hneg : 0 ≤ -a := by linarith
        rw [abs_of_nonpos (Real.sinh_nonpos_iff.mpr h0), Real.sinh_eq]
        have he : Real.exp a ≤ Real.exp (-1) := Real.exp_le_exp.mpr (by linarith)
        have he1 : Real.exp (-1) ≤ 1 / 2 := by
          rw [Real.exp_neg]
          have := Real.exp_one_gt_d9
          rw [inv_le_comm₀ (Real.exp_pos 1) (by norm_num)]
          linarith
        have : Real.exp (-a) * Real.exp a = 1 := by rw [← Real.exp_add]; simp
        have hp := Real.exp_pos (-a)
        nlinarith
    have : |Real.sinh a| ≤ ‖Complex.cosh ((a : ℂ) + (a : ℂ) * Complex.I)‖ :=
      abs_le_of_sq_le_sq hge (norm_nonneg _)
    linarith

theorem norm_mordellNum_half_le (σ u : ℝ) (hu : |u| ≤ 1 / 2) (y : ℝ) :
    ‖mordellNum σ u y‖ ≤
      Real.exp (-(Real.pi * σ * y ^ 2) + Real.pi * |y| * (Real.sqrt 2 / 2)) := by
  unfold mordellNum
  rw [Complex.norm_exp]
  apply Real.exp_le_exp.mpr
  have : (-((Real.pi * σ : ℝ) : ℂ) * (y : ℂ) ^ 2 +
      (-(((2 * Real.pi * u : ℝ) : ℂ) * mordellTheta)) * (y : ℂ) + 0).re =
      -(Real.pi * σ * y ^ 2) - 2 * Real.pi * u * y * (Real.sqrt 2 / 2) := by
    rw [mordellTheta_eq]
    simp
    rw [← Complex.ofReal_pow, Complex.ofReal_re]
    ring
  rw [this]
  have h2 : |2 * Real.pi * u * y * (Real.sqrt 2 / 2)| ≤ Real.pi * |y| * (Real.sqrt 2 / 2) := by
    rw [abs_mul, abs_mul, abs_mul, abs_mul, abs_of_pos (by norm_num : (0:ℝ) < 2),
      abs_of_pos Real.pi_pos, abs_of_pos (by positivity : 0 < Real.sqrt 2 / 2)]
    have : 2 * Real.pi * |u| * |y| * (Real.sqrt 2 / 2) ≤ 2 * Real.pi * (1 / 2) * |y| * (Real.sqrt 2 / 2) := by
      gcongr
    linarith
  have := (abs_le.mp h2).2
  have h3 : 2 * Real.pi * u * y * (Real.sqrt 2 / 2) ≥ -(Real.pi * |y| * (Real.sqrt 2 / 2)) :=
    (abs_le.mp h2).1
  nlinarith

theorem norm_mordellInt_le (σ u : ℝ) (hσ : 0 < σ) (hu : |u| ≤ 1 / 2) :
    ‖mordellInt σ u‖ ≤ 3 / Real.sqrt σ := by
  unfold mordellInt
  rw [norm_mul, norm_mordellTheta_one, one_mul]
  have hg : Integrable (fun y : ℝ => 3 * Real.exp (-(Real.pi * σ) * y ^ 2)) :=
    (integrable_exp_neg_mul_sq (by positivity)).const_mul 3
  calc _ ≤ ∫ y : ℝ, 3 * Real.exp (-(Real.pi * σ) * y ^ 2) := by
        refine norm_integral_le_of_norm_le hg (Filter.Eventually.of_forall fun y => ?_)
        rw [norm_div]
        have hc := norm_cosh_mordell_ge y
        have hpos : 0 < Real.exp (Real.pi * |y| * (Real.sqrt 2 / 2)) / 3 := by positivity
        have hN := norm_mordellNum_half_le σ u hu y
        rw [div_le_iff₀ (hpos.trans_le hc)]
        calc ‖mordellNum σ u y‖
            ≤ Real.exp (-(Real.pi * σ * y ^ 2) + Real.pi * |y| * (Real.sqrt 2 / 2)) := hN
          _ = Real.exp (-(Real.pi * σ) * y ^ 2) * Real.exp (Real.pi * |y| * (Real.sqrt 2 / 2)) := by
              rw [← Real.exp_add]; congr 1; ring
          _ = 3 * Real.exp (-(Real.pi * σ) * y ^ 2) *
                (Real.exp (Real.pi * |y| * (Real.sqrt 2 / 2)) / 3) := by ring
          _ ≤ _ := by
              gcongr
    _ = 3 / Real.sqrt σ := by
        rw [integral_const_mul, integral_gaussian]
        rw [show Real.pi / (Real.pi * σ) = 1 / σ by field_simp, Real.sqrt_div' _ hσ.le]
        simp [div_eq_mul_inv]

theorem norm_mordellK_base (τ u : ℝ) (hτ : 0 < τ) (hu : |u| ≤ 1 / 2) :
    ‖mordellK τ u‖ ≤ 3 / Real.sqrt (2 * τ) := by
  unfold mordellK
  rw [RCLike.norm_conj]
  exact norm_mordellInt_le _ _ (by linarith) hu

end ThreeTen
end DirichletDivisor
