module

public import DirichletDivisor.FrequencyLocalized.MordellSechSeries

@[expose] public section

set_option linter.style.whitespace false

/-!
# The remainder `R_K`: certified Taylor evaluation

With `f(y) = e^{-πσy²}/cosh(πθy)` and `r = 2π(u+K)θ` (so `Re r = β > 0`), the remainder integral
`∫_0^∞ f(y) e^{-r y} dy` is approximated by `T_J = Σ_{j<J} a_j j!/r^{j+1}` (`a_j` the Taylor
coefficients of `f`) with error at most `D_J · 8^J · J! / β^{J+1}`, `D_J = 1 + 2e^{πσ/16}(J+2)`
(`mordellRem_taylor`).  Optimising `J ≈ β/8` gives error `≈ e^{-β/8}`, i.e. `K = O(log(1/ε))`.
-/

namespace DirichletDivisor
namespace ThreeTen

open MeasureTheory Set Finset

/-- The constant in the pointwise Taylor remainder bound. -/
noncomputable def remD (σ : ℝ) (J : ℕ) : ℝ := 1 + 2 * Real.exp (Real.pi * σ / 16) * ((J : ℝ) + 2)

theorem norm_sechGauss_real_le (σ : ℝ) (hσ : 0 ≤ σ) (y : ℝ) : ‖sechGauss σ (y : ℂ)‖ ≤ 1 := by
  unfold sechGauss
  rw [norm_div, Complex.norm_exp]
  have h1 := one_le_norm_cosh_mordell y
  have h2 : (-((Real.pi * σ : ℝ) : ℂ) * (y : ℂ) ^ 2).re ≤ 0 := by
    have e : (-((Real.pi * σ : ℝ) : ℂ) * (y : ℂ) ^ 2) = ((-(Real.pi * σ * y ^ 2) : ℝ) : ℂ) := by
      push_cast; ring
    rw [e, Complex.ofReal_re]
    have : 0 ≤ Real.pi * σ * y ^ 2 := by positivity
    linarith
  have h3 := Real.exp_le_one_iff.2 h2
  rw [div_le_one (by linarith)]
  linarith

theorem norm_sechGauss_sub_taylor_le (σ : ℝ) (hσ : 0 ≤ σ) (J : ℕ) (y : ℝ) (hy : 0 ≤ y) :
    ‖sechGauss σ (y : ℂ) - ∑ j ∈ range J, mordellCoef σ j * (y : ℂ) ^ j‖ ≤
      remD σ J * (8 * y) ^ J := by
  set C : ℝ := 2 * Real.exp (Real.pi * σ / 16) with hC
  have hC0 : 0 ≤ C := by positivity
  have hD : remD σ J = 1 + C * ((J : ℝ) + 2) := by rw [remD, hC]
  have hJ0 : (0 : ℝ) ≤ J := Nat.cast_nonneg J
  have hpow0 : 0 ≤ (8 * y) ^ J := by positivity
  rcases lt_or_ge y (1 / 8) with hlt | hge
  · have hy4 : |y| < 1 / 4 := by rw [abs_of_nonneg hy]; linarith
    have h := hasSum_sechGauss σ y hy4
    have hs := h.summable.sum_add_tsum_nat_add J
    rw [h.tsum_eq] at hs
    have hdiff : sechGauss σ (y : ℂ) - ∑ j ∈ range J, mordellCoef σ j * (y : ℂ) ^ j =
        ∑' i : ℕ, mordellCoef σ (i + J) * (y : ℂ) ^ (i + J) := by
      rw [← hs]; ring
    rw [hdiff]
    have h4y0 : 0 ≤ 4 * y := by linarith
    have h4y1 : 4 * y < 1 := by linarith
    have hgeo : HasSum (fun i : ℕ => C * (4 * y) ^ J * (4 * y) ^ i)
        (C * (4 * y) ^ J * (1 - 4 * y)⁻¹) :=
      (hasSum_geometric_of_lt_one h4y0 h4y1).mul_left _
    have hb := tsum_of_norm_bounded hgeo (f := fun i : ℕ => mordellCoef σ (i + J) * (y : ℂ) ^ (i + J))
      (fun i => by
        rw [norm_mul, norm_pow, Complex.norm_real, Real.norm_of_nonneg hy]
        have hc := norm_mordellCoef_le σ hσ (i + J)
        have hy' : 0 ≤ y ^ (i + J) := by positivity
        calc ‖mordellCoef σ (i + J)‖ * y ^ (i + J)
            ≤ C * 4 ^ (i + J) * y ^ (i + J) := mul_le_mul_of_nonneg_right hc hy'
          _ = C * (4 * y) ^ J * (4 * y) ^ i := by rw [mul_pow, mul_pow, pow_add]; ring)
    refine hb.trans ?_
    have hinv : (1 - 4 * y)⁻¹ ≤ 2 := by
      rw [inv_le_comm₀ (by linarith) (by norm_num)]
      linarith
    have h4J : (4 * y) ^ J ≤ (8 * y) ^ J := by
      apply pow_le_pow_left₀ h4y0; linarith
    have hnn : 0 ≤ C * (4 * y) ^ J := by positivity
    calc C * (4 * y) ^ J * (1 - 4 * y)⁻¹ ≤ C * (4 * y) ^ J * 2 :=
          mul_le_mul_of_nonneg_left hinv hnn
      _ ≤ C * (8 * y) ^ J * 2 := by
          have := mul_le_mul_of_nonneg_left h4J hC0
          linarith
      _ ≤ remD σ J * (8 * y) ^ J := by
          rw [hD]; nlinarith [mul_nonneg hC0 hJ0, mul_nonneg (mul_nonneg hC0 hJ0) hpow0]
  · have h8 : 1 ≤ 8 * y := by linarith
    have hf := norm_sechGauss_real_le σ hσ y
    have hP : ‖∑ j ∈ range J, mordellCoef σ j * (y : ℂ) ^ j‖ ≤ C * J * (8 * y) ^ J := by
      refine (norm_sum_le _ _).trans ?_
      have hterm : ∀ j ∈ range J, ‖mordellCoef σ j * (y : ℂ) ^ j‖ ≤ C * (8 * y) ^ J := by
        intro j hj
        rw [norm_mul, norm_pow, Complex.norm_real, Real.norm_of_nonneg hy]
        have hc := norm_mordellCoef_le σ hσ j
        have hy' : 0 ≤ y ^ j := by positivity
        have hjJ : j ≤ J := (mem_range.1 hj).le
        calc ‖mordellCoef σ j‖ * y ^ j ≤ C * 4 ^ j * y ^ j :=
              mul_le_mul_of_nonneg_right hc hy'
          _ = C * (4 * y) ^ j := by rw [mul_pow]; ring
          _ ≤ C * (8 * y) ^ J := by
              apply mul_le_mul_of_nonneg_left _ hC0
              calc (4 * y) ^ j ≤ (8 * y) ^ j := pow_le_pow_left₀ (by linarith) (by linarith) _
                _ ≤ (8 * y) ^ J := pow_le_pow_right₀ h8 hjJ
      refine (Finset.sum_le_sum hterm).trans ?_
      rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
      linarith
    have h1 : (1 : ℝ) ≤ (8 * y) ^ J := one_le_pow₀ h8
    calc ‖sechGauss σ (y : ℂ) - ∑ j ∈ range J, mordellCoef σ j * (y : ℂ) ^ j‖
        ≤ ‖sechGauss σ (y : ℂ)‖ + ‖∑ j ∈ range J, mordellCoef σ j * (y : ℂ) ^ j‖ :=
          norm_sub_le _ _
      _ ≤ 1 + C * J * (8 * y) ^ J := add_le_add hf hP
      _ ≤ (1 + C * ((J : ℝ) + 2)) * (8 * y) ^ J := by
          nlinarith [mul_nonneg hC0 hJ0, mul_nonneg (mul_nonneg hC0 hJ0) hpow0,
            mul_nonneg hC0 hpow0]
      _ = _ := by rw [hD]

/-- Integrand of the remainder as `(-1)^K f(y) e^{-(rate(u+K)) y}`. -/
theorem mordellRemInt_eq (σ u : ℝ) (K : ℕ) (y : ℝ) :
    mordellRemInt σ u K y =
      (-1 : ℂ) ^ K * (sechGauss σ (y : ℂ) * Complex.exp (-(mordellRate (u + K) * (y : ℂ)))) := by
  unfold mordellRemInt mordellNum sechGauss mordellRate
  have hexp : Complex.exp (-((Real.pi * σ : ℝ) : ℂ) * (y : ℂ) ^ 2 +
        (-(((2 * Real.pi * u : ℝ) : ℂ) * mordellTheta)) * (y : ℂ) + 0) *
      Complex.exp (-(2 * (K : ℂ) * ((Real.pi : ℂ) * mordellTheta * (y : ℂ)))) =
      Complex.exp (-((Real.pi * σ : ℝ) : ℂ) * (y : ℂ) ^ 2) *
        Complex.exp (-(((2 * Real.pi * (u + K) : ℝ) : ℂ) * mordellTheta * (y : ℂ))) := by
    rw [← Complex.exp_add, ← Complex.exp_add]
    congr 1
    push_cast
    ring
  linear_combination ((-1 : ℂ) ^ K / Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))) * hexp

theorem integrableOn_sechGauss_mul_exp (σ : ℝ) (hσ : 0 ≤ σ) (v : ℝ) (hv : 0 < v) :
    IntegrableOn (fun y : ℝ => sechGauss σ (y : ℂ) * Complex.exp (-(mordellRate v * (y : ℂ))))
      (Ioi 0) := by
  have hb := integrableOn_real_pow_mul_exp_neg (mordellRate v).re (mordellRate_re_pos v hv) 0
  have hcont : Continuous (fun y : ℝ => sechGauss σ (y : ℂ) *
      Complex.exp (-(mordellRate v * (y : ℂ)))) := by
    unfold sechGauss
    refine Continuous.mul (Continuous.div (by fun_prop) (by fun_prop)
      (fun y => cosh_mordell_ne_zero y)) (by fun_prop)
  refine Integrable.mono' hb hcont.aestronglyMeasurable ?_
  refine (ae_restrict_iff' measurableSet_Ioi).2 (Filter.Eventually.of_forall (fun y hy => ?_))
  have hy0 : 0 ≤ y := le_of_lt hy
  rw [norm_mul, Complex.norm_exp]
  have hre : (-(mordellRate v * (y : ℂ))).re = -((mordellRate v).re * y) := by
    simp
  rw [hre, pow_zero, one_mul]
  have := norm_sechGauss_real_le σ hσ y
  have hpos := Real.exp_pos (-((mordellRate v).re * y))
  nlinarith

/-- **Certified Taylor evaluation of the remainder integral.** -/
theorem mordellRem_taylor (σ : ℝ) (hσ : 0 ≤ σ) (v : ℝ) (hv : 0 < v) (J : ℕ) :
    ‖(∫ y in Ioi (0 : ℝ), sechGauss σ (y : ℂ) * Complex.exp (-(mordellRate v * (y : ℂ)))) -
        ∑ j ∈ range J, mordellCoef σ j * ((j.factorial : ℂ) / (mordellRate v) ^ (j + 1))‖ ≤
      remD σ J * 8 ^ J * ((J.factorial : ℝ) / ((mordellRate v).re) ^ (J + 1)) := by
  set r := mordellRate v with hr
  have hβ : 0 < r.re := mordellRate_re_pos v hv
  have hI := integrableOn_sechGauss_mul_exp σ hσ v hv
  have hT : ∀ j ∈ range J, IntegrableOn
      (fun y : ℝ => mordellCoef σ j * ((y : ℂ) ^ j * Complex.exp (-(r * (y : ℂ))))) (Ioi 0) :=
    fun j _ => (integrableOn_pow_mul_exp_neg_mul_complex r hβ j).const_mul _
  have hTsum : IntegrableOn (fun y : ℝ => ∑ j ∈ range J,
      mordellCoef σ j * ((y : ℂ) ^ j * Complex.exp (-(r * (y : ℂ))))) (Ioi 0) :=
    integrable_finsetSum _ hT
  have hTint : ∫ y in Ioi (0 : ℝ), ∑ j ∈ range J,
      mordellCoef σ j * ((y : ℂ) ^ j * Complex.exp (-(r * (y : ℂ)))) =
      ∑ j ∈ range J, mordellCoef σ j * ((j.factorial : ℂ) / r ^ (j + 1)) := by
    rw [integral_finsetSum _ hT]
    refine Finset.sum_congr rfl (fun j _ => ?_)
    rw [integral_const_mul, integral_pow_mul_exp_neg_mul_complex r hβ j]
  rw [← hTint, ← integral_sub hI hTsum]
  have hbound : IntegrableOn (fun y : ℝ => remD σ J * 8 ^ J *
      (y ^ J * Real.exp (-(r.re * y)))) (Ioi 0) :=
    (integrableOn_real_pow_mul_exp_neg r.re hβ J).const_mul _
  refine (norm_integral_le_of_norm_le (μ := volume.restrict (Ioi (0 : ℝ))) hbound ?_).trans ?_
  · refine (ae_restrict_iff' measurableSet_Ioi).2 (Filter.Eventually.of_forall (fun y hy => ?_))
    have hy0 : 0 ≤ y := le_of_lt hy
    have e : sechGauss σ (y : ℂ) * Complex.exp (-(r * (y : ℂ))) -
        ∑ j ∈ range J, mordellCoef σ j * ((y : ℂ) ^ j * Complex.exp (-(r * (y : ℂ)))) =
        (sechGauss σ (y : ℂ) - ∑ j ∈ range J, mordellCoef σ j * (y : ℂ) ^ j) *
          Complex.exp (-(r * (y : ℂ))) := by
      rw [sub_mul, Finset.sum_mul]
      congr 1
      refine Finset.sum_congr rfl (fun j _ => ?_)
      ring
    show ‖(fun y : ℝ => sechGauss σ (y : ℂ) * Complex.exp (-(r * (y : ℂ))) -
        ∑ j ∈ range J, mordellCoef σ j * ((y : ℂ) ^ j * Complex.exp (-(r * (y : ℂ))))) y‖ ≤ _
    simp only []
    rw [e, norm_mul, Complex.norm_exp]
    have hre : (-(r * (y : ℂ))).re = -(r.re * y) := by simp
    rw [hre]
    have h := norm_sechGauss_sub_taylor_le σ hσ J y hy0
    have hpos := Real.exp_pos (-(r.re * y))
    calc ‖sechGauss σ (y : ℂ) - ∑ j ∈ range J, mordellCoef σ j * (y : ℂ) ^ j‖ *
          Real.exp (-(r.re * y))
        ≤ remD σ J * (8 * y) ^ J * Real.exp (-(r.re * y)) :=
          mul_le_mul_of_nonneg_right h hpos.le
      _ = remD σ J * 8 ^ J * (y ^ J * Real.exp (-(r.re * y))) := by rw [mul_pow]; ring
  · rw [integral_const_mul, integral_real_pow_mul_exp_neg r.re hβ J]
    apply le_of_eq
    ring

end ThreeTen
end DirichletDivisor
