import DirichletDivisor.FrequencyLocalized.MordellEdgeCoefSum
import DirichletDivisor.FrequencyLocalized.GaussHalfMoment

open Finset

namespace DirichletDivisor
namespace ThreeTen

theorem pole_int_sum_le (σ s : ℝ) (n : ℕ) (hσ : 0 < σ) (hs : 0 ≤ s) (hsa : s ≤ Real.sqrt σ / 8) :
    ∑ k ∈ range n, ∫ y in Set.Ioi (0 : ℝ), ((2 * Real.pi * s) ^ k / (k.factorial : ℝ)) *
        (y ^ k * Real.exp (-(Real.pi * σ * y ^ 2))) ≤ 3 / (2 * Real.sqrt σ) := by
  have hsq : 0 < Real.sqrt σ := Real.sqrt_pos.2 hσ
  have hb : 0 < Real.pi * σ := by positivity
  set c0 : ℝ := 2 * Real.pi * s ^ 2 / σ with hc0
  have hc0le : c0 ≤ 1 / 2 := by
    have : s ^ 2 ≤ σ / 64 := by
      have h1 : s ^ 2 ≤ (Real.sqrt σ / 8) ^ 2 := pow_le_pow_left₀ hs hsa 2
      rw [div_pow, Real.sq_sqrt hσ.le] at h1; linarith
    rw [hc0, div_le_iff₀ hσ]
    nlinarith [Real.pi_lt_four, Real.pi_pos]
  have hint : ∀ k ∈ range n, MeasureTheory.IntegrableOn (fun y : ℝ => ((2 * Real.pi * s) ^ k / (k.factorial : ℝ)) *
        (y ^ k * Real.exp (-(Real.pi * σ * y ^ 2)))) (Set.Ioi 0) := fun k _ =>
    (integrableOn_pow_gauss (Real.pi * σ) hb k).const_mul _
  rw [← MeasureTheory.integral_finsetSum _ hint]
  have hg : MeasureTheory.IntegrableOn (fun y : ℝ => Real.exp c0 * Real.exp (-(Real.pi * σ / 2 * y ^ 2)))
      (Set.Ioi 0) := by
    have := (integrableOn_pow_gauss (Real.pi * σ / 2) (by positivity) 0).const_mul (Real.exp c0)
    simpa [MeasureTheory.IntegrableOn] using this
  have hmono : ∫ y in Set.Ioi (0 : ℝ), ∑ k ∈ range n, ((2 * Real.pi * s) ^ k / (k.factorial : ℝ)) *
        (y ^ k * Real.exp (-(Real.pi * σ * y ^ 2))) ≤
      ∫ y in Set.Ioi (0 : ℝ), Real.exp c0 * Real.exp (-(Real.pi * σ / 2 * y ^ 2)) := by
    refine MeasureTheory.setIntegral_mono_on (MeasureTheory.integrable_finsetSum _ hint) hg
      measurableSet_Ioi (fun y hy => ?_)
    have hy0 : 0 ≤ y := le_of_lt hy
    have h1 : ∑ k ∈ range n, ((2 * Real.pi * s) ^ k / (k.factorial : ℝ)) *
        (y ^ k * Real.exp (-(Real.pi * σ * y ^ 2))) =
        (∑ k ∈ range n, (2 * Real.pi * s * y) ^ k / (k.factorial : ℝ)) * Real.exp (-(Real.pi * σ * y ^ 2)) := by
      rw [Finset.sum_mul]; refine Finset.sum_congr rfl (fun k _ => ?_)
      rw [mul_pow]; ring
    rw [h1]
    have h2 := Real.sum_le_exp_of_nonneg (x := 2 * Real.pi * s * y) (by positivity) n
    have h3 : Real.exp (2 * Real.pi * s * y) * Real.exp (-(Real.pi * σ * y ^ 2)) ≤
        Real.exp c0 * Real.exp (-(Real.pi * σ / 2 * y ^ 2)) := by
      rw [← Real.exp_add, ← Real.exp_add]
      apply Real.exp_le_exp.2
      have : 0 ≤ Real.pi / (2 * σ) * (2 * s - σ * y) ^ 2 := by positivity
      have e : Real.pi / (2 * σ) * (2 * s - σ * y) ^ 2 = c0 - 2 * Real.pi * s * y + Real.pi * σ / 2 * y ^ 2 := by
        rw [hc0]; field_simp; ring
      linarith
    exact (mul_le_mul_of_nonneg_right h2 (Real.exp_pos _).le).trans h3
  have hG : ∫ y in Set.Ioi (0 : ℝ), Real.exp c0 * Real.exp (-(Real.pi * σ / 2 * y ^ 2)) =
      Real.exp c0 * (Real.sqrt (Real.pi / (Real.pi * σ / 2)) / 2) := by
    rw [MeasureTheory.integral_const_mul]
    simp only [← neg_mul]
    rw [integral_gaussian_Ioi]
  have hr : Real.sqrt (Real.pi / (Real.pi * σ / 2)) = Real.sqrt 2 / Real.sqrt σ := by
    rw [show Real.pi / (Real.pi * σ / 2) = 2 / σ by field_simp, Real.sqrt_div (by norm_num)]
  have he : Real.exp c0 ≤ 2 := by
    have h1 : Real.exp c0 ≤ Real.exp (1 / 2) := Real.exp_le_exp.2 hc0le
    have h2 : Real.exp (1 / 2) ^ 2 = Real.exp 1 := by rw [← Real.exp_nat_mul]; norm_num
    have h3 := Real.exp_one_lt_d9
    have : Real.exp (1 / 2) ≤ 2 := by nlinarith [Real.exp_pos (1 / 2)]
    linarith
  have h2 : Real.sqrt 2 ≤ 3 / 2 := by
    rw [Real.sqrt_le_left (by norm_num)]; norm_num
  rw [hG, hr] at hmono
  have hfin : Real.exp c0 * (Real.sqrt 2 / Real.sqrt σ / 2) ≤ 3 / (2 * Real.sqrt σ) := by
    have h3 : Real.exp c0 * Real.sqrt 2 ≤ 3 := by nlinarith [Real.exp_pos c0, Real.sqrt_nonneg 2]
    calc Real.exp c0 * (Real.sqrt 2 / Real.sqrt σ / 2) = (Real.exp c0 * Real.sqrt 2) / (2 * Real.sqrt σ) := by
          field_simp
      _ ≤ 3 / (2 * Real.sqrt σ) := div_le_div_of_nonneg_right h3 (by positivity)
  exact hmono.trans hfin

/-- **Pole-cell Taylor series of `e_0`** (`e_0(σ,s) = ∑ E_m(σ,0) s^m`). -/
theorem edgeE0_hasSum (σ s : ℝ) (hσ : 0 < σ) (hs : 0 ≤ s) (hsa : s ≤ Real.sqrt σ / 8) :
    HasSum (fun m : ℕ => edgeEcoef σ 0 m * ((s : ℂ) ^ m)) (edgeEcoef σ s 0) := by
  set F : ℕ → ℝ → ℂ := fun m y => ((-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))) ^ m /
    (m.factorial : ℂ)) * mordellNum σ 0 y * ((s : ℂ) ^ m) with hF
  have hb : 0 < Real.pi * σ := by positivity
  have hnorm : ∀ m : ℕ, ∀ y ∈ Set.Ioi (0 : ℝ), ‖F m y‖ ≤ ((2 * Real.pi * s) ^ m / (m.factorial : ℝ)) *
      (y ^ m * Real.exp (-(Real.pi * σ * y ^ 2))) := by
    intro m y hy
    have hy0 : 0 < y := hy
    rw [hF]; simp only []
    rw [norm_mul, norm_mul, norm_div, norm_pow, norm_neg, norm_mul, norm_mul, norm_mordellTheta_one, norm_pow]
    simp only [mul_one, Complex.norm_natCast, Complex.norm_real, Real.norm_eq_abs]
    have h2 : ‖(2 : ℂ) * (Real.pi : ℂ)‖ = 2 * Real.pi := by
      rw [norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_pos Real.pi_pos]; simp
    have hg := norm_mordellNum_le_gauss σ 0 y hσ.le le_rfl hy0.le
    rw [h2, abs_of_pos hy0, abs_of_nonneg hs]
    calc (2 * Real.pi * y) ^ m / (m.factorial : ℝ) * ‖mordellNum σ 0 y‖ * s ^ m
        ≤ (2 * Real.pi * y) ^ m / (m.factorial : ℝ) * Real.exp (-(Real.pi * σ * y ^ 2)) * s ^ m := by
          gcongr
      _ = _ := by rw [mul_pow, mul_pow]; ring
  have hint : ∀ m : ℕ, MeasureTheory.Integrable (F m) (MeasureTheory.volume.restrict (Set.Ioi 0)) := by
    intro m
    have hi := (integrableOn_pow_gauss (Real.pi * σ) hb m).const_mul ((2 * Real.pi * s) ^ m / (m.factorial : ℝ))
    refine hi.mono' ?_ ((MeasureTheory.ae_restrict_iff' measurableSet_Ioi).2
      (Filter.Eventually.of_forall (hnorm m)))
    have : Measurable (F m) := by
      rw [hF]; simp only []
      apply Measurable.mul (Measurable.mul _ _) measurable_const
      · fun_prop
      · unfold mordellNum; fun_prop
    exact this.aestronglyMeasurable
  have hsum : Summable (fun m : ℕ => ∫ y in Set.Ioi (0 : ℝ), ‖F m y‖) := by
    have hnn : ∀ m : ℕ, 0 ≤ ∫ y in Set.Ioi (0 : ℝ), ‖F m y‖ := fun m => by positivity
    refine summable_of_sum_range_le (c := 3 / (2 * Real.sqrt σ)) hnn (fun n => ?_)
    refine le_trans (Finset.sum_le_sum (fun m _ => ?_)) (pole_int_sum_le σ s n hσ hs hsa)
    exact MeasureTheory.setIntegral_mono_on (hint m).norm
      ((integrableOn_pow_gauss (Real.pi * σ) hb m).const_mul _) measurableSet_Ioi (hnorm m)
  have hHS := MeasureTheory.hasSum_integral_of_summable_integral_norm hint hsum
  have hpt : ∀ y : ℝ, ∑' m, F m y = mordellNum σ s y := by
    intro y
    have hx := (NormedSpace.expSeries_div_hasSum_exp (𝔸 := ℂ)
      (-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ)) * (s : ℂ))).mul_right (mordellNum σ 0 y)
    have h1 : HasSum (fun m : ℕ => F m y) (mordellNum σ s y) := by
      have e1 : (fun m : ℕ => F m y) = fun m : ℕ =>
          ((-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ)) * (s : ℂ)) ^ m / (m.factorial : ℂ)) *
            mordellNum σ 0 y := by
        funext m; rw [hF]; simp only [mul_pow]; ring
      have e2 : NormedSpace.exp (-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ)) * (s : ℂ)) *
          mordellNum σ 0 y = mordellNum σ s y := by
        rw [← Complex.exp_eq_exp_ℂ]
        unfold mordellNum
        rw [← Complex.exp_add]
        congr 1
        push_cast; ring
      rw [e1, ← e2]; exact hx
    exact h1.tsum_eq
  have hmul := hHS.mul_left (2 * mordellTheta)
  have hrhs : 2 * mordellTheta * ∫ y in Set.Ioi (0 : ℝ), ∑' m, F m y = edgeEcoef σ s 0 := by
    unfold edgeEcoef
    congr 1
    refine MeasureTheory.integral_congr_ae (Filter.Eventually.of_forall (fun y => ?_))
    simp only [hpt]; simp
  have hlhs : ∀ m : ℕ, 2 * mordellTheta * ∫ y in Set.Ioi (0 : ℝ), F m y = edgeEcoef σ 0 m * ((s : ℂ) ^ m) := by
    intro m
    unfold edgeEcoef
    rw [hF]
    simp only []
    rw [MeasureTheory.integral_mul_const]
    ring
  rw [hrhs] at hmul
  simpa only [hlhs] using hmul

/-- **Closed form** of the zero-shift coefficients: `E_m(σ,0) = θ (−2πθ)^m / m! · (πσ)^{-(m+1)/2} Γ((m+1)/2)`. -/
theorem edgeEcoef_zero_closed (σ : ℝ) (hσ : 0 < σ) (m : ℕ) :
    edgeEcoef σ 0 m = mordellTheta * ((-(2 * (Real.pi : ℂ) * mordellTheta)) ^ m / (m.factorial : ℂ)) *
      (((Real.pi * σ) ^ (-((m : ℝ) + 1) / 2) * Real.Gamma (((m : ℝ) + 1) / 2) : ℝ) : ℂ) := by
  have hb : 0 < Real.pi * σ := by positivity
  unfold edgeEcoef
  have hint : ∀ y : ℝ, ((-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))) ^ m / (m.factorial : ℂ)) *
      mordellNum σ 0 y = ((-(2 * (Real.pi : ℂ) * mordellTheta)) ^ m / (m.factorial : ℂ)) *
        (((y ^ m * Real.exp (-(Real.pi * σ) * y ^ 2) : ℝ)) : ℂ) := by
    intro y
    unfold mordellNum
    have : Complex.exp (-((Real.pi * σ : ℝ) : ℂ) * (y : ℂ) ^ 2 + (-(((2 * Real.pi * 0 : ℝ) : ℂ) * mordellTheta)) * (y : ℂ) + 0) =
        ((Real.exp (-(Real.pi * σ) * y ^ 2) : ℝ) : ℂ) := by
      rw [Complex.ofReal_exp]; congr 1; push_cast; ring
    rw [this]; push_cast
    rw [show -(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ)) = (-(2 * (Real.pi : ℂ) * mordellTheta)) * (y : ℂ) by ring, mul_pow]
    ring
  simp_rw [hint]
  rw [MeasureTheory.integral_const_mul]
  rw [integral_complex_ofReal, gauss_half_moment _ hb m]
  push_cast; ring

/-- Norm of the closed form. -/
theorem norm_edgeEcoef_zero_closed (σ : ℝ) (hσ : 0 < σ) (m : ℕ) :
    ‖edgeEcoef σ 0 m‖ = (2 * Real.pi) ^ m / (m.factorial : ℝ) *
      ((Real.pi * σ) ^ (-((m : ℝ) + 1) / 2) * Real.Gamma (((m : ℝ) + 1) / 2)) := by
  have hb : 0 < Real.pi * σ := by positivity
  rw [edgeEcoef_zero_closed σ hσ m, norm_mul, norm_mul, norm_mordellTheta_one, one_mul, norm_div, norm_pow,
    norm_neg, norm_mul, norm_mul, norm_mordellTheta_one, Complex.norm_real, Real.norm_eq_abs,
    ]
  simp only [mul_one, Complex.norm_natCast, Complex.norm_real, Real.norm_eq_abs]
  have h2 : ‖(2 : ℂ)‖ = 2 := by simp
  have hG := Real.Gamma_pos_of_pos (show (0 : ℝ) < ((m : ℝ) + 1) / 2 by positivity)
  rw [h2, abs_of_pos Real.pi_pos, abs_of_nonneg (by positivity)]

end ThreeTen
end DirichletDivisor
