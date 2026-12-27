import DirichletDivisor.FrequencyLocalized.MordellEdgeCoefSum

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

end ThreeTen
end DirichletDivisor
