module

public import DirichletDivisor.FrequencyLocalized.MordellPeeledTaylorX
public import DirichletDivisor.FrequencyLocalized.MordellUniformQuad
public import DirichletDivisor.FrequencyLocalized.MordellQuadrature
public import DirichletDivisor.FrequencyLocalized.MordellYLipschitz
public import DirichletDivisor.FrequencyLocalized.MordellCoeffQuadrature

@[expose] public section

set_option linter.style.whitespace false

/-!
# Half-line quadrature for the peeled Mordell moment (WP2, edge band)

Since `e^{-2πθy}` is the shift `u ↦ u+1` of the numerator, on `y > 0` the peeled integrand is
`-mordellIntegrandC σ (u+1) y`.  Hence
`P(u) = ∫_{y≤0} g(u,y) dy - ∫_{y>0} g(u+1,y) dy`, and on each half-line the integrand is smooth with
`‖num‖ ≤ 1` (for `‖u+1/2‖ ≤ r ≤ √2/4`), giving a σ-uniform Lipschitz constant and Riemann error.
-/

namespace DirichletDivisor
namespace ThreeTen

open MeasureTheory Complex Set Finset

theorem mordellNumC_add_one (σ : ℝ) (u : ℂ) (y : ℝ) :
    mordellNumC σ (u + 1) y = mordellNumC σ u y *
      Complex.exp (-(2 * ((Real.pi : ℂ) * mordellTheta * (y : ℂ)))) := by
  unfold mordellNumC
  rw [← Complex.exp_add]; congr 1; ring

theorem mordellPeeledIntegrand_eq_halves (σ : ℝ) (u : ℂ) (y : ℝ) :
    mordellPeeledIntegrand σ u y =
      if 0 < y then -mordellIntegrandC σ (u + 1) y else mordellIntegrandC σ u y := by
  by_cases hy : 0 < y
  · rw [if_pos hy]
    unfold mordellPeeledIntegrand mordellIntegrandC
    rw [if_pos hy]
    have hcne := cosh_mordell_ne_zero y
    rw [peel_identity _ hcne, mordellNumC_add_one]
    ring
  · rw [if_neg hy]
    unfold mordellPeeledIntegrand mordellIntegrandC
    rw [if_neg hy]
    ring

theorem norm_mordellNumC_le_one (σ : ℝ) (hσ : 0 < σ) (v : ℂ) (y : ℝ)
    (h : 0 ≤ y * (v * mordellTheta).re) : ‖mordellNumC σ v y‖ ≤ 1 := by
  rw [norm_mordellNumC_eq]
  apply Real.exp_le_one_iff.mpr
  have : 0 ≤ Real.pi * σ * y ^ 2 := by positivity
  nlinarith [Real.pi_pos]

/-- Derivative bound on a stretch where `‖num‖ ≤ 1`. -/
theorem norm_mordellIntegrandY'_le_one (σ U Y : ℝ) (hσ : 0 < σ) (hU : 0 ≤ U)
    (v : ℂ) (hv : ‖v‖ ≤ U) (y : ℝ) (hy : |y| ≤ Y) (hn : ‖mordellNumC σ v y‖ ≤ 1) :
    ‖mordellIntegrandY' σ v y‖ ≤ 2 * Real.pi * σ * Y + 2 * Real.pi * U + Real.pi * Real.sqrt 2 := by
  unfold mordellIntegrandY'
  set cosh_ := Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ)) with hcosh_
  set num := mordellNumC σ v y with hnum
  have hc1 : 1 ≤ ‖cosh_‖ := one_le_norm_cosh_mordell y
  have hsinh := norm_sinh_le_sqrt_two_mul y
  have hY0 : 0 ≤ Y := (abs_nonneg y).trans hy
  have hA : ‖-(((Real.pi * σ : ℝ) : ℂ) * (2 * (y : ℂ))) + (-(2 * (Real.pi : ℂ) * v * mordellTheta))‖
      ≤ 2 * Real.pi * σ * Y + 2 * Real.pi * U := by
    refine (norm_add_le _ _).trans ?_
    have e1 : ‖-(((Real.pi * σ : ℝ) : ℂ) * (2 * (y : ℂ)))‖ = 2 * Real.pi * σ * |y| := by
      simp [abs_of_pos hσ, abs_of_pos Real.pi_pos]
      ring
    have e2 : ‖-(2 * (Real.pi : ℂ) * v * mordellTheta)‖ = 2 * Real.pi * ‖v‖ := by
      simp [norm_mordellTheta_one, abs_of_pos Real.pi_pos]
    rw [e1, e2]
    have hpsY : 2 * Real.pi * σ * |y| ≤ 2 * Real.pi * σ * Y :=
      mul_le_mul_of_nonneg_left hy (by positivity)
    have hpU : 2 * Real.pi * ‖v‖ ≤ 2 * Real.pi * U :=
      mul_le_mul_of_nonneg_left hv (by positivity)
    linarith
  have hcpos : 0 < ‖cosh_‖ := by linarith
  rw [norm_div, norm_pow, div_le_iff₀ (by positivity)]
  have hApos : 0 ≤ 2 * Real.pi * σ * Y + 2 * Real.pi * U := by positivity
  have hpi : ‖(Real.pi : ℂ)‖ = Real.pi := by
    rw [Complex.norm_real, Real.norm_of_nonneg Real.pi_pos.le]
  have t1 : ‖(-(((Real.pi * σ : ℝ) : ℂ) * (2 * (y : ℂ))) +
        (-(2 * (Real.pi : ℂ) * v * mordellTheta))) * num * cosh_‖ ≤
      (2 * Real.pi * σ * Y + 2 * Real.pi * U) * ‖cosh_‖ := by
    rw [norm_mul, norm_mul]
    have := mul_le_mul hA hn (norm_nonneg _) hApos
    nlinarith [norm_nonneg cosh_]
  have t2 : ‖num * (Complex.sinh ((Real.pi : ℂ) * mordellTheta * (y : ℂ)) *
        ((Real.pi : ℂ) * mordellTheta))‖ ≤ Real.sqrt 2 * ‖cosh_‖ * Real.pi := by
    rw [norm_mul, norm_mul, norm_mul, norm_mordellTheta_one, hpi, mul_one]
    have h3 : ‖Complex.sinh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))‖ * Real.pi ≤
        Real.sqrt 2 * ‖cosh_‖ * Real.pi :=
      mul_le_mul_of_nonneg_right hsinh Real.pi_pos.le
    nlinarith [mul_nonneg (sub_nonneg.2 hn) (mul_nonneg (norm_nonneg
      (Complex.sinh ((Real.pi : ℂ) * mordellTheta * (y : ℂ)))) Real.pi_pos.le)]
  refine (norm_sub_le _ _).trans ?_
  have hsq : ‖cosh_‖ ≤ ‖cosh_‖ ^ 2 := by nlinarith
  have hs2 := Real.sqrt_nonneg 2
  nlinarith [mul_le_mul_of_nonneg_left hsq hApos, mul_le_mul_of_nonneg_left hsq
    (mul_nonneg hs2 Real.pi_pos.le)]

theorem lipschitz_half (σ U Y : ℝ) (hσ : 0 < σ) (hU : 0 ≤ U) (v : ℂ) (hv : ‖v‖ ≤ U) (a b : ℝ)
    (hS : ∀ y ∈ Icc a b, |y| ≤ Y ∧ ‖mordellNumC σ v y‖ ≤ 1) (y1 y2 : ℝ)
    (h1 : y1 ∈ Icc a b) (h2 : y2 ∈ Icc a b) :
    ‖mordellIntegrandC σ v y2 - mordellIntegrandC σ v y1‖ ≤
      (2 * Real.pi * σ * Y + 2 * Real.pi * U + Real.pi * Real.sqrt 2) * ‖y2 - y1‖ := by
  refine Convex.norm_image_sub_le_of_norm_deriv_le (f := fun y : ℝ => mordellIntegrandC σ v y)
    (s := Icc a b) (fun y _ => (hasDerivAt_mordellIntegrandC_y σ v y).differentiableAt)
    (fun y hy => ?_) (convex_Icc _ _) h1 h2
  rw [(hasDerivAt_mordellIntegrandC_y σ v y).deriv]
  exact norm_mordellIntegrandY'_le_one σ U Y hσ hU v hv y (hS y hy).1 (hS y hy).2

theorem norm_half_riemann_le (σ U Y : ℝ) (hσ : 0 < σ) (hU : 0 ≤ U) (v : ℂ) (hv : ‖v‖ ≤ U)
    (a b : ℝ) (hab : a ≤ b) (hS : ∀ y ∈ Icc a b, |y| ≤ Y ∧ ‖mordellNumC σ v y‖ ≤ 1)
    (N : ℕ) (hN : 0 < N) :
    ‖(∫ s in a..b, mordellIntegrandC σ v s) -
        (((b - a) / N : ℝ) : ℂ) * ∑ i ∈ range N, mordellIntegrandC σ v (a + i * ((b - a) / N))‖ ≤
      (2 * Real.pi * σ * Y + 2 * Real.pi * U + Real.pi * Real.sqrt 2) * (b - a) ^ 2 / (2 * N) :=
  riemann_sum_error (fun y : ℝ => mordellIntegrandC σ v y) (Icc a b) _ a b hab N hN
    (fun x hx y hy => lipschitz_half σ U Y hσ hU v hv a b hS x y hx hy) subset_rfl
    (continuous_mordellIntegrandC σ v).continuousOn

/-- The two-half-line Riemann sum for the peeled moment (`N` nodes per half). -/
noncomputable def mordellPeeledRiemann (σ Y : ℝ) (N : ℕ) (u : ℂ) : ℂ :=
  ((((0 : ℝ) - -Y) / N : ℝ) : ℂ) *
      ∑ i ∈ range N, mordellIntegrandC σ u (-Y + i * (((0 : ℝ) - -Y) / N)) -
    (((Y - (0 : ℝ)) / N : ℝ) : ℂ) *
      ∑ i ∈ range N, mordellIntegrandC σ (u + 1) ((0 : ℝ) + i * ((Y - (0 : ℝ)) / N))

theorem differentiable_mordellPeeledRiemann (σ Y : ℝ) (N : ℕ) :
    Differentiable ℂ (mordellPeeledRiemann σ Y N) := by
  intro u
  unfold mordellPeeledRiemann
  refine DifferentiableAt.sub (DifferentiableAt.const_mul ?_ _) (DifferentiableAt.const_mul ?_ _)
  · exact DifferentiableAt.fun_sum (fun i _ => (differentiable_integrandC_u σ _) u)
  · exact DifferentiableAt.fun_sum (fun i _ =>
      ((differentiable_integrandC_u σ _).comp (differentiable_id.add_const 1)) u)

theorem re_mul_theta_le (u : ℂ) (r : ℝ) (hr : 2 * r ≤ Real.sqrt 2 / 2)
    (hu : ‖u + (1 / 2 : ℂ)‖ ≤ r) : (u * mordellTheta).re ≤ 0 := by
  have := (abs_le.mp (abs_re_mul_theta_add_le u r hu)).2
  linarith

theorem re_succ_mul_theta_ge (u : ℂ) (r : ℝ) (hr : 2 * r ≤ Real.sqrt 2 / 2)
    (hu : ‖u + (1 / 2 : ℂ)‖ ≤ r) : 0 ≤ ((u + 1) * mordellTheta).re := by
  have := (abs_le.mp (abs_re_mul_theta_add_le u r hu)).1
  have h : ((u + 1) * mordellTheta).re = (u * mordellTheta).re + Real.sqrt 2 / 2 := by
    rw [add_mul, one_mul, Complex.add_re, re_mordellTheta]
  rw [h]
  have := Real.sqrt_nonneg 2
  linarith

theorem integrable_mordellPeeledIntegrand (σ r : ℝ) (hσ : 0 < σ) (hr : 2 * r < Real.sqrt 2 / 2)
    (u : ℂ) (hu : ‖u + (1 / 2 : ℂ)‖ ≤ r) :
    Integrable (fun y : ℝ => mordellPeeledIntegrand σ u y) := by
  have hc : 0 < Real.pi * (Real.sqrt 2 / 2 - 2 * r) := mul_pos Real.pi_pos (by linarith)
  have hint := tailMajorU_integrable _ 0 hc le_rfl
  have hmeas : Measurable (fun y : ℝ => mordellPeeledIntegrand σ u y) := by
    have : (fun y : ℝ => mordellPeeledIntegrand σ u y) =
        fun y => mordellNumC σ u y * peelWeight y := rfl
    rw [this]
    refine Measurable.mul ?_ measurable_peelWeight
    exact (by unfold mordellNumC; fun_prop : Continuous fun y : ℝ => mordellNumC σ u y).measurable
  refine hint.mono' hmeas.aestronglyMeasurable ?_
  filter_upwards [(Set.countable_singleton (0 : ℝ)).ae_notMem MeasureTheory.volume] with y hy
  have hy' : y ∈ tailSet 0 := by
    simp only [tailSet, Set.mem_setOf_eq]
    exact abs_pos.mpr (by simpa using hy)
  unfold tailMajorU
  rw [Set.indicator_of_mem hy']
  have := norm_peeled_le σ r hσ u hu y
  nlinarith [Real.exp_pos (-(Real.pi * (Real.sqrt 2 / 2 - 2 * r)) * |y|)]

theorem norm_peeledTail_le (σ r Y : ℝ) (hσ : 0 < σ) (hY : 0 ≤ Y) (hr : 2 * r < Real.sqrt 2 / 2)
    (u : ℂ) (hu : ‖u + (1 / 2 : ℂ)‖ ≤ r) :
    ‖∫ y : ℝ, (tailSet Y).indicator (fun y => mordellPeeledIntegrand σ u y) y‖ ≤
      8 * Real.exp (-(Real.pi * (Real.sqrt 2 / 2 - 2 * r)) * Y) /
        (Real.pi * (Real.sqrt 2 / 2 - 2 * r)) := by
  have hc : 0 < Real.pi * (Real.sqrt 2 / 2 - 2 * r) := mul_pos Real.pi_pos (by linarith)
  rw [← integral_tailMajorU _ Y hc hY]
  refine norm_integral_le_of_norm_le (tailMajorU_integrable _ Y hc hY) (ae_of_all _ fun y => ?_)
  unfold tailMajorU
  by_cases hy : y ∈ tailSet Y
  · rw [Set.indicator_of_mem hy, Set.indicator_of_mem hy]
    have := norm_peeled_le σ r hσ u hu y
    nlinarith [Real.exp_pos (-(Real.pi * (Real.sqrt 2 / 2 - 2 * r)) * |y|)]
  · rw [Set.indicator_of_notMem hy, Set.indicator_of_notMem hy]; simp

theorem mordellPeeledC_split (σ r Y : ℝ) (hσ : 0 < σ) (hY : 0 ≤ Y) (hr : 2 * r < Real.sqrt 2 / 2)
    (u : ℂ) (hu : ‖u + (1 / 2 : ℂ)‖ ≤ r) :
    mordellPeeledC σ u = ((∫ y in (-Y)..0, mordellIntegrandC σ u y) -
      ∫ y in (0 : ℝ)..Y, mordellIntegrandC σ (u + 1) y) +
      ∫ y : ℝ, (tailSet Y).indicator (fun y => mordellPeeledIntegrand σ u y) y := by
  have hI := integrable_mordellPeeledIntegrand σ r hσ hr u hu
  have hs : MeasurableSet (Icc (-Y) Y) := measurableSet_Icc
  have h1 : mordellPeeledC σ u = ∫ y : ℝ, mordellPeeledIntegrand σ u y := rfl
  rw [h1, ← integral_add_compl hs hI]
  congr 1
  · rw [integral_Icc_eq_integral_Ioc, ← intervalIntegral.integral_of_le (by linarith),
      ← intervalIntegral.integral_add_adjacent_intervals (b := 0) hI.intervalIntegrable
        hI.intervalIntegrable]
    have e1 : ∫ y in (-Y)..0, mordellPeeledIntegrand σ u y =
        ∫ y in (-Y)..0, mordellIntegrandC σ u y := by
      refine intervalIntegral.integral_congr (fun y hy => ?_)
      rw [Set.uIcc_of_le (by linarith)] at hy
      rw [mordellPeeledIntegrand_eq_halves, if_neg (not_lt.mpr hy.2)]
    have e2 : ∫ y in (0 : ℝ)..Y, mordellPeeledIntegrand σ u y =
        -∫ y in (0 : ℝ)..Y, mordellIntegrandC σ (u + 1) y := by
      rw [← intervalIntegral.integral_neg]
      refine intervalIntegral.integral_congr_ae (ae_of_all _ fun y hy => ?_)
      rw [Set.uIoc_of_le hY] at hy
      rw [mordellPeeledIntegrand_eq_halves, if_pos hy.1]
    rw [e1, e2]; ring
  · 
    rw [integral_indicator (by rw [tailSet_eq_compl]; exact hs.compl), tailSet_eq_compl]

/-- **σ-uniform quadrature error for the peeled moment.** -/
theorem mordellPeeled_quadrature_error (σ r Y : ℝ) (hσ : 0 < σ) (hY : 0 ≤ Y)
    (hr : 2 * r < Real.sqrt 2 / 2) (u : ℂ) (hu : ‖u + (1 / 2 : ℂ)‖ ≤ r) (N : ℕ) (hN : 0 < N) :
    ‖mordellPeeledC σ u - mordellPeeledRiemann σ Y N u‖ ≤
      8 * Real.exp (-(Real.pi * (Real.sqrt 2 / 2 - 2 * r)) * Y) /
          (Real.pi * (Real.sqrt 2 / 2 - 2 * r)) +
        (2 * Real.pi * σ * Y + 2 * Real.pi * (1 / 2 + r) + Real.pi * Real.sqrt 2) *
          ((0 - -Y) ^ 2 / (2 * N) + (Y - 0) ^ 2 / (2 * N)) := by
  have hr0 : 0 ≤ r := (norm_nonneg _).trans hu
  have hU : 0 ≤ 1 / 2 + r := by linarith
  have hn1 : ‖u‖ ≤ 1 / 2 + r := by
    calc ‖u‖ = ‖(u + (1 / 2 : ℂ)) - 1 / 2‖ := by ring_nf
      _ ≤ ‖u + (1 / 2 : ℂ)‖ + ‖(1 / 2 : ℂ)‖ := norm_sub_le _ _
      _ ≤ r + 1 / 2 := by
          have : ‖(1 / 2 : ℂ)‖ = 1 / 2 := by simp
          linarith
      _ = 1 / 2 + r := by ring
  have hn2 : ‖u + 1‖ ≤ 1 / 2 + r := by
    calc ‖u + 1‖ = ‖(u + (1 / 2 : ℂ)) + 1 / 2‖ := by ring_nf
      _ ≤ ‖u + (1 / 2 : ℂ)‖ + ‖(1 / 2 : ℂ)‖ := norm_add_le _ _
      _ ≤ r + 1 / 2 := by
          have : ‖(1 / 2 : ℂ)‖ = 1 / 2 := by simp
          linarith
      _ = 1 / 2 + r := by ring
  have hr' : 2 * r ≤ Real.sqrt 2 / 2 := hr.le
  have hS1 : ∀ y ∈ Icc (-Y) (0 : ℝ), |y| ≤ Y ∧ ‖mordellNumC σ u y‖ ≤ 1 := by
    intro y hy
    refine ⟨abs_le.mpr ⟨hy.1, by linarith [hy.2]⟩, norm_mordellNumC_le_one σ hσ u y ?_⟩
    exact mul_nonneg_of_nonpos_of_nonpos hy.2 (re_mul_theta_le u r hr' hu)
  have hS2 : ∀ y ∈ Icc (0 : ℝ) Y, |y| ≤ Y ∧ ‖mordellNumC σ (u + 1) y‖ ≤ 1 := by
    intro y hy
    refine ⟨abs_le.mpr ⟨by linarith [hy.1], hy.2⟩, norm_mordellNumC_le_one σ hσ _ y ?_⟩
    exact mul_nonneg hy.1 (re_succ_mul_theta_ge u r hr' hu)
  have q1 := norm_half_riemann_le σ (1 / 2 + r) Y hσ hU u hn1 (-Y) 0 (by linarith) hS1 N hN
  have q2 := norm_half_riemann_le σ (1 / 2 + r) Y hσ hU (u + 1) hn2 0 Y hY hS2 N hN
  have ht := norm_peeledTail_le σ r Y hσ hY hr u hu
  rw [mordellPeeledC_split σ r Y hσ hY hr u hu]
  unfold mordellPeeledRiemann
  set A1 := ∫ y in (-Y)..0, mordellIntegrandC σ u y
  set A2 := ∫ y in (0 : ℝ)..Y, mordellIntegrandC σ (u + 1) y
  set T := ∫ y : ℝ, (tailSet Y).indicator (fun y => mordellPeeledIntegrand σ u y) y
  set S1 := ((((0 : ℝ) - -Y) / N : ℝ) : ℂ) *
      ∑ i ∈ range N, mordellIntegrandC σ u (-Y + i * (((0 : ℝ) - -Y) / N))
  set S2 := (((Y - (0 : ℝ)) / N : ℝ) : ℂ) *
      ∑ i ∈ range N, mordellIntegrandC σ (u + 1) ((0 : ℝ) + i * ((Y - (0 : ℝ)) / N))
  have e : A1 - A2 + T - (S1 - S2) = (A1 - S1) - (A2 - S2) + T := by ring
  rw [e]
  calc _ ≤ ‖(A1 - S1) - (A2 - S2)‖ + ‖T‖ := norm_add_le _ _
    _ ≤ (‖A1 - S1‖ + ‖A2 - S2‖) + ‖T‖ := by gcongr; exact norm_sub_le _ _
    _ ≤ _ := by
      have h1 : ‖A1 - S1‖ ≤ (2 * Real.pi * σ * Y + 2 * Real.pi * (1 / 2 + r) +
          Real.pi * Real.sqrt 2) * (0 - -Y) ^ 2 / (2 * N) := q1
      have h2 : ‖A2 - S2‖ ≤ (2 * Real.pi * σ * Y + 2 * Real.pi * (1 / 2 + r) +
          Real.pi * Real.sqrt 2) * (Y - 0) ^ 2 / (2 * N) := q2
      have e3 : (2 * Real.pi * σ * Y + 2 * Real.pi * (1 / 2 + r) + Real.pi * Real.sqrt 2) *
          ((0 - -Y) ^ 2 / (2 * N) + (Y - 0) ^ 2 / (2 * N)) =
          (2 * Real.pi * σ * Y + 2 * Real.pi * (1 / 2 + r) + Real.pi * Real.sqrt 2) *
            (0 - -Y) ^ 2 / (2 * N) +
          (2 * Real.pi * σ * Y + 2 * Real.pi * (1 / 2 + r) + Real.pi * Real.sqrt 2) *
            (Y - 0) ^ 2 / (2 * N) := by ring
      rw [e3]
      linarith

/-- The quadrature-error constant for the peeled moment. -/
noncomputable def peeledQuadErr (σ r Y : ℝ) (N : ℕ) : ℝ :=
  8 * Real.exp (-(Real.pi * (Real.sqrt 2 / 2 - 2 * r)) * Y) /
          (Real.pi * (Real.sqrt 2 / 2 - 2 * r)) +
    (2 * Real.pi * σ * Y + 2 * Real.pi * (1 / 2 + r) + Real.pi * Real.sqrt 2) *
      ((0 - -Y) ^ 2 / (2 * N) + (Y - 0) ^ 2 / (2 * N))

/-- **Taylor of the peeled moment with quadrature coefficients** (complex centre `a` real). -/
theorem mordellPeeled_taylorR (σ r Y a ρ s : ℝ) (hσ : 0 < σ) (hY : 0 ≤ Y)
    (hr : 2 * r < Real.sqrt 2 / 2) (hρ : 0 < ρ) (ha : |a + 1 / 2| + ρ ≤ r)
    (hs : 0 ≤ s) (hsρ : s < ρ) (N : ℕ) (hN : 0 < N) (z : ℂ) (hz : ‖z - (a : ℂ)‖ ≤ s) (n : ℕ) :
    ‖mordellPeeledC σ z -
        ∑ k ∈ range n, ((k.factorial : ℂ))⁻¹ • (z - (a : ℂ)) ^ k •
          iteratedDeriv k (mordellPeeledRiemann σ Y N) (a : ℂ)‖ ≤
      ((8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * r))) * (s / ρ) ^ n + peeledQuadErr σ r Y N) /
        (1 - s / ρ) := by
  have hsph : ∀ w ∈ Metric.sphere (a : ℂ) ρ, ‖w + (1 / 2 : ℂ)‖ ≤ r := by
    intro w hw
    rw [mem_sphere_iff_norm] at hw
    calc ‖w + (1 / 2 : ℂ)‖ = ‖(w - (a : ℂ)) + (((a + 1 / 2 : ℝ)) : ℂ)‖ := by push_cast; ring_nf
      _ ≤ ‖w - (a : ℂ)‖ + ‖(((a + 1 / 2 : ℝ)) : ℂ)‖ := norm_add_le _ _
      _ ≤ ρ + |a + 1 / 2| := by rw [hw, Complex.norm_real, Real.norm_eq_abs]
      _ ≤ r := by linarith
  have hP := differentiable_mordellPeeledC σ hσ
  have hR := differentiable_mordellPeeledRiemann σ Y N
  have hcoef : ∀ k : ℕ, ‖iteratedDeriv k (mordellPeeledC σ) (a : ℂ) -
      iteratedDeriv k (mordellPeeledRiemann σ Y N) (a : ℂ)‖ ≤
        k.factorial * peeledQuadErr σ r Y N / ρ ^ k := by
    intro k
    have hsub := iteratedDeriv_sub (n := k) (x := (a : ℂ))
      (hP.contDiff.contDiffAt) (hR.contDiff.contDiffAt)
    rw [← hsub]
    refine Complex.norm_iteratedDeriv_le_of_forall_mem_sphere_norm_le
      (c := (a : ℂ)) (R := ρ) (C := peeledQuadErr σ r Y N) k hρ
      ((hP.sub hR).diffContOnCl (s := Metric.ball (a : ℂ) ρ)) ?_
    intro w hw
    exact mordellPeeled_quadrature_error σ r Y hσ hY hr w (hsph w hw) N hN
  have hE0 : 0 ≤ peeledQuadErr σ r Y N := by
    have := (norm_nonneg _).trans (hcoef 0)
    simpa using this
  have h1 := taylor_remainder_cauchy (mordellPeeledC σ) hP (a : ℂ) ρ s
    (8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * r))) hρ hs hsρ
    (fun w hw => norm_mordellPeeledC_le σ r hσ hr w (hsph w hw)) z hz n
  have h2 := norm_taylor_coeff_err_sum (mordellPeeledC σ) (mordellPeeledRiemann σ Y N) (a : ℂ) ρ s
    (peeledQuadErr σ r Y N) hρ hs hsρ hE0 hcoef z hz n
  have e : mordellPeeledC σ z -
      ∑ k ∈ range n, ((k.factorial : ℂ))⁻¹ • (z - (a : ℂ)) ^ k •
        iteratedDeriv k (mordellPeeledRiemann σ Y N) (a : ℂ) =
      (mordellPeeledC σ z - ∑ k ∈ range n, ((k.factorial : ℂ))⁻¹ • (z - (a : ℂ)) ^ k •
          iteratedDeriv k (mordellPeeledC σ) (a : ℂ)) +
        ∑ k ∈ range n, ((k.factorial : ℂ))⁻¹ • (z - (a : ℂ)) ^ k •
          (iteratedDeriv k (mordellPeeledC σ) (a : ℂ) -
            iteratedDeriv k (mordellPeeledRiemann σ Y N) (a : ℂ)) := by
    simp only [smul_sub, Finset.sum_sub_distrib]
    ring
  rw [e]
  refine (norm_add_le _ _).trans ?_
  have := add_le_add h1 h2
  calc _ ≤ _ := this
    _ = _ := by rw [← add_div]

end ThreeTen
end DirichletDivisor
