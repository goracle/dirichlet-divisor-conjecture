module

public import DirichletDivisor.FrequencyLocalized.MordellUniform

@[expose] public section

set_option linter.style.whitespace false

/-!
# σ-uniform quadrature for the Mordell moment

Tail majorant `4e^{-c|y|}` (so `∫_{|y|>Y} ≤ 8e^{-cY}/c`), σ-uniform `y`-Lipschitz constant
`4(2πσY+2πU+π√2)`, and the resulting σ-uniform quadrature error.
-/

open MeasureTheory Set

namespace DirichletDivisor
namespace ThreeTen

/-- σ-uniform tail majorant. -/
noncomputable def tailMajorU (c Y : ℝ) : ℝ → ℝ :=
  (tailSet Y).indicator (fun y => 4 * Real.exp (-c * |y|))

theorem tailSet_eq_union (Y : ℝ) (hY : 0 ≤ Y) : tailSet Y = Ioi Y ∪ Iio (-Y) := by
  ext y
  simp only [tailSet, mem_setOf_eq, mem_union, mem_Ioi, mem_Iio]
  constructor
  · intro h
    rcases le_total 0 y with h0 | h0
    · left; rwa [abs_of_nonneg h0] at h
    · right; rw [abs_of_nonpos h0] at h; linarith
  · rintro (h | h)
    · exact lt_of_lt_of_le h (le_abs_self y)
    · exact lt_of_lt_of_le (by linarith) (neg_le_abs y)

theorem integrableOn_tailU_Ioi (c Y : ℝ) (hc : 0 < c) (hY : 0 ≤ Y) :
    IntegrableOn (fun y : ℝ => 4 * Real.exp (-c * |y|)) (Ioi Y) := by
  have h : IntegrableOn (fun y : ℝ => 4 * Real.exp (-c * y)) (Ioi Y) :=
    (integrableOn_exp_mul_Ioi (by linarith : -c < 0) Y).const_mul 4
  refine h.congr_fun (fun y hy => ?_) measurableSet_Ioi
  have : 0 ≤ y := le_trans hY (le_of_lt hy)
  simp [abs_of_nonneg this]

theorem integrableOn_tailU_Iio (c Y : ℝ) (hc : 0 < c) (hY : 0 ≤ Y) :
    IntegrableOn (fun y : ℝ => 4 * Real.exp (-c * |y|)) (Iio (-Y)) := by
  have h : IntegrableOn (fun y : ℝ => 4 * Real.exp (c * y)) (Iic (-Y)) :=
    (integrableOn_exp_mul_Iic hc (-Y)).const_mul 4
  have h' : IntegrableOn (fun y : ℝ => 4 * Real.exp (c * y)) (Iio (-Y)) :=
    h.mono_set Iio_subset_Iic_self
  refine h'.congr_fun (fun y hy => ?_) measurableSet_Iio
  have : y ≤ 0 := by have := mem_Iio.mp hy; linarith
  simp [abs_of_nonpos this]

theorem tailMajorU_integrable (c Y : ℝ) (hc : 0 < c) (hY : 0 ≤ Y) :
    Integrable (tailMajorU c Y) := by
  unfold tailMajorU
  rw [integrable_indicator_iff (by
    rw [tailSet_eq_union Y hY]; exact measurableSet_Ioi.union measurableSet_Iio)]
  rw [tailSet_eq_union Y hY]
  exact (integrableOn_tailU_Ioi c Y hc hY).union (integrableOn_tailU_Iio c Y hc hY)

theorem integral_tailMajorU (c Y : ℝ) (hc : 0 < c) (hY : 0 ≤ Y) :
    ∫ y, tailMajorU c Y y = 8 * Real.exp (-c * Y) / c := by
  unfold tailMajorU
  have hm : MeasurableSet (tailSet Y) := by
    rw [tailSet_eq_union Y hY]; exact measurableSet_Ioi.union measurableSet_Iio
  rw [integral_indicator hm, tailSet_eq_union Y hY]
  have hd : Disjoint (Ioi Y) (Iio (-Y)) := by
    rw [Set.disjoint_left]
    intro y h1 h2
    have := mem_Ioi.mp h1; have := mem_Iio.mp h2; linarith
  rw [setIntegral_union hd measurableSet_Iio (integrableOn_tailU_Ioi c Y hc hY)
    (integrableOn_tailU_Iio c Y hc hY)]
  have e1 : ∫ y in Ioi Y, 4 * Real.exp (-c * |y|) = 4 * (Real.exp (-c * Y) / c) := by
    rw [setIntegral_congr_fun measurableSet_Ioi (g := fun y => 4 * Real.exp (-c * y))
      (fun y hy => by
        have : 0 ≤ y := le_trans hY (le_of_lt hy)
        simp [abs_of_nonneg this])]
    rw [integral_const_mul, integral_exp_mul_Ioi (by linarith : -c < 0)]
    field_simp
  have e2 : ∫ y in Iio (-Y), 4 * Real.exp (-c * |y|) = 4 * (Real.exp (-c * Y) / c) := by
    rw [setIntegral_congr_fun measurableSet_Iio (g := fun y => 4 * Real.exp (c * y))
      (fun y hy => by
        have : y ≤ 0 := by have := mem_Iio.mp hy; linarith
        simp [abs_of_nonpos this])]
    rw [integral_const_mul, ← integral_Iic_eq_integral_Iio (x := -Y), integral_exp_mul_Iic hc]
    have : c * -Y = -c * Y := by ring
    rw [this]
  rw [e1, e2]; ring

theorem norm_mordellTailC_le_unif (σ Y U : ℝ) (hσ : 0 < σ) (hY : 0 ≤ Y)
    (hU : 2 * U < Real.sqrt 2 / 2) (u : ℂ) (hu : ‖u‖ ≤ U) :
    ‖mordellTailC σ Y u‖ ≤ 8 * Real.exp (-(Real.pi * (Real.sqrt 2 / 2 - 2 * U)) * Y) /
      (Real.pi * (Real.sqrt 2 / 2 - 2 * U)) := by
  have hc : 0 < Real.pi * (Real.sqrt 2 / 2 - 2 * U) :=
    mul_pos Real.pi_pos (by linarith)
  rw [← integral_tailMajorU _ Y hc hY]
  unfold mordellTailC
  refine norm_integral_le_of_norm_le (tailMajorU_integrable _ Y hc hY) (ae_of_all _ fun y => ?_)
  unfold tailMajorU
  by_cases hy : y ∈ tailSet Y
  · rw [Set.indicator_of_mem hy, Set.indicator_of_mem hy]
    exact norm_mordellIntegrandC_unif σ U hσ u (by linarith [(norm_nonneg u)]) y
  · rw [Set.indicator_of_notMem hy, Set.indicator_of_notMem hy]; simp

theorem lipschitz_mordellIntegrandC_unif (σ U Y : ℝ) (hσ : 0 < σ) (hU : 2 * U ≤ Real.sqrt 2 / 2)
    (u : ℂ) (hu : ‖u‖ ≤ U) (y1 y2 : ℝ) (h1 : y1 ∈ Icc (-Y) Y) (h2 : y2 ∈ Icc (-Y) Y) :
    ‖mordellIntegrandC σ u y2 - mordellIntegrandC σ u y1‖ ≤
      (4 * (2 * Real.pi * σ * Y + 2 * Real.pi * U + Real.pi * Real.sqrt 2)) * ‖y2 - y1‖ := by
  refine Convex.norm_image_sub_le_of_norm_deriv_le (f := fun y : ℝ => mordellIntegrandC σ u y)
    (s := Icc (-Y) Y) (fun y _ => (hasDerivAt_mordellIntegrandC_y σ u y).differentiableAt)
    (fun y hy => ?_) (convex_Icc _ _) h1 h2
  rw [(hasDerivAt_mordellIntegrandC_y σ u y).deriv]
  exact norm_mordellIntegrandY'_unif σ U Y hσ hU u hu y (abs_le.mpr ⟨hy.1, hy.2⟩)

/-- **σ-uniform quadrature error**: tail `8e^{-cY}/c` plus `4(2πσY+2πU+π√2)(2Y)²/(2N)`. -/
theorem mordell_quadrature_error_unif (σ Y U : ℝ) (hσ : 0 < σ) (hY : 0 ≤ Y)
    (hU : 2 * U < Real.sqrt 2 / 2) (u : ℂ) (hu : ‖u‖ ≤ U) (N : ℕ) (hN : 0 < N) :
    ‖mordellMomentC σ u -
        ((((Y - -Y) / N : ℝ)) : ℂ) *
          ∑ i ∈ Finset.range N, mordellIntegrandC σ u (-Y + i * ((Y - -Y) / N))‖ ≤
      8 * Real.exp (-(Real.pi * (Real.sqrt 2 / 2 - 2 * U)) * Y) /
          (Real.pi * (Real.sqrt 2 / 2 - 2 * U)) +
        (4 * (2 * Real.pi * σ * Y + 2 * Real.pi * U + Real.pi * Real.sqrt 2)) *
          (Y - -Y) ^ 2 / (2 * N) := by
  have hsplit := mordellMomentC_split σ Y U hσ hY u hu
  have hq := riemann_sum_error (fun y : ℝ => mordellIntegrandC σ u y) (Icc (-Y) Y)
    (4 * (2 * Real.pi * σ * Y + 2 * Real.pi * U + Real.pi * Real.sqrt 2)) (-Y) Y (by linarith) N hN
    (fun x hx y hy => lipschitz_mordellIntegrandC_unif σ U Y hσ hU.le u hu x y hx hy) subset_rfl
    (continuous_mordellIntegrandC σ u).continuousOn
  have ht := norm_mordellTailC_le_unif σ Y U hσ hY hU u hu
  have e : mordellMomentC σ u -
      ((((Y - -Y) / N : ℝ)) : ℂ) *
        ∑ i ∈ Finset.range N, mordellIntegrandC σ u (-Y + i * ((Y - -Y) / N)) =
      ((∫ y in (-Y)..Y, mordellIntegrandC σ u y) -
        ((((Y - -Y) / N : ℝ)) : ℂ) *
          ∑ i ∈ Finset.range N, mordellIntegrandC σ u (-Y + i * ((Y - -Y) / N))) +
        mordellTailC σ Y u := by
    rw [hsplit]; ring
  rw [e]
  refine (norm_add_le _ _).trans ?_
  have := add_le_add hq ht
  linarith

end ThreeTen
end DirichletDivisor
