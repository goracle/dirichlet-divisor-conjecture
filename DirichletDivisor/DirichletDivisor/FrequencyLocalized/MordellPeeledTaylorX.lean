module

public import DirichletDivisor.FrequencyLocalized.MordellPeeledBound
public import DirichletDivisor.FrequencyLocalized.MordellComplexCauchy

@[expose] public section

set_option linter.style.whitespace false

/-!
# Taylor expansion of the peeled Mordell moment on `x`-subintervals (WP2, edge band)

The peeled moment `mordellPeeledC σ` is entire in `u` (Gaussian domination, factor bounded by 3),
so the Cauchy–Taylor theorem applies on any disc, and `norm_mordellPeeledC_le` bounds it on the
sphere when the disc lies inside `‖u + 1/2‖ ≤ r < √2/4`.
-/

namespace DirichletDivisor
namespace ThreeTen

open MeasureTheory Complex Metric Finset

/-- The factor `1/cosh z - 2e^{-z}·1_{y>0}` of the peeled integrand. -/
noncomputable def peelWeight (y : ℝ) : ℂ :=
  1 / Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ)) -
    if 0 < y then 2 * Complex.exp (-((Real.pi : ℂ) * mordellTheta * (y : ℂ))) else 0

theorem mordellPeeledIntegrand_eq (σ : ℝ) (u : ℂ) (y : ℝ) :
    mordellPeeledIntegrand σ u y = mordellNumC σ u y * peelWeight y := rfl

theorem norm_peelWeight_le (y : ℝ) : ‖peelWeight y‖ ≤ 3 := by
  have hc := one_le_norm_cosh_mordell y
  have h1 : ‖1 / Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))‖ ≤ 1 := by
    rw [norm_div, norm_one]; exact div_le_self zero_le_one hc
  unfold peelWeight
  by_cases hy : 0 < y
  · rw [if_pos hy]
    have h2 : ‖2 * Complex.exp (-((Real.pi : ℂ) * mordellTheta * (y : ℂ)))‖ ≤ 2 := by
      rw [norm_mul, Complex.norm_exp]
      have : (-((Real.pi : ℂ) * mordellTheta * (y : ℂ))).re ≤ 0 := by
        rw [Complex.neg_re]
        have : ((Real.pi : ℂ) * mordellTheta * (y : ℂ)).re = Real.pi * y * (Real.sqrt 2 / 2) := by
          rw [mordellTheta_eq]; simp; ring
        rw [this]
        have := Real.sqrt_nonneg 2
        have := Real.pi_pos
        nlinarith [mul_pos Real.pi_pos hy]
      have h3 : Real.exp (-((Real.pi : ℂ) * mordellTheta * (y : ℂ))).re ≤ 1 :=
        Real.exp_le_one_iff.mpr this
      have h4 : ‖(2 : ℂ)‖ = 2 := by norm_num
      rw [h4]; nlinarith
    calc _ ≤ ‖1 / Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))‖ +
          ‖2 * Complex.exp (-((Real.pi : ℂ) * mordellTheta * (y : ℂ)))‖ := norm_sub_le _ _
      _ ≤ 3 := by linarith
  · rw [if_neg hy, sub_zero]; linarith

theorem measurable_peelWeight : Measurable peelWeight := by
  unfold peelWeight
  refine Measurable.sub (by fun_prop) ?_
  exact Measurable.ite measurableSet_Ioi (by fun_prop) measurable_const

/-- **The peeled moment is entire in `u`.** -/
theorem differentiableAt_mordellPeeledC (σ : ℝ) (hσ : 0 < σ) (u0 : ℂ) :
    DifferentiableAt ℂ (mordellPeeledC σ) u0 := by
  have hmeasN : ∀ x : ℂ, Continuous (fun y : ℝ => mordellNumC σ x y) := by
    intro x; unfold mordellNumC; fun_prop
  have hmeasF : ∀ x : ℂ, Measurable (fun y : ℝ => mordellNumC σ x y * peelWeight y) := by
    intro x
    exact (hmeasN x).measurable.mul measurable_peelWeight
  have hmeasF' : ∀ x : ℂ, Measurable (fun y : ℝ =>
      (-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))) * mordellNumC σ x y * peelWeight y) := by
    intro x
    exact (((by fun_prop : Continuous fun y : ℝ =>
      (-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ)))).measurable).mul
        (hmeasN x).measurable).mul measurable_peelWeight
  set U : ℝ := ‖u0‖ + 1 with hUdef
  have hU : ∀ x ∈ ball u0 1, ‖x‖ ≤ U := by
    intro x hx
    have := mem_ball.mp hx
    have h := norm_le_norm_add_norm_sub' x u0
    rw [dist_eq_norm] at this
    linarith
  have hd : HasDerivAt (fun x : ℂ => ∫ y : ℝ, mordellNumC σ x y * peelWeight y)
      (∫ y : ℝ, (-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))) * mordellNumC σ u0 y *
        peelWeight y) u0 := by
    refine (hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := volume)
      (F := fun x y => mordellNumC σ x y * peelWeight y)
      (F' := fun x y => (-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))) * mordellNumC σ x y *
        peelWeight y)
      (x₀ := u0) (s := ball u0 1) (bound := fun y => 3 * mordellDom 1 σ U y)
      (ball_mem_nhds u0 one_pos)
      (Filter.Eventually.of_forall fun x => (hmeasF x).aestronglyMeasurable)
      ?_ (hmeasF' u0).aestronglyMeasurable ?_ ?_ ?_).2
    · have hi := (integrable_mordellDom 0 σ U hσ).const_mul 3
      refine hi.mono' (hmeasF u0).aestronglyMeasurable (ae_of_all _ fun y => ?_)
      rw [norm_mul]
      have h1 := norm_mordellNumC_le σ U u0 (hU u0 (mem_ball_self one_pos)) y
      have h2 := norm_peelWeight_le y
      have e2 : Real.exp (-(Real.pi * σ * y ^ 2) + 2 * Real.pi * U * |y|) ≤
          mordellDom 0 σ U y := by
        have := (norm_mordellIntegrandC_le σ U hσ u0 (hU u0 (mem_ball_self one_pos)) y)
        unfold mordellIntegrandC at this
        have hc := one_le_norm_cosh_mordell y
        have hN := norm_mordellNumC_le σ U u0 (hU u0 (mem_ball_self one_pos)) y
        unfold mordellDom
        have e3 : Real.exp (-(Real.pi * σ * y ^ 2) + 2 * Real.pi * U * |y|) ≤
            Real.exp (-(Real.pi * σ / 2) * y ^ 2) *
              Real.exp ((Real.pi * U) ^ 2 / (Real.pi * σ / 2)) := by
          rw [← Real.exp_add]; exact Real.exp_le_exp.mpr (exp_gauss_absorb σ U y hσ)
        rw [abs_mul, abs_of_pos (Real.exp_pos _)]
        simpa using e3
      nlinarith [norm_nonneg (mordellNumC σ u0 y), norm_nonneg (peelWeight y)]
    · refine ae_of_all _ (fun y x hx => ?_)
      have h1 := norm_mordellIntegrandC'_le σ U hσ x (hU x hx) y
      unfold mordellIntegrandC' at h1
      have hc := one_le_norm_cosh_mordell y
      have hk : ‖(-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))) * mordellNumC σ x y‖ ≤
          mordellDom 1 σ U y := by
        have hd0 := norm_mordellNumC_le σ U x (hU x hx) y
        have hk0 : ‖-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))‖ = 2 * Real.pi * |y| := by
          have := norm_mordellC y
          unfold mordellDerivC at this; exact this
        rw [norm_mul, hk0]
        have e2 : Real.exp (-(Real.pi * σ * y ^ 2) + 2 * Real.pi * U * |y|) ≤
            Real.exp (-(Real.pi * σ / 2) * y ^ 2) *
              Real.exp ((Real.pi * U) ^ 2 / (Real.pi * σ / 2)) := by
          rw [← Real.exp_add]; exact Real.exp_le_exp.mpr (exp_gauss_absorb σ U y hσ)
        have hdom : mordellDom 1 σ U y =
            2 * Real.pi * |y| * (Real.exp (-(Real.pi * σ / 2) * y ^ 2) *
              Real.exp ((Real.pi * U) ^ 2 / (Real.pi * σ / 2))) := by
          unfold mordellDom
          have hE := Real.exp_pos (-(Real.pi * σ / 2) * y ^ 2)
          simp [abs_mul, abs_of_pos hE, abs_of_pos Real.pi_pos]
          ring
        rw [hdom]
        exact mul_le_mul_of_nonneg_left (hd0.trans e2) (by positivity)
      rw [norm_mul]
      have h2 := norm_peelWeight_le y
      have := mul_le_mul hk h2 (norm_nonneg _) (by
        have : 0 ≤ ‖(-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))) * mordellNumC σ x y‖ :=
          norm_nonneg _
        exact this.trans hk)
      linarith
    · exact (integrable_mordellDom 1 σ U hσ).const_mul 3
    · refine ae_of_all _ (fun y x _ => ?_)
      exact (hasDerivAt_mordellNumC σ y x).mul_const (peelWeight y) |>.congr_deriv (by ring)
  have : mordellPeeledC σ = fun x : ℂ => ∫ y : ℝ, mordellNumC σ x y * peelWeight y := rfl
  rw [this]
  exact hd.differentiableAt

theorem differentiable_mordellPeeledC (σ : ℝ) (hσ : 0 < σ) : Differentiable ℂ (mordellPeeledC σ) :=
  fun u => differentiableAt_mordellPeeledC σ hσ u

/-- **Taylor of the peeled moment `P(u0 + βx)` on an `x`-subinterval** (exact Taylor coefficients
`iteratedDeriv k (mordellPeeledC σ)` at the real centre `a = u0 + β xc`; the Cauchy radius `ρ` must
keep the sphere inside `‖u + 1/2‖ ≤ r < √2/4`). -/
theorem mordellPeeled_taylor_x (σ u0 β xc h ρ r : ℝ) (n : ℕ) (hσ : 0 < σ) (hρ : 0 < ρ)
    (hr : 2 * r < Real.sqrt 2 / 2) (ha : |u0 + β * xc + 1 / 2| + ρ ≤ r)
    (hh : 0 ≤ h) (hs : |β| * h < ρ) (x : ℝ) (hx : |x - xc| ≤ h) :
    ‖mordellPeeledC σ (((u0 + β * x : ℝ)) : ℂ) -
        ∑ k ∈ range n, ((k.factorial : ℂ))⁻¹ • (((β * (x - xc) : ℝ)) : ℂ) ^ k •
          iteratedDeriv k (mordellPeeledC σ) (((u0 + β * xc : ℝ)) : ℂ)‖ ≤
      (8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * r))) * (|β| * h / ρ) ^ n / (1 - |β| * h / ρ) := by
  have hz : ‖(((u0 + β * x : ℝ)) : ℂ) - (((u0 + β * xc : ℝ)) : ℂ)‖ ≤ |β| * h := by
    rw [← Complex.ofReal_sub, Complex.norm_real, Real.norm_eq_abs,
      show u0 + β * x - (u0 + β * xc) = β * (x - xc) by ring, abs_mul]
    exact mul_le_mul_of_nonneg_left hx (abs_nonneg _)
  have key := taylor_remainder_cauchy (mordellPeeledC σ) (differentiable_mordellPeeledC σ hσ)
    (((u0 + β * xc : ℝ)) : ℂ) ρ (|β| * h) (8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * r))) hρ
    (mul_nonneg (abs_nonneg _) hh) hs ?_ (((u0 + β * x : ℝ)) : ℂ) hz n
  · rw [show (((u0 + β * x : ℝ)) : ℂ) - (((u0 + β * xc : ℝ)) : ℂ) = (((β * (x - xc) : ℝ)) : ℂ) by
      rw [← Complex.ofReal_sub]; congr 1; ring] at key
    exact key
  · intro w hw
    rw [mem_sphere_iff_norm] at hw
    refine norm_mordellPeeledC_le σ r hσ hr w ?_
    calc ‖w + (1 / 2 : ℂ)‖ = ‖(w - (((u0 + β * xc : ℝ)) : ℂ)) +
          ((((u0 + β * xc + 1 / 2 : ℝ)) : ℂ))‖ := by push_cast; ring_nf
      _ ≤ ‖w - (((u0 + β * xc : ℝ)) : ℂ)‖ + ‖((((u0 + β * xc + 1 / 2 : ℝ)) : ℂ))‖ :=
          norm_add_le _ _
      _ ≤ ρ + |u0 + β * xc + 1 / 2| := by
          rw [hw, Complex.norm_real, Real.norm_eq_abs]
      _ ≤ r := by linarith

end ThreeTen
end DirichletDivisor
