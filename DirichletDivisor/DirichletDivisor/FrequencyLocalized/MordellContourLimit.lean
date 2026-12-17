module

public import DirichletDivisor.FrequencyLocalized.MordellContour

@[expose] public section

set_option linter.style.whitespace false

/-!
# `MordellShift`, part 2: decay, the rectangle limit, the constant `κ = θ⁻¹`

* `norm_mordellHt_le`: on the vertical sides `|Re y| = T`, `0 ≤ Im y ≤ c`, the pole-subtracted
  function `Ht` is bounded by `mordellVB σ u T`, which tends to `0` (Gaussian over `sinh`).
* `mordellHt_line_eq`: the rectangle theorem plus that decay gives `∫_ℝ Ht = ∫_ℝ Ht(· + θ)`.
* `mordell_diff_eq`: `∫ F_u − ∫ F_u(· + θ) = 2 N(y₀) κ`, `κ = ∫_ℝ sech(πθ t) dt`.
* `mordellKappa`: `κ = θ⁻¹` (from the step-`1` equation `mordellInt_add_one`, no contour).
* `mordellShift_of_pos`: `MordellShift σ u` for `σ > 0`; `mordellK_diff2_of_pos`: unconditional.
-/

namespace DirichletDivisor
namespace ThreeTen

open Filter Topology

/-! ### Decay on the vertical sides -/

theorem mordellN_exponent_re (σ u x s : ℝ) :
    (-((Real.pi : ℂ) * (σ : ℂ)) * ((x : ℂ) + (s : ℂ) * Complex.I) ^ 2 -
      2 * (Real.pi : ℂ) * (u : ℂ) * mordellTheta * ((x : ℂ) + (s : ℂ) * Complex.I)).re =
    -(Real.pi * σ) * (x ^ 2 - s ^ 2) - 2 * Real.pi * u * mordellC * (x - s) := by
  simp [pow_two, Complex.mul_re, Complex.mul_im, mordellTheta_re, mordellTheta_im] <;> ring

/-- The bound for `Ht` on the vertical sides. -/
noncomputable def mordellVB (σ u T : ℝ) : ℝ :=
  (Real.exp (-(Real.pi * σ) * (T ^ 2 - mordellC ^ 2) +
      2 * Real.pi * |u| * mordellC * (T + mordellC)) + ‖mordellN σ u mordellY0‖) /
    Real.sinh (Real.pi * mordellC * (T - mordellC))

theorem norm_mordellN_le (σ u : ℝ) (hσ : 0 ≤ σ) {x s T : ℝ} (hc : mordellC < T)
    (hx : |x| = T) (hs0 : 0 ≤ s) (hs1 : s ≤ mordellC) :
    ‖mordellN σ u ((x : ℂ) + (s : ℂ) * Complex.I)‖ ≤
      Real.exp (-(Real.pi * σ) * (T ^ 2 - mordellC ^ 2) +
        2 * Real.pi * |u| * mordellC * (T + mordellC)) := by
  unfold mordellN
  rw [Complex.norm_exp, mordellN_exponent_re]
  apply Real.exp_le_exp.2
  have hc0 := mordellC_pos
  have hx2 : x ^ 2 = T ^ 2 := by rw [← sq_abs, hx]
  have hs2 : s ^ 2 ≤ mordellC ^ 2 := by
    nlinarith [mul_nonneg hs0 (sub_nonneg.2 hs1), mul_nonneg hc0.le (sub_nonneg.2 hs1)]
  have hxs : |x - s| ≤ T + mordellC := by
    calc |x - s| ≤ |x| + |s| := abs_sub _ _
      _ ≤ T + mordellC := by rw [hx, abs_of_nonneg hs0]; linarith
  have hpσ : 0 ≤ Real.pi * σ := mul_nonneg Real.pi_pos.le hσ
  have h1 : -(Real.pi * σ) * (x ^ 2 - s ^ 2) ≤ -(Real.pi * σ) * (T ^ 2 - mordellC ^ 2) := by
    rw [hx2]
    nlinarith [mul_nonneg hpσ (sub_nonneg.2 hs2)]
  have hnn : 0 ≤ 2 * Real.pi * mordellC := (mul_pos (mul_pos two_pos Real.pi_pos) hc0).le
  have hb : |u * (x - s)| ≤ |u| * (T + mordellC) := by
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left hxs (abs_nonneg u)
  have h3 : -(u * (x - s)) ≤ |u| * (T + mordellC) := (neg_le_abs _).trans hb
  have h4 := mul_le_mul_of_nonneg_left h3 hnn
  nlinarith [h1, h4]

theorem sinh_le_norm_cosh_side {x s T : ℝ} (hc : mordellC < T) (hx : |x| = T)
    (hs0 : 0 ≤ s) (hs1 : s ≤ mordellC) :
    Real.sinh (Real.pi * mordellC * (T - mordellC)) ≤
      ‖Complex.cosh ((Real.pi : ℂ) * mordellTheta * ((x : ℂ) + (s : ℂ) * Complex.I))‖ := by
  have h := norm_cosh_ge_abs_sinh_re
    ((Real.pi : ℂ) * mordellTheta * ((x : ℂ) + (s : ℂ) * Complex.I))
  rw [re_pi_theta_mul] at h
  refine le_trans ?_ h
  apply sinh_le_abs_sinh
  have hpc : 0 < Real.pi * mordellC := mul_pos Real.pi_pos mordellC_pos
  have hxs : T - mordellC ≤ |x - s| := by
    have h1 : |x| ≤ |x - s| + |s| := by
      calc |x| = |(x - s) + s| := by rw [sub_add_cancel]
        _ ≤ |x - s| + |s| := abs_add_le _ _
    rw [abs_of_nonneg hs0] at h1
    linarith [hx]
  rw [abs_mul, abs_of_pos hpc]
  exact mul_le_mul_of_nonneg_left hxs hpc.le

theorem mordellY0_re : mordellY0.re = mordellC / 2 := by
  unfold mordellY0
  simp [mordellTheta_re]

theorem mordellY0_im : mordellY0.im = mordellC / 2 := by
  unfold mordellY0
  simp [mordellTheta_im]

theorem norm_mordellHt_le (σ u : ℝ) (hσ : 0 ≤ σ) {x s T : ℝ} (hc : mordellC < T)
    (hx : |x| = T) (hs0 : 0 ≤ s) (hs1 : s ≤ mordellC) :
    ‖mordellHt σ u ((x : ℂ) + (s : ℂ) * Complex.I)‖ ≤ mordellVB σ u T := by
  have hc0 := mordellC_pos
  have hne : ((x : ℂ) + (s : ℂ) * Complex.I) ≠ mordellY0 := by
    intro h
    have h1 := congrArg Complex.re h
    have h2 : ((x : ℂ) + (s : ℂ) * Complex.I).re = x := by simp
    rw [h2, mordellY0_re] at h1
    have h3 : |x| = mordellC / 2 := by
      rw [h1]
      exact abs_of_pos (by linarith)
    linarith
  rw [mordellHt_eq σ u _ hne, norm_div]
  have hpos : 0 < Real.pi * mordellC * (T - mordellC) :=
    mul_pos (mul_pos Real.pi_pos hc0) (sub_pos.2 hc)
  have hsinh : 0 < Real.sinh (Real.pi * mordellC * (T - mordellC)) := Real.sinh_pos_iff.2 hpos
  have hcosh := sinh_le_norm_cosh_side hc hx hs0 hs1
  have hN := norm_mordellN_le σ u hσ hc hx hs0 hs1
  have hnum : ‖mordellN σ u ((x : ℂ) + (s : ℂ) * Complex.I) - mordellN σ u mordellY0‖ ≤
      Real.exp (-(Real.pi * σ) * (T ^ 2 - mordellC ^ 2) +
        2 * Real.pi * |u| * mordellC * (T + mordellC)) + ‖mordellN σ u mordellY0‖ :=
    (norm_sub_le _ _).trans (by linarith)
  unfold mordellVB
  exact div_le_div₀ (by positivity) hnum hsinh hcosh

theorem tendsto_mordellVB (σ u : ℝ) (hσ : 0 < σ) :
    Tendsto (mordellVB σ u) atTop (𝓝 0) := by
  have hc0 := mordellC_pos
  have hexp : Tendsto (fun T : ℝ => Real.exp (-(Real.pi * σ) * (T ^ 2 - mordellC ^ 2) +
      2 * Real.pi * |u| * mordellC * (T + mordellC))) atTop (𝓝 0) := by
    refine Real.tendsto_exp_atBot.comp ?_
    have hfun : (fun T : ℝ => -(Real.pi * σ) * (T ^ 2 - mordellC ^ 2) +
        2 * Real.pi * |u| * mordellC * (T + mordellC)) =
        fun T : ℝ => T * (-(Real.pi * σ) * T + 2 * Real.pi * |u| * mordellC) +
          (Real.pi * σ * mordellC ^ 2 + 2 * Real.pi * |u| * mordellC ^ 2) := by
      funext T
      ring
    have hlin : Tendsto (fun T : ℝ => -(Real.pi * σ) * T + 2 * Real.pi * |u| * mordellC)
        atTop atBot :=
      tendsto_atBot_add_const_right _ _
        (tendsto_id.const_mul_atTop_of_neg (neg_lt_zero.2 (mul_pos Real.pi_pos hσ)))
    have hprod : Tendsto (fun T : ℝ =>
        T * (-(Real.pi * σ) * T + 2 * Real.pi * |u| * mordellC)) atTop atBot :=
      (Tendsto.atTop_mul_atBot₀ tendsto_id hlin).congr (fun T => rfl)
    exact (tendsto_atBot_add_const_right _ _ hprod).congr (fun T => (congrFun hfun T).symm)
  have h1 : Tendsto (fun T : ℝ => T - mordellC) atTop atTop :=
    (tendsto_atTop_add_const_right atTop (-mordellC) tendsto_id).congr
      (fun T => by simp [sub_eq_add_neg])
  have harg : Tendsto (fun T : ℝ => Real.pi * mordellC * (T - mordellC)) atTop atTop :=
    Tendsto.const_mul_atTop (mul_pos Real.pi_pos hc0) h1
  have hsT : Tendsto (fun T : ℝ => Real.sinh (Real.pi * mordellC * (T - mordellC)))
      atTop atTop := by
    refine tendsto_atTop_mono' atTop ?_ harg
    filter_upwards [eventually_ge_atTop mordellC] with T hT
    exact Real.self_le_sinh_iff.2
      (mul_nonneg (mul_pos Real.pi_pos hc0).le (sub_nonneg.2 hT))
  have hinv : Tendsto (fun T : ℝ => (Real.sinh (Real.pi * mordellC * (T - mordellC)))⁻¹)
      atTop (𝓝 0) := tendsto_inv_atTop_zero.comp hsT
  have hmain := (hexp.add_const ‖mordellN σ u mordellY0‖).mul hinv
  rw [show (0 + ‖mordellN σ u mordellY0‖) * 0 = 0 by ring] at hmain
  refine hmain.congr (fun T => ?_)
  simp only [mordellVB, div_eq_mul_inv]

theorem norm_vertical_le (σ u : ℝ) (hσ : 0 ≤ σ) {x T : ℝ} (hT : mordellC < T) (hx : |x| = T) :
    ‖∫ y : ℝ in (0 : ℝ)..mordellC, mordellHt σ u ((x : ℂ) + (y : ℂ) * Complex.I)‖ ≤
      mordellC * mordellVB σ u T := by
  have h := intervalIntegral.norm_integral_le_of_norm_le_const (a := (0 : ℝ)) (b := mordellC)
    (f := fun y : ℝ => mordellHt σ u ((x : ℂ) + (y : ℂ) * Complex.I))
    (C := mordellVB σ u T)
    (fun y hy => by
      rw [Set.uIoc_of_le mordellC_pos.le] at hy
      exact norm_mordellHt_le σ u hσ hT hx hy.1.le hy.2)
  rw [sub_zero, abs_of_pos mordellC_pos] at h
  linarith

/-! ### Splitting off the pole, integrability -/

theorem ofReal_ne_mordellY0 (x : ℝ) : (x : ℂ) ≠ mordellY0 := by
  intro h
  have h1 := congrArg Complex.im h
  rw [Complex.ofReal_im, mordellY0_im] at h1
  have := mordellC_pos
  linarith

theorem ofReal_add_theta_ne_mordellY0 (t : ℝ) : (t : ℂ) + mordellTheta ≠ mordellY0 := by
  intro h
  have h1 := congrArg Complex.im h
  rw [Complex.add_im, Complex.ofReal_im, mordellTheta_im, mordellY0_im] at h1
  have := mordellC_pos
  linarith

theorem mordellHt_split (σ u : ℝ) (y : ℂ) (hy : y ≠ mordellY0) :
    mordellHt σ u y = mordellF σ u y -
      mordellN σ u mordellY0 * (Complex.cosh ((Real.pi : ℂ) * mordellTheta * y))⁻¹ := by
  rw [mordellHt_eq σ u y hy, mordellF_eq_N_div]
  ring

theorem mordellF_ofReal (σ u x : ℝ) :
    mordellF σ u (x : ℂ) =
      mordellNum σ u x / Complex.cosh ((Real.pi : ℂ) * mordellTheta * (x : ℂ)) := by
  unfold mordellF mordellNum
  congr 2
  push_cast
  ring

theorem integrable_mordellF_real (σ u : ℝ) (hσ : 0 < σ) :
    MeasureTheory.Integrable (fun x : ℝ => mordellF σ u (x : ℂ)) := by
  refine (integrable_mordell_integrand σ u hσ).congr
    (Filter.Eventually.of_forall (fun x => ?_))
  exact (mordellF_ofReal σ u x).symm

theorem integrable_mordellHt_real (σ u : ℝ) (hσ : 0 < σ) :
    MeasureTheory.Integrable (fun x : ℝ => mordellHt σ u (x : ℂ)) := by
  have h1 := integrable_mordellF_real σ u hσ
  have h2 := integrable_sech_real.const_mul (mordellN σ u mordellY0)
  refine (h1.sub h2).congr (Filter.Eventually.of_forall (fun x => ?_))
  show mordellF σ u (x : ℂ) -
      mordellN σ u mordellY0 * (Complex.cosh ((Real.pi : ℂ) * mordellTheta * (x : ℂ)))⁻¹ =
    mordellHt σ u (x : ℂ)
  exact (mordellHt_split σ u _ (ofReal_ne_mordellY0 x)).symm

theorem integrable_mordellHt_shift (σ u : ℝ) (hσ : 0 < σ) :
    MeasureTheory.Integrable (fun t : ℝ => mordellHt σ u ((t : ℂ) + mordellTheta)) := by
  have h1 : MeasureTheory.Integrable (fun t : ℝ => mordellF σ u ((t : ℂ) + mordellTheta)) := by
    have := (integrable_mordellF_real σ (u + σ) hσ).const_mul
      (-(Complex.exp (-(Complex.I * Real.pi * ((σ + 2 * u : ℝ) : ℂ)))))
    refine this.congr (Filter.Eventually.of_forall (fun t => ?_))
    exact (mordellF_shift σ u (t : ℂ)).symm
  have h2 : MeasureTheory.Integrable (fun t : ℝ => mordellN σ u mordellY0 *
      (Complex.cosh ((Real.pi : ℂ) * mordellTheta * ((t : ℂ) + mordellTheta)))⁻¹) := by
    have := integrable_sech_real.const_mul (-(mordellN σ u mordellY0))
    refine this.congr (Filter.Eventually.of_forall (fun t => ?_))
    show -(mordellN σ u mordellY0) *
        (Complex.cosh ((Real.pi : ℂ) * mordellTheta * (t : ℂ)))⁻¹ =
      mordellN σ u mordellY0 *
        (Complex.cosh ((Real.pi : ℂ) * mordellTheta * ((t : ℂ) + mordellTheta)))⁻¹
    rw [cosh_theta_shift, inv_neg]
    ring
  refine (h1.sub h2).congr (Filter.Eventually.of_forall (fun t => ?_))
  show mordellF σ u ((t : ℂ) + mordellTheta) - mordellN σ u mordellY0 *
      (Complex.cosh ((Real.pi : ℂ) * mordellTheta * ((t : ℂ) + mordellTheta)))⁻¹ =
    mordellHt σ u ((t : ℂ) + mordellTheta)
  exact (mordellHt_split σ u _ (ofReal_add_theta_ne_mordellY0 t)).symm

theorem mordellHt_top_eq (σ u x : ℝ) :
    mordellHt σ u ((x : ℂ) + (mordellC : ℂ) * Complex.I) =
      mordellHt σ u (((x - mordellC : ℝ) : ℂ) + mordellTheta) := by
  congr 1
  rw [mordellTheta_eq_C]
  push_cast
  ring

theorem integrable_mordellHt_top (σ u : ℝ) (hσ : 0 < σ) :
    MeasureTheory.Integrable
      (fun x : ℝ => mordellHt σ u ((x : ℂ) + (mordellC : ℂ) * Complex.I)) := by
  have := (integrable_mordellHt_shift σ u hσ).comp_sub_right mordellC
  refine this.congr (Filter.Eventually.of_forall (fun x => ?_))
  exact (mordellHt_top_eq σ u x).symm

/-! ### The rectangle limit -/

theorem mordellHt_rect (σ u T : ℝ) :
    (∫ x : ℝ in (-T)..T, mordellHt σ u (x : ℂ)) -
      (∫ x : ℝ in (-T)..T, mordellHt σ u ((x : ℂ) + (mordellC : ℂ) * Complex.I)) +
      Complex.I • (∫ y : ℝ in (0 : ℝ)..mordellC, mordellHt σ u ((T : ℂ) + (y : ℂ) * Complex.I)) -
      Complex.I • (∫ y : ℝ in (0 : ℝ)..mordellC,
        mordellHt σ u (((-T : ℝ) : ℂ) + (y : ℂ) * Complex.I)) = 0 := by
  have h := Complex.integral_boundary_rect_eq_zero_of_differentiableOn (mordellHt σ u)
    ((-T : ℝ) : ℂ) ((T : ℂ) + (mordellC : ℂ) * Complex.I) (differentiableOn_mordellHt σ u T)
  have e1 : (((-T : ℝ) : ℂ)).re = -T := Complex.ofReal_re _
  have e2 : (((-T : ℝ) : ℂ)).im = 0 := Complex.ofReal_im _
  have e3 : ((T : ℂ) + (mordellC : ℂ) * Complex.I).re = T := by simp
  have e4 : ((T : ℂ) + (mordellC : ℂ) * Complex.I).im = mordellC := by simp
  rw [e1, e2, e3, e4] at h
  simp only [Complex.ofReal_zero, zero_mul, add_zero] at h
  exact h

theorem mordellHt_line_eq (σ u : ℝ) (hσ : 0 < σ) :
    (∫ x : ℝ, mordellHt σ u (x : ℂ)) =
      ∫ x : ℝ, mordellHt σ u ((x : ℂ) + (mordellC : ℂ) * Complex.I) := by
  have hf0 := integrable_mordellHt_real σ u hσ
  have hf1 := integrable_mordellHt_top σ u hσ
  have hA : Tendsto (fun T : ℝ => ∫ x : ℝ in (-T)..T, mordellHt σ u (x : ℂ)) atTop
      (𝓝 (∫ x : ℝ, mordellHt σ u (x : ℂ))) :=
    MeasureTheory.intervalIntegral_tendsto_integral hf0 tendsto_neg_atTop_atBot tendsto_id
  have hB : Tendsto (fun T : ℝ => ∫ x : ℝ in (-T)..T,
      mordellHt σ u ((x : ℂ) + (mordellC : ℂ) * Complex.I)) atTop
      (𝓝 (∫ x : ℝ, mordellHt σ u ((x : ℂ) + (mordellC : ℂ) * Complex.I))) :=
    MeasureTheory.intervalIntegral_tendsto_integral hf1 tendsto_neg_atTop_atBot tendsto_id
  have hvb0 : Tendsto (fun T : ℝ => mordellC * mordellVB σ u T) atTop (𝓝 0) := by
    have := (tendsto_mordellVB σ u hσ).const_mul mordellC
    rwa [mul_zero] at this
  have hVp : Tendsto (fun T : ℝ => ∫ y : ℝ in (0 : ℝ)..mordellC,
      mordellHt σ u ((T : ℂ) + (y : ℂ) * Complex.I)) atTop (𝓝 0) := by
    refine squeeze_zero_norm' (a := fun T : ℝ => mordellC * mordellVB σ u T) ?_ hvb0
    filter_upwards [eventually_gt_atTop mordellC] with T hT
    exact norm_vertical_le σ u hσ.le hT (abs_of_pos (lt_trans mordellC_pos hT))
  have hVm : Tendsto (fun T : ℝ => ∫ y : ℝ in (0 : ℝ)..mordellC,
      mordellHt σ u (((-T : ℝ) : ℂ) + (y : ℂ) * Complex.I)) atTop (𝓝 0) := by
    refine squeeze_zero_norm' (a := fun T : ℝ => mordellC * mordellVB σ u T) ?_ hvb0
    filter_upwards [eventually_gt_atTop mordellC] with T hT
    exact norm_vertical_le σ u hσ.le hT
      (by rw [abs_neg]; exact abs_of_pos (lt_trans mordellC_pos hT))
  have hlim : Tendsto (fun T : ℝ => (∫ x : ℝ in (-T)..T, mordellHt σ u (x : ℂ)) -
      (∫ x : ℝ in (-T)..T, mordellHt σ u ((x : ℂ) + (mordellC : ℂ) * Complex.I))) atTop
      (𝓝 ((∫ x : ℝ, mordellHt σ u (x : ℂ)) -
        ∫ x : ℝ, mordellHt σ u ((x : ℂ) + (mordellC : ℂ) * Complex.I))) := hA.sub hB
  have hlim2 : Tendsto (fun T : ℝ => (∫ x : ℝ in (-T)..T, mordellHt σ u (x : ℂ)) -
      (∫ x : ℝ in (-T)..T, mordellHt σ u ((x : ℂ) + (mordellC : ℂ) * Complex.I))) atTop
      (𝓝 0) := by
    have hh := (hVm.const_smul Complex.I).sub (hVp.const_smul Complex.I)
    rw [smul_zero, sub_zero] at hh
    refine hh.congr' ?_
    filter_upwards [eventually_gt_atTop mordellC] with T hT
    have := mordellHt_rect σ u T
    simp only [smul_eq_mul] at this ⊢
    linear_combination (-1 : ℂ) * this
  exact sub_eq_zero.1 (tendsto_nhds_unique hlim hlim2)

theorem mordellHt_shift_eq (σ u : ℝ) (hσ : 0 < σ) :
    (∫ x : ℝ, mordellHt σ u (x : ℂ)) =
      ∫ t : ℝ, mordellHt σ u ((t : ℂ) + mordellTheta) := by
  rw [mordellHt_line_eq σ u hσ]
  have h1 : (∫ x : ℝ, mordellHt σ u ((x : ℂ) + (mordellC : ℂ) * Complex.I)) =
      ∫ x : ℝ, mordellHt σ u (((x - mordellC : ℝ) : ℂ) + mordellTheta) :=
    MeasureTheory.integral_congr_ae (Filter.Eventually.of_forall (fun x => mordellHt_top_eq σ u x))
  rw [h1]
  exact MeasureTheory.integral_sub_right_eq_self
    (fun t : ℝ => mordellHt σ u ((t : ℂ) + mordellTheta)) mordellC

/-! ### The residue: `∫ F_u − ∫ F_u(·+θ) = 2 N(y₀) κ` -/

theorem mordell_diff_eq (σ u : ℝ) (hσ : 0 < σ) :
    (∫ y : ℝ, mordellF σ u (y : ℂ)) - (∫ y : ℝ, mordellF σ u ((y : ℂ) + mordellTheta)) =
      2 * mordellN σ u mordellY0 *
        ∫ t : ℝ, (Complex.cosh ((Real.pi : ℂ) * mordellTheta * (t : ℂ)))⁻¹ := by
  have hH0 := integrable_mordellHt_real σ u hσ
  have hH1 := integrable_mordellHt_shift σ u hσ
  have hψ := integrable_sech_real.const_mul (mordellN σ u mordellY0)
  have hF0 : ∀ x : ℝ, mordellF σ u (x : ℂ) = mordellHt σ u (x : ℂ) +
      mordellN σ u mordellY0 * (Complex.cosh ((Real.pi : ℂ) * mordellTheta * (x : ℂ)))⁻¹ := by
    intro x
    rw [mordellHt_split σ u _ (ofReal_ne_mordellY0 x)]
    ring
  have hF1 : ∀ t : ℝ, mordellF σ u ((t : ℂ) + mordellTheta) =
      mordellHt σ u ((t : ℂ) + mordellTheta) -
        mordellN σ u mordellY0 *
          (Complex.cosh ((Real.pi : ℂ) * mordellTheta * (t : ℂ)))⁻¹ := by
    intro t
    rw [mordellHt_split σ u _ (ofReal_add_theta_ne_mordellY0 t), cosh_theta_shift, inv_neg]
    ring
  have hint0 : (∫ y : ℝ, mordellF σ u (y : ℂ)) =
      (∫ x : ℝ, mordellHt σ u (x : ℂ)) + mordellN σ u mordellY0 *
        ∫ t : ℝ, (Complex.cosh ((Real.pi : ℂ) * mordellTheta * (t : ℂ)))⁻¹ := by
    simp_rw [hF0]
    rw [MeasureTheory.integral_add hH0 hψ, MeasureTheory.integral_const_mul]
  have hint1 : (∫ y : ℝ, mordellF σ u ((y : ℂ) + mordellTheta)) =
      (∫ t : ℝ, mordellHt σ u ((t : ℂ) + mordellTheta)) - mordellN σ u mordellY0 *
        ∫ t : ℝ, (Complex.cosh ((Real.pi : ℂ) * mordellTheta * (t : ℂ)))⁻¹ := by
    simp_rw [hF1]
    rw [MeasureTheory.integral_sub hH1 hψ, MeasureTheory.integral_const_mul]
  rw [hint0, hint1, mordellHt_shift_eq σ u hσ]
  ring

/-! ### The constant `κ = θ⁻¹` -/

theorem mordellKappa :
    (∫ t : ℝ, (Complex.cosh ((Real.pi : ℂ) * mordellTheta * (t : ℂ)))⁻¹) = mordellTheta⁻¹ := by
  have hθ := mordellTheta_ne_zero
  have hd := mordell_diff_eq 1 (-1 / 2) one_pos
  have hint : (∫ y : ℝ, mordellF 1 (-1 / 2) ((y : ℂ) + mordellTheta)) =
      -(Complex.exp (-(Complex.I * Real.pi * ((1 + 2 * (-1 / 2) : ℝ) : ℂ)))) *
        ∫ y : ℝ, mordellF 1 (-1 / 2 + 1) (y : ℂ) := by
    simp_rw [mordellF_shift]
    exact MeasureTheory.integral_const_mul _ _
  have hexp0 : Complex.exp (-(Complex.I * Real.pi * ((1 + 2 * (-1 / 2) : ℝ) : ℂ))) = 1 := by
    have h0 : ((1 + 2 * (-1 / 2) : ℝ)) = 0 := by norm_num
    rw [h0]
    simp
  have hD1 : mordellInt 1 (-1 / 2) + mordellInt 1 (-1 / 2 + 1) = 2 * mordellTheta :=
    (mordellInt_add_one 1 (-1 / 2) one_pos).trans (by norm_num [Real.pi_ne_zero])
  rw [mordellInt_eq, mordellInt_eq] at hD1
  have hAC : (∫ y : ℝ, mordellF 1 (-1 / 2) (y : ℂ)) +
      (∫ y : ℝ, mordellF 1 (-1 / 2 + 1) (y : ℂ)) = 2 :=
    mul_left_cancel₀ hθ (by linear_combination hD1)
  have hN0 : mordellN 1 (-1 / 2) mordellY0 = mordellTheta := by
    rw [mordellN_y0]
    unfold mordellTheta
    congr 1
    push_cast
    ring
  rw [hint, hexp0, hN0] at hd
  have h1 : mordellTheta * ∫ t : ℝ,
      (Complex.cosh ((Real.pi : ℂ) * mordellTheta * (t : ℂ)))⁻¹ = 1 := by
    linear_combination (1 / 2 : ℂ) * hAC - (1 / 2 : ℂ) * hd
  exact mul_left_cancel₀ hθ (by rw [h1, mul_inv_cancel₀ hθ])

/-! ### Conclusions -/

/-- The contour-shift input, for every `σ > 0`. -/
theorem mordellShift_of_pos (σ u : ℝ) (hσ : 0 < σ) : MordellShift σ u := by
  unfold MordellShift
  rw [mordell_diff_eq σ u hσ, mordellKappa, mordellN_y0]
  ring

/-- `MordellDiff2` for the conjugated kernel, unconditionally. -/
theorem mordellK_diff2_of_pos (τ : ℝ) (hτ : 0 < τ) : MordellDiff2 (mordellK τ) τ :=
  mordellK_diff2 τ hτ (fun u => mordellShift_of_pos (2 * τ) u (by linarith))

end ThreeTen
end DirichletDivisor
