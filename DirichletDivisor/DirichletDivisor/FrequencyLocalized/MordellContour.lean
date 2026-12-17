module

public import DirichletDivisor.FrequencyLocalized.MordellShift
public import Mathlib.Analysis.Complex.CauchyIntegral
public import Mathlib.Analysis.Complex.RemovableSingularity
public import Mathlib.Analysis.Calculus.DSlope
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Complex
public import Mathlib.Analysis.SpecialFunctions.ImproperIntegrals
public import Mathlib.MeasureTheory.Integral.IntegralEqImproper

@[expose] public section

set_option linter.style.whitespace false

/-!
# `MordellShift`: the residue statement, by a rectangle contour and pole subtraction

`F_u(y) = N(y) ψ(y)`, `N(y) = e^{-πσy²-2πuθy}`, `ψ(y) = 1/cosh(πθy)`, `θ = e^{πi/4} = c + ci`,
`c = √2/2`.  `ψ` has a simple pole at `y₀ = θ/2` inside the strip `0 ≤ Im y ≤ c`, and `ψ(y+θ) = -ψ(y)`.

* `Ht y = (N y - N y₀) / cosh(πθy)` has a removable singularity at `y₀`; we realise this with
  `dslope`, so `Ht` is complex-differentiable on the whole closed rectangle.
* The rectangle theorem plus Gaussian/`sech` decay of the vertical sides gives
  `∫_ℝ Ht = ∫_ℝ Ht(· + θ)`.
* Hence `∫ F_u - ∫ F_u(·+θ) = 2 N(y₀) κ`, where `κ = ∫_ℝ ψ`.
* `κ = θ⁻¹`: apply the step-`1` equation `mordellInt_add_one` at `σ = 1`, `u = -1/2`
  (no contour needed for the constant).
-/

namespace DirichletDivisor
namespace ThreeTen

open Filter Topology

/-! ### Constants -/

noncomputable def mordellC : ℝ := Real.sqrt 2 / 2

theorem mordellC_pos : 0 < mordellC := by
  unfold mordellC
  positivity

theorem mordellC_ge_half : 1 / 2 ≤ mordellC := by
  unfold mordellC
  have h : (1 : ℝ) ≤ Real.sqrt 2 := by
    rw [show (1 : ℝ) = Real.sqrt 1 by simp]
    exact Real.sqrt_le_sqrt (by norm_num)
  linarith

theorem mordellTheta_eq_C :
    mordellTheta = (mordellC : ℂ) + (mordellC : ℂ) * Complex.I := by
  unfold mordellC
  exact mordellTheta_eq

theorem mordellTheta_re : mordellTheta.re = mordellC := by
  rw [mordellTheta_eq_C]
  simp

theorem mordellTheta_im : mordellTheta.im = mordellC := by
  rw [mordellTheta_eq_C]
  simp

theorem mordellTheta_ne_zero : mordellTheta ≠ 0 := Complex.exp_ne_zero _

theorem re_pi_theta_mul (x s : ℝ) :
    ((Real.pi : ℂ) * mordellTheta * ((x : ℂ) + (s : ℂ) * Complex.I)).re =
      Real.pi * mordellC * (x - s) := by
  simp [Complex.mul_re, Complex.mul_im, mordellTheta_re, mordellTheta_im]
  ring

/-! ### Lower bound on `‖cosh‖` -/

theorem norm_cosh_ge_aux (x y : ℝ) :
    |Real.sinh x| ≤ ‖Complex.cosh ((x : ℂ) + (y : ℂ) * Complex.I)‖ := by
  have hc : Complex.cosh ((x : ℂ) + (y : ℂ) * Complex.I) =
      ((Real.cosh x * Real.cos y : ℝ) : ℂ) + ((Real.sinh x * Real.sin y : ℝ) : ℂ) * Complex.I := by
    rw [Complex.cosh_add, Complex.cosh_mul_I, Complex.sinh_mul_I, ← Complex.ofReal_cosh,
      ← Complex.ofReal_sinh, ← Complex.ofReal_cos, ← Complex.ofReal_sin]
    push_cast
    ring
  rw [hc, Complex.norm_add_mul_I]
  apply Real.abs_le_sqrt
  have e : (Real.cosh x * Real.cos y) ^ 2 + (Real.sinh x * Real.sin y) ^ 2 =
      Real.sinh x ^ 2 + Real.cos y ^ 2 := by
    linear_combination (Real.cos y ^ 2) * Real.cosh_sq x +
      (Real.sinh x ^ 2) * Real.sin_sq_add_cos_sq y
  rw [e]
  exact le_add_of_nonneg_right (sq_nonneg _)

theorem norm_cosh_ge_abs_sinh_re (z : ℂ) : |Real.sinh z.re| ≤ ‖Complex.cosh z‖ := by
  have h := norm_cosh_ge_aux z.re z.im
  rwa [Complex.re_add_im] at h

/-- `|sinh a| ≥ sinh r` whenever `|a| ≥ r ≥ 0`. -/
theorem sinh_le_abs_sinh {a r : ℝ} (hr : r ≤ |a|) : Real.sinh r ≤ |Real.sinh a| := by
  rw [Real.abs_sinh]
  exact Real.sinh_le_sinh.2 hr

/-! ### `sech` on the real line -/

theorem norm_cosh_real_ge_half (t : ℝ) :
    Real.cosh (Real.pi * mordellC * t) / 2 ≤
      ‖Complex.cosh ((Real.pi : ℂ) * mordellTheta * (t : ℂ))‖ := by
  set m := ‖Complex.cosh ((Real.pi : ℂ) * mordellTheta * (t : ℂ))‖ with hm
  have h1 : 1 ≤ m := one_le_norm_cosh_mordell t
  have hre : ((Real.pi : ℂ) * mordellTheta * (t : ℂ)).re = Real.pi * mordellC * t := by
    have := re_pi_theta_mul t 0
    simpa using this
  have h2 : |Real.sinh (Real.pi * mordellC * t)| ≤ m := by
    have := norm_cosh_ge_abs_sinh_re ((Real.pi : ℂ) * mordellTheta * (t : ℂ))
    rwa [hre] at this
  have hm0 : 0 ≤ m := by linarith
  have h3 : Real.sinh (Real.pi * mordellC * t) ^ 2 ≤ m ^ 2 :=
    sq_le_sq.2 (by rw [abs_of_nonneg hm0]; exact h2)
  have h4 : Real.cosh (Real.pi * mordellC * t) ^ 2 ≤ (2 * m) ^ 2 := by
    rw [Real.cosh_sq]
    nlinarith
  have h5 : Real.cosh (Real.pi * mordellC * t) ≤ 2 * m := by
    by_contra hcon
    push Not at hcon
    nlinarith [Real.cosh_pos (Real.pi * mordellC * t)]
  linarith

theorem norm_sech_real_le (t : ℝ) :
    ‖(Complex.cosh ((Real.pi : ℂ) * mordellTheta * (t : ℂ)))⁻¹‖ ≤ 8 / (1 + t ^ 2) := by
  set m := ‖Complex.cosh ((Real.pi : ℂ) * mordellTheta * (t : ℂ))‖ with hm
  have h1 : 1 ≤ m := one_le_norm_cosh_mordell t
  have hh := norm_cosh_real_ge_half t
  set a := Real.pi * mordellC * t with ha
  have hexp : Real.exp |a| ≤ 2 * Real.cosh a := by
    rw [Real.cosh_eq]
    rcases abs_cases a with ⟨h, _⟩ | ⟨h, _⟩
    · rw [h]
      have := Real.exp_pos (-a)
      linarith
    · rw [h]
      have := Real.exp_pos a
      linarith
  have hq := Real.quadratic_le_exp_of_nonneg (abs_nonneg a)
  have hpc : 1 ≤ Real.pi * mordellC := by
    have := mordellC_ge_half
    nlinarith [Real.pi_gt_three]
  have hp2 : 1 ≤ (Real.pi * mordellC) ^ 2 := by nlinarith
  have ha2 : t ^ 2 ≤ a ^ 2 := by
    rw [ha, mul_pow]
    calc t ^ 2 = 1 * t ^ 2 := by ring
      _ ≤ (Real.pi * mordellC) ^ 2 * t ^ 2 := mul_le_mul_of_nonneg_right hp2 (sq_nonneg t)
  have hsq : |a| ^ 2 = a ^ 2 := sq_abs a
  have h8 : 1 + t ^ 2 ≤ 8 * m := by
    nlinarith [abs_nonneg a]
  rw [norm_inv]
  rw [← hm]
  have hmpos : 0 < m := by linarith
  rw [inv_eq_one_div, div_le_div_iff₀ hmpos (by positivity)]
  linarith

theorem integrable_sech_real :
    MeasureTheory.Integrable
      (fun t : ℝ => (Complex.cosh ((Real.pi : ℂ) * mordellTheta * (t : ℂ)))⁻¹) := by
  have hcont : Continuous
      (fun t : ℝ => (Complex.cosh ((Real.pi : ℂ) * mordellTheta * (t : ℂ)))⁻¹) := by
    apply Continuous.inv₀
    · exact Complex.continuous_cosh.comp (by fun_prop)
    · intro y
      exact cosh_mordell_ne_zero y
  refine MeasureTheory.Integrable.mono' (g := fun t : ℝ => 8 * (1 + t ^ 2)⁻¹)
    (integrable_inv_one_add_sq.const_mul 8) hcont.aestronglyMeasurable ?_
  refine Filter.Eventually.of_forall (fun t => ?_)
  have := norm_sech_real_le t
  calc _ ≤ 8 / (1 + t ^ 2) := this
    _ = 8 * (1 + t ^ 2)⁻¹ := by rw [div_eq_mul_inv]

/-! ### `cosh` shift by `θ`, and the pole at `θ/2` -/

theorem cosh_theta_shift (y : ℂ) :
    Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y + mordellTheta)) =
      -Complex.cosh ((Real.pi : ℂ) * mordellTheta * y) := by
  have hsq := mordellTheta_sq
  have hcz : (Real.pi : ℂ) * mordellTheta * (y + mordellTheta) =
      (Real.pi : ℂ) * mordellTheta * y + (Real.pi : ℂ) * Complex.I := by
    linear_combination (Real.pi : ℂ) * hsq
  rw [hcz, Complex.cosh_add, Complex.cosh_mul_I, Complex.sinh_mul_I, Complex.cos_pi,
    Complex.sin_pi]
  ring

noncomputable def mordellY0 : ℂ := mordellTheta / 2

/-- The exponent `-πσy² - 2πuθy` and its exponential. -/
noncomputable def mordellN (σ u : ℝ) (y : ℂ) : ℂ :=
  Complex.exp (-((Real.pi : ℂ) * (σ : ℂ)) * y ^ 2 -
    2 * (Real.pi : ℂ) * (u : ℂ) * mordellTheta * y)

theorem mordellF_eq_N_div (σ u : ℝ) (y : ℂ) :
    mordellF σ u y = mordellN σ u y / Complex.cosh ((Real.pi : ℂ) * mordellTheta * y) := rfl

theorem mordellN_y0 (σ u : ℝ) :
    mordellN σ u mordellY0 = Complex.exp (-(Complex.I * Real.pi * ((u + σ / 4 : ℝ) : ℂ))) := by
  have hsq := mordellTheta_sq
  unfold mordellN mordellY0
  congr 1
  push_cast
  linear_combination (-((Real.pi : ℂ) * (σ : ℂ) / 4 + (Real.pi : ℂ) * (u : ℂ))) * hsq

noncomputable def mordellS (w : ℂ) : ℂ := Complex.sinh ((Real.pi : ℂ) * mordellTheta * w)

noncomputable def mordellSig : ℂ → ℂ := dslope mordellS 0

theorem differentiable_dslope' {f : ℂ → ℂ} (hf : Differentiable ℂ f) (c : ℂ) :
    Differentiable ℂ (dslope f c) := fun x =>
  ((Complex.differentiableOn_dslope (s := Set.univ) Filter.univ_mem).2 hf.differentiableOn x
    (Set.mem_univ x)).differentiableAt Filter.univ_mem

theorem differentiable_mordellS : Differentiable ℂ mordellS := by
  unfold mordellS
  fun_prop

theorem differentiable_mordellSig : Differentiable ℂ mordellSig :=
  differentiable_dslope' differentiable_mordellS 0

theorem mordellSig_mul (w : ℂ) : w * mordellSig w = mordellS w := by
  have h := sub_smul_dslope mordellS 0 w
  have h0 : mordellS 0 = 0 := by simp [mordellS]
  simpa [mordellSig, h0] using h

theorem mordellSig_zero : mordellSig 0 = (Real.pi : ℂ) * mordellTheta := by
  unfold mordellSig
  rw [dslope_same]
  have hd : HasDerivAt mordellS (Complex.cosh ((Real.pi : ℂ) * mordellTheta * 0) *
      ((Real.pi : ℂ) * mordellTheta)) 0 := by
    have h1 : HasDerivAt (fun w : ℂ => (Real.pi : ℂ) * mordellTheta * w)
        ((Real.pi : ℂ) * mordellTheta) 0 := by
      simpa using (hasDerivAt_id (0 : ℂ)).const_mul ((Real.pi : ℂ) * mordellTheta)
    exact (Complex.hasDerivAt_sinh _).comp 0 h1
  rw [hd.deriv]
  simp

theorem cosh_factor (y : ℂ) :
    Complex.cosh ((Real.pi : ℂ) * mordellTheta * y) =
      Complex.I * ((y - mordellY0) * mordellSig (y - mordellY0)) := by
  have hsq := mordellTheta_sq
  have hcz : (Real.pi : ℂ) * mordellTheta * y =
      (Real.pi : ℂ) * mordellTheta * (y - mordellY0) + ((Real.pi : ℂ) / 2) * Complex.I := by
    unfold mordellY0
    linear_combination ((Real.pi : ℂ) / 2) * hsq
  rw [hcz, Complex.cosh_add, Complex.cosh_mul_I, Complex.sinh_mul_I, Complex.cos_pi_div_two,
    Complex.sin_pi_div_two, mordellSig_mul]
  unfold mordellS
  ring

/-- The only zero of `cosh(πθ·)` in the strip `0 ≤ Im ≤ c` is `θ/2`. -/
theorem cosh_zero_in_strip (y : ℂ) (h0 : 0 ≤ y.im) (h1 : y.im ≤ mordellC)
    (hz : Complex.cosh ((Real.pi : ℂ) * mordellTheta * y) = 0) : y = mordellY0 := by
  have hsq := mordellTheta_sq
  have hcos : Complex.cos (((Real.pi : ℂ) * mordellTheta * y) * Complex.I) = 0 := by
    rw [Complex.cos_mul_I]
    exact hz
  obtain ⟨k, hk⟩ := Complex.cos_eq_zero_iff.1 hcos
  have hyk : y = -(((2 * (k : ℂ) + 1) / 2)) * mordellTheta := by
    have hne : mordellTheta * Complex.I * (Real.pi : ℂ) ≠ 0 := by
      refine mul_ne_zero (mul_ne_zero mordellTheta_ne_zero Complex.I_ne_zero) ?_
      exact_mod_cast Real.pi_ne_zero
    apply mul_right_cancel₀ hne
    linear_combination hk + ((2 * (k : ℂ) + 1) * (Real.pi : ℂ) * Complex.I / 2) * hsq +
      ((2 * (k : ℂ) + 1) * (Real.pi : ℂ) / 2) * Complex.I_sq
  have him : y.im = -((2 * (k : ℝ) + 1) / 2) * mordellC := by
    rw [hyk]
    have : (-(((2 * (k : ℂ) + 1) / 2)) * mordellTheta) =
        ((-((2 * (k : ℝ) + 1) / 2) : ℝ) : ℂ) * mordellTheta := by
      push_cast
      ring
    rw [this, Complex.im_ofReal_mul, mordellTheta_im]
  have hc := mordellC_pos
  have hk1 : (2 * (k : ℝ) + 1) ≤ 0 := by
    by_contra hcon
    push Not at hcon
    rw [him] at h0
    nlinarith
  have hk2 : -2 ≤ (2 * (k : ℝ) + 1) := by
    by_contra hcon
    push Not at hcon
    rw [him] at h1
    nlinarith
  have hk1' : 2 * k + 1 ≤ 0 := by exact_mod_cast hk1
  have hk2' : -2 ≤ 2 * k + 1 := by exact_mod_cast hk2
  have hkk : k = -1 := by omega
  rw [hyk, hkk]
  unfold mordellY0
  push_cast
  ring

/-! ### The pole-subtracted function -/

noncomputable def mordellHt (σ u : ℝ) (y : ℂ) : ℂ :=
  dslope (mordellN σ u) mordellY0 y / (Complex.I * mordellSig (y - mordellY0))

theorem differentiable_mordellN (σ u : ℝ) : Differentiable ℂ (mordellN σ u) := by
  unfold mordellN
  fun_prop

theorem mordellHt_eq (σ u : ℝ) (y : ℂ) (hy : y ≠ mordellY0) :
    mordellHt σ u y =
      (mordellN σ u y - mordellN σ u mordellY0) /
        Complex.cosh ((Real.pi : ℂ) * mordellTheta * y) := by
  unfold mordellHt
  rw [dslope_of_ne _ hy, slope_def_field, cosh_factor, div_div]
  congr 1
  ring

theorem sig_ne_zero_of_rect (y : ℂ) (h0 : 0 ≤ y.im) (h1 : y.im ≤ mordellC) :
    mordellSig (y - mordellY0) ≠ 0 := by
  by_cases hy : y = mordellY0
  · rw [hy, sub_self, mordellSig_zero]
    refine mul_ne_zero ?_ mordellTheta_ne_zero
    exact_mod_cast Real.pi_ne_zero
  · intro hs
    apply hy
    apply cosh_zero_in_strip y h0 h1
    rw [cosh_factor, hs]
    ring

theorem differentiableOn_mordellHt (σ u : ℝ) (T : ℝ) :
    DifferentiableOn ℂ (mordellHt σ u)
      (Set.uIcc (((-T : ℝ) : ℂ)).re (((T : ℝ) + (mordellC : ℂ) * Complex.I)).re ×ℂ
        Set.uIcc (((-T : ℝ) : ℂ)).im (((T : ℝ) + (mordellC : ℂ) * Complex.I)).im) := by
  intro y hy
  rw [Complex.mem_reProdIm] at hy
  obtain ⟨-, hyim⟩ := hy
  have hcpos := mordellC_pos
  have hyim' : y.im ∈ Set.uIcc (0 : ℝ) mordellC := by simpa using hyim
  rw [Set.uIcc_of_le hcpos.le] at hyim'
  have hA : Differentiable ℂ (dslope (mordellN σ u) mordellY0) :=
    differentiable_dslope' (differentiable_mordellN σ u) _
  have hB : DifferentiableAt ℂ (fun y => Complex.I * mordellSig (y - mordellY0)) y := by
    have := (differentiable_mordellSig.differentiableAt (x := y - mordellY0)).comp y
      ((differentiableAt_id).sub_const mordellY0)
    exact this.const_mul _
  refine (DifferentiableAt.div (hA y) hB ?_).differentiableWithinAt
  exact mul_ne_zero Complex.I_ne_zero (sig_ne_zero_of_rect y hyim'.1 hyim'.2)

end ThreeTen
end DirichletDivisor
