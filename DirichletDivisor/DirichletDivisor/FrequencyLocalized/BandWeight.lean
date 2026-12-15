module

public import DirichletDivisor.FrequencyLocalized.BandKernel
public import DirichletDivisor.FrequencyLocalized.BandPoisson
public import DirichletDivisor.FrequencyLocalized.BandPartition
public import Mathlib.MeasureTheory.Integral.Prod

@[expose] public section

set_option linter.style.whitespace false

open MeasureTheory

namespace DirichletDivisor
namespace ThreeTen

/-! # Scaled weights and Poisson identities for smooth frequency bands

The original raw-η weight is retained as a one-band kernel prototype. The active high-frequency
weight is built from highThetaBand, whose dyadic dilates telescope exactly. -/

theorem eta_contDiff : ContDiff ℝ 2 eta := by
  have h0 : ContDiff ℝ 2 expNegInvGlue := by
    first
      | exact expNegInvGlue.contDiff
      | exact (expNegInvGlue.contDiff (n := (2 : ℕ∞)))
      | exact_mod_cast (expNegInvGlue.contDiff (n := (2 : ℕ∞)))
  have h1 : ContDiff ℝ 2 bump := by
    unfold bump
    exact h0.comp (contDiff_const.sub (contDiff_id.pow 2))
  unfold eta
  exact h1.div_const _

/-- The scaled weight. -/
noncomputable def bandWeight (T t : ℝ) : ℝ :=
  eta ((t / T - 4 / 3) * (3 / 2)) * t ^ (-2 : ℝ)


/-! ## Smoothness of the active integrated cutoff

The cutoff is an integral with a moving lower endpoint. Its derivative is an affine rescaling
of eta, so the existing C² regularity of eta supplies the C² regularity needed by
poisson_band_identity.
-/

theorem thetaCut_hasDerivAt (v : ℝ) :
    HasDerivAt thetaCut (-2 * eta (2 * v - 3)) v := by
  let F : ℝ → ℝ := fun u => ∫ t in u..(1 : ℝ), eta t
  have hF : HasDerivAt F (-eta (2 * v - 3)) (2 * v - 3) := by
    dsimp [F]
    exact intervalIntegral.integral_hasDerivAt_left
      (eta_continuous.intervalIntegrable _ _)
      (eta_continuous.stronglyMeasurableAtFilter _ _)
      eta_continuous.continuousAt
  have hg : HasDerivAt (fun x : ℝ => 2 * x - 3) 2 v := by
    simpa using ((hasDerivAt_id v).const_mul (2 : ℝ)).sub_const (3 : ℝ)
  have hcomp := hF.comp v hg
  have hfun : thetaCut = F ∘ (fun x : ℝ => 2 * x - 3) := by
    funext x
    rfl
  have hcomp' : HasDerivAt thetaCut ((-eta (2 * v - 3)) * 2) v := by
    rw [hfun]
    exact hcomp
  have hval : (-2 * eta (2 * v - 3)) = (-eta (2 * v - 3)) * 2 := by ring
  rw [hval]
  exact hcomp'

theorem thetaCut_contDiff : ContDiff ℝ 2 thetaCut := by
  change ContDiff ℝ (1 + 1) thetaCut
  rw [contDiff_succ_iff_deriv]
  refine ⟨?_, by simp, ?_⟩
  · intro x
    exact (thetaCut_hasDerivAt x).differentiableAt
  · have hderiv : deriv thetaCut = fun x => -2 * eta (2 * x - 3) := by
      funext x
      exact (thetaCut_hasDerivAt x).deriv
    rw [hderiv]
    have heta : ContDiff ℝ 1 eta :=
      eta_contDiff.of_le (by first | norm_num | exact_mod_cast Nat.one_le_two)
    exact contDiff_const.mul (heta.comp (by fun_prop))

theorem highThetaCut_contDiff : ContDiff ℝ 2 highThetaCut := by
  unfold highThetaCut
  exact thetaCut_contDiff.comp (by fun_prop)

theorem highThetaBand_contDiff : ContDiff ℝ 2 highThetaBand := by
  unfold highThetaBand
  exact (highThetaCut_contDiff.comp (by fun_prop)).sub
    (highThetaCut_contDiff.comp (by fun_prop))

/-- Derivative of the rescaled smooth step Theta(v) = thetaCut(3v - 1). -/
theorem highThetaCut_hasDerivAt (v : ℝ) :
    HasDerivAt highThetaCut (-6 * eta (6 * v - 5)) v := by
  have hg : HasDerivAt (fun x : ℝ => 3 * x - 1) 3 v := by
    simpa using ((hasDerivAt_id v).const_mul (3 : ℝ)).sub_const (1 : ℝ)
  have hcomp := (thetaCut_hasDerivAt (3 * v - 1)).comp v hg
  have hfun : highThetaCut = thetaCut ∘ (fun x : ℝ => 3 * x - 1) := by
    funext x
    rfl
  have hcomp' : HasDerivAt highThetaCut
      ((-2 * eta (2 * (3 * v - 1) - 3)) * 3) v := by
    rw [hfun]
    exact hcomp
  have harg : 2 * (3 * v - 1) - 3 = 6 * v - 5 := by ring
  have hval : (-6 * eta (6 * v - 5)) =
      (-2 * eta (2 * (3 * v - 1) - 3)) * 3 := by
    rw [harg]
    ring
  rw [hval]
  exact hcomp'

/-- The derivative of the active partition bump is a signed sum of two rescaled copies of eta. -/
theorem highThetaBand_hasDerivAt (v : ℝ) :
    HasDerivAt highThetaBand
      (-3 * eta (3 * v - 5) + 6 * eta (6 * v - 5)) v := by
  have hhalf : HasDerivAt (fun x : ℝ => x / 2) (1 / 2) v := by
    simpa [div_eq_mul_inv, mul_comm] using
      (hasDerivAt_id v).const_mul (1 / 2 : ℝ)
  have hleft := (highThetaCut_hasDerivAt (v / 2)).comp v hhalf
  have hright := highThetaCut_hasDerivAt v
  have hsub : HasDerivAt highThetaBand
      ((-6 * eta (6 * (v / 2) - 5) * (1 / 2)) -
        (-6 * eta (6 * v - 5))) v := by
    change HasDerivAt
      ((highThetaCut ∘ (fun x : ℝ => x / 2)) - highThetaCut)
      _ _
    exact hleft.sub hright
  have harg : 6 * (v / 2) - 5 = 3 * v - 5 := by ring
  have hcoeff :
      (-6 * eta (6 * (v / 2) - 5) * (1 / 2)) -
          (-6 * eta (6 * v - 5)) =
        -3 * eta (3 * v - 5) + 6 * eta (6 * v - 5) := by
    rw [harg]
    ring
  rw [hcoeff] at hsub
  exact hsub

/-- Pointwise derivative formula for the active Gevrey band. -/
theorem deriv_highThetaBand (v : ℝ) :
    deriv highThetaBand v =
      -3 * eta (3 * v - 5) + 6 * eta (6 * v - 5) :=
  (highThetaBand_hasDerivAt v).deriv

/-- The active band is the integral of eta across the interval between its two
moving cutoff endpoints. -/
theorem highThetaBand_eq_intervalIntegral (v : ℝ) :
    highThetaBand v = ∫ u in (3 * v - 5)..(6 * v - 5), eta u := by
  change highThetaCut (v / 2) - highThetaCut v = _
  unfold highThetaCut thetaCut
  have hleft : 2 * (3 * (v / 2) - 1) - 3 = 3 * v - 5 := by ring
  have hright : 2 * (3 * v - 1) - 3 = 6 * v - 5 := by ring
  rw [hleft, hright]
  have hsum := intervalIntegral.integral_add_adjacent_intervals
    (eta_intervalIntegrable (3 * v - 5) (6 * v - 5))
    (eta_intervalIntegrable (6 * v - 5) 1)
  rw [← hsum]
  ring

/-- Parameterize the interval defining the active band by t in [0,1].
This form exposes the compact rectangular domain used in the kernel Fubini step. -/
theorem highThetaBand_eq_paramIntegral (v : ℝ) (hv : 0 < v) :
    highThetaBand v =
      (3 * v) * ∫ t in (0 : ℝ)..1, eta (3 * v * t + (3 * v - 5)) := by
  have hband := highThetaBand_eq_intervalIntegral v
  have hcomp := intervalIntegral.integral_comp_mul_add (f := eta)
    (a := (0 : ℝ)) (b := 1) (c := 3 * v) (by positivity) (3 * v - 5)
  rw [show (3 * v) * 0 + (3 * v - 5) = 3 * v - 5 by ring,
    show (3 * v) * 1 + (3 * v - 5) = 6 * v - 5 by ring,
    smul_eq_mul] at hcomp
  have hcv : 3 * v ≠ 0 := by positivity
  have hscaled :
      (3 * v) * (∫ t in (0 : ℝ)..1, eta (3 * v * t + (3 * v - 5))) =
        ∫ u in (3 * v - 5)..(6 * v - 5), eta u := by
    rw [hcomp]
    calc
      (3 * v) * ((3 * v)⁻¹ *
          ∫ u in (3 * v - 5)..(6 * v - 5), eta u) =
        ((3 * v) * (3 * v)⁻¹) *
          ∫ u in (3 * v - 5)..(6 * v - 5), eta u := by ring
      _ = ∫ u in (3 * v - 5)..(6 * v - 5), eta u := by
        rw [mul_inv_cancel₀ hcv, one_mul]
  exact hband.trans hscaled.symm

theorem bandWeight_zero_of_le (T : ℝ) (hT : 0 < T) (t : ℝ) (ht : t ≤ 2 * T / 3) :
    bandWeight T t = 0 := by
  unfold bandWeight
  have h1 : t / T ≤ 2 / 3 := by
    rw [div_le_iff₀ hT]; linarith
  have h2 : 1 ≤ |(t / T - 4 / 3) * (3 / 2)| := by
    have : (t / T - 4 / 3) * (3 / 2) ≤ -1 := by linarith
    rw [abs_of_nonpos (by linarith)]
    linarith
  rw [eta_eq_zero _ h2, zero_mul]

theorem bandWeight_zero_of_ge (T : ℝ) (hT : 0 < T) (t : ℝ) (ht : 2 * T ≤ t) :
    bandWeight T t = 0 := by
  unfold bandWeight
  have h1 : 2 ≤ t / T := by
    rw [le_div_iff₀ hT]; linarith
  have h2 : 1 ≤ |(t / T - 4 / 3) * (3 / 2)| := by
    have : 1 ≤ (t / T - 4 / 3) * (3 / 2) := by linarith
    rw [abs_of_nonneg (by linarith)]
    exact this
  rw [eta_eq_zero _ h2, zero_mul]

theorem bandWeight_contDiffOn (T : ℝ) (_hT : 0 < T) :
    ContDiffOn ℝ 2 (bandWeight T) (Set.Ioi 0) := by
  unfold bandWeight
  have h1 : ContDiff ℝ 2 (fun t : ℝ => eta ((t / T - 4 / 3) * (3 / 2))) :=
    eta_contDiff.comp (by fun_prop)
  exact h1.contDiffOn.mul
    (ContDiffOn.rpow_const_of_ne contDiff_id.contDiffOn (fun x hx => hx.ne'))

theorem bandWeight_continuous (T : ℝ) (hT : 0 < T) : Continuous (bandWeight T) := by
  rw [continuous_iff_continuousAt]
  intro t
  by_cases ht : 0 < t
  · exact (bandWeight_contDiffOn T hT).continuousOn.continuousAt (Ioi_mem_nhds ht)
  · have hlt : t < 2 * T / 3 := by
      have := not_lt.mp ht
      linarith
    have hev : bandWeight T =ᶠ[nhds t] fun _ => (0 : ℝ) := by
      filter_upwards [Iio_mem_nhds hlt] with u hu
      exact bandWeight_zero_of_le T hT u (le_of_lt hu)
    exact continuousAt_const.congr hev.symm

/-- Scaling: `bandCos w_T m M y = T⁻¹ κ(T y)` once `[m, M] ⊇ [2T/3, 2T]`. -/
theorem bandCos_bandWeight (T : ℝ) (hT : 0 < T) (m M : ℕ) (hm : (m : ℝ) ≤ 2 * T / 3)
    (hM : 2 * T ≤ (M : ℝ)) (y : ℝ) :
    bandCos (bandWeight T) m M y = T⁻¹ * bandKernel (T * y) := by
  unfold bandCos
  set f : ℝ → ℝ := fun t => bandWeight T t * Real.cos (2 * Real.pi * t * y) with hf
  have hfc : Continuous f := (bandWeight_continuous T hT).mul (by fun_prop)
  have hint : ∀ a b : ℝ, IntervalIntegrable f volume a b := fun a b =>
    hfc.intervalIntegrable a b
  have hmM : (m : ℝ) ≤ 2 * T / 3 := hm
  have hsplit : ∫ t in (m : ℝ)..M, f t
      = (∫ t in (m : ℝ)..(2 * T / 3), f t) + (∫ t in (2 * T / 3)..(2 * T), f t)
        + ∫ t in (2 * T)..(M : ℝ), f t := by
    rw [intervalIntegral.integral_add_adjacent_intervals (hint _ _) (hint _ _),
      intervalIntegral.integral_add_adjacent_intervals (hint _ _) (hint _ _)]
  have hz1 : ∫ t in (m : ℝ)..(2 * T / 3), f t = 0 := by
    have : ∀ t ∈ Set.uIcc (m : ℝ) (2 * T / 3), f t = 0 := by
      intro t ht
      rw [Set.uIcc_of_le hm] at ht
      simp only [hf]
      rw [bandWeight_zero_of_le T hT t ht.2, zero_mul]
    rw [intervalIntegral.integral_congr this]
    simp
  have hz2 : ∫ t in (2 * T)..(M : ℝ), f t = 0 := by
    have : ∀ t ∈ Set.uIcc (2 * T) (M : ℝ), f t = 0 := by
      intro t ht
      rw [Set.uIcc_of_le hM] at ht
      simp only [hf]
      rw [bandWeight_zero_of_ge T hT t ht.1, zero_mul]
    rw [intervalIntegral.integral_congr this]
    simp
  have hcomp := intervalIntegral.integral_comp_mul_left (f := f) (a := (2 / 3 : ℝ)) (b := 2)
    (c := T) hT.ne'
  rw [show T * (2 / 3 : ℝ) = 2 * T / 3 by ring, show T * (2 : ℝ) = 2 * T by ring,
    smul_eq_mul] at hcomp
  have hmid : ∫ t in (2 * T / 3)..(2 * T), f t = T * ∫ v in (2 / 3 : ℝ)..2, f (T * v) := by
    rw [hcomp]
    field_simp
  have hpt : ∀ v ∈ Set.uIcc (2 / 3 : ℝ) 2, f (T * v) =
      (T ^ 2)⁻¹ * (eta ((v - 4 / 3) * (3 / 2)) * v ^ (-2 : ℝ) *
        Real.cos (2 * Real.pi * (T * y) * v)) := by
    intro v hv
    rw [Set.uIcc_of_le (by norm_num)] at hv
    have hv0 : 0 ≤ v := by linarith [hv.1]
    have hTv : T * v / T = v := by field_simp
    have hpow : (T * v) ^ (-2 : ℝ) = (T ^ 2)⁻¹ * v ^ (-2 : ℝ) := by
      rw [Real.mul_rpow hT.le hv0, Real.rpow_neg hT.le,
        show (2 : ℝ) = ((2 : ℕ) : ℝ) by norm_num, Real.rpow_natCast]
    simp only [hf, bandWeight]
    rw [hTv, hpow]
    have : 2 * Real.pi * (T * v) * y = 2 * Real.pi * (T * y) * v := by ring
    rw [this]
    ring
  have hk : bandKernel (T * y) = ∫ v in (2 / 3 : ℝ)..2, eta ((v - 4 / 3) * (3 / 2)) *
      v ^ (-2 : ℝ) * Real.cos (2 * Real.pi * (T * y) * v) := rfl
  rw [hsplit, hz1, hz2, hmid, intervalIntegral.integral_congr hpt,
    intervalIntegral.integral_const_mul, ← hk]
  field_simp
  ring

theorem bandCos_bandWeight_abs_le (T : ℝ) (hT : 0 < T) (m M : ℕ) (hm : (m : ℝ) ≤ 2 * T / 3)
    (hM : 2 * T ≤ (M : ℝ)) (y : ℝ) :
    |bandCos (bandWeight T) m M y|
      ≤ T⁻¹ * ((3 / 8) * (2 ^ 20 * Real.exp (-(2 * Real.sqrt |2 * (T * y) / 3|)))) := by
  rw [bandCos_bandWeight T hT m M hm hM y, abs_mul, abs_of_pos (inv_pos.mpr hT)]
  exact mul_le_mul_of_nonneg_left (bandKernel_abs_le _) (inv_pos.mpr hT).le

/-- The scaled Poisson identity for one band: `Σ_n w_T(n) cos(2π n x)` equals the `k = 0` term
`T⁻¹ κ(T x)` plus the dual sum `Σ_{k ≥ 1} T⁻¹ (κ(T(x+k)) + κ(T(x−k)))`. -/
theorem poisson_bandWeight (T : ℝ) (hT : 0 < T) (m M : ℕ) (hm1 : 1 ≤ m)
    (hmT : (m : ℝ) ≤ 2 * T / 3) (hMT : 2 * T ≤ (M : ℝ)) (x : ℝ) :
    HasSum
      (fun k : ℕ => T⁻¹ * bandKernel (T * (x + ((k : ℝ) + 1)))
        + T⁻¹ * bandKernel (T * (x - ((k : ℝ) + 1))))
      (∑ n ∈ Finset.Ioc m M, bandWeight T (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)
        - T⁻¹ * bandKernel (T * x)) := by
  have hmM : m ≤ M := by
    have : (m : ℝ) ≤ M := by linarith
    exact_mod_cast this
  have h := poisson_band_identity (bandWeight T) (bandWeight_contDiffOn T hT)
    (bandWeight_continuous T hT) m M hm1 hmM
    (fun t ht => bandWeight_zero_of_le T hT t (le_trans ht hmT))
    (fun t ht => bandWeight_zero_of_ge T hT t (le_trans hMT ht)) x
  rw [bandCos_bandWeight T hT m M hmT hMT x] at h
  have hfun : (fun k : ℕ => bandCos (bandWeight T) m M (x + ((k : ℝ) + 1))
        + bandCos (bandWeight T) m M (x - ((k : ℝ) + 1)))
      = fun k : ℕ => T⁻¹ * bandKernel (T * (x + ((k : ℝ) + 1)))
        + T⁻¹ * bandKernel (T * (x - ((k : ℝ) + 1))) := by
    funext k
    rw [bandCos_bandWeight T hT m M hmT hMT, bandCos_bandWeight T hT m M hmT hMT]
  rw [hfun] at h
  exact h



/-! ## Active telescoping high-band weight

Unlike bandWeight, this weight uses the actual partition bump
Φ(v) = highThetaBand(v). Its dyadic dilates are the terms in
highThetaBand_partition.
-/

/-- The scaled active high-band weight Φ(t/T) t⁻². -/
noncomputable def highBandWeight (T t : ℝ) : ℝ :=
  highThetaBand (t / T) * t ^ (-2 : ℝ)

theorem highBandWeight_zero_of_le (T : ℝ) (hT : 0 < T) (t : ℝ)
    (ht : t ≤ 2 * T / 3) : highBandWeight T t = 0 := by
  unfold highBandWeight
  have hdiv : t / T ≤ 2 / 3 := by
    rw [div_le_iff₀ hT]
    linarith
  rw [highThetaBand_zero_of_le _ hdiv, zero_mul]

theorem highBandWeight_zero_of_ge (T : ℝ) (hT : 0 < T) (t : ℝ)
    (ht : 2 * T ≤ t) : highBandWeight T t = 0 := by
  unfold highBandWeight
  have hdiv : 2 ≤ t / T := by
    rw [le_div_iff₀ hT]
    linarith
  rw [highThetaBand_zero_of_ge _ hdiv, zero_mul]

theorem highBandWeight_contDiffOn (T : ℝ) (_hT : 0 < T) :
    ContDiffOn ℝ 2 (highBandWeight T) (Set.Ioi 0) := by
  unfold highBandWeight
  have h1 : ContDiff ℝ 2 (fun t : ℝ => highThetaBand (t / T)) :=
    highThetaBand_contDiff.comp (by fun_prop)
  exact h1.contDiffOn.mul
    (ContDiffOn.rpow_const_of_ne contDiff_id.contDiffOn (fun x hx => hx.ne'))

theorem highBandWeight_continuous (T : ℝ) (hT : 0 < T) :
    Continuous (highBandWeight T) := by
  rw [continuous_iff_continuousAt]
  intro t
  by_cases ht : 0 < t
  · exact (highBandWeight_contDiffOn T hT).continuousOn.continuousAt
      (Ioi_mem_nhds ht)
  · have hlt : t < 2 * T / 3 := by
      have := not_lt.mp ht
      linarith
    have hev : highBandWeight T =ᶠ[nhds t] fun _ => (0 : ℝ) := by
      filter_upwards [Iio_mem_nhds hlt] with u hu
      exact highBandWeight_zero_of_le T hT u (le_of_lt hu)
    exact continuousAt_const.congr hev.symm

/-- The Fourier kernel of the active Gevrey partition bump. -/
noncomputable def highBandKernel (ξ : ℝ) : ℝ :=
  ∫ v in (2 / 3 : ℝ)..2, highThetaBand v * v ^ (-2 : ℝ) *
    Real.cos (2 * Real.pi * ξ * v)


/-- Express the active real kernel as the real part of its complex Fourier integral.
This is the form needed for the two-variable Fubini reduction. -/
theorem highBandKernel_eq_complex_re (ξ : ℝ) :
    highBandKernel ξ =
      (∫ v in (2 / 3 : ℝ)..2,
        ((highThetaBand v * v ^ (-2 : ℝ) : ℝ) : ℂ) *
          Complex.exp (((2 * Real.pi * ξ * v : ℝ) : ℂ) * Complex.I)).re := by
  unfold highBandKernel
  have hpow : ContDiffOn ℝ 2 (fun v : ℝ => v ^ (-2 : ℝ)) (Set.Ioi 0) :=
    ContDiffOn.rpow_const_of_ne contDiff_id.contDiffOn (fun v hv => hv.ne')
  have hsub : Set.Icc (2 / 3 : ℝ) 2 ⊆ Set.Ioi 0 := by
    intro v hv
    exact lt_of_lt_of_le (by norm_num) hv.1
  have hweight : ContinuousOn (fun v : ℝ =>
      highThetaBand v * v ^ (-2 : ℝ)) (Set.Icc (2 / 3 : ℝ) 2) :=
    highThetaBand_contDiff.contDiffOn.continuousOn.mul (hpow.mono hsub).continuousOn
  have hcont : ContinuousOn (fun v : ℝ =>
      ((highThetaBand v * v ^ (-2 : ℝ) : ℝ) : ℂ) *
        Complex.exp (((2 * Real.pi * ξ * v : ℝ) : ℂ) * Complex.I))
      (Set.Icc (2 / 3 : ℝ) 2) :=
    (Complex.continuous_ofReal.comp_continuousOn hweight).mul (by fun_prop)
  have hint : IntervalIntegrable (fun v : ℝ =>
      ((highThetaBand v * v ^ (-2 : ℝ) : ℝ) : ℂ) *
        Complex.exp (((2 * Real.pi * ξ * v : ℝ) : ℂ) * Complex.I)) volume
      (2 / 3 : ℝ) 2 := hcont.intervalIntegrable_of_Icc (by norm_num)
  have hcomm := Complex.reCLM.intervalIntegral_comp_comm hint
  simp only [Complex.reCLM_apply] at hcomm
  rw [← hcomm]
  apply intervalIntegral.integral_congr
  intro v _
  simp only
  rw [Complex.re_ofReal_mul, Complex.exp_ofReal_mul_I_re]

/-- The fixed-frequency two-variable integrand used to expose the active cutoff
as an average of eta-bump Fourier transforms. The max-extension keeps the
rational factor continuous away from the integration rectangle as well. -/
noncomputable def highBandKernelTransformIntegrand (ξ v t : ℝ) : ℂ :=
  ((3 / max v (2 / 3) : ℝ) : ℂ) *
    ((eta (3 * v * (1 + t) - 5) : ℝ) : ℂ) *
      Complex.exp (((2 * Real.pi * ξ * v : ℝ) : ℂ) * Complex.I)

/-- The parameter integrand is continuous on the whole plane. -/
theorem highBandKernelTransformIntegrand_continuous (ξ : ℝ) :
    Continuous (Function.uncurry (highBandKernelTransformIntegrand ξ)) := by
  unfold Function.uncurry highBandKernelTransformIntegrand
  have hmax : Continuous (fun p : ℝ × ℝ => max p.1 (2 / 3 : ℝ)) :=
    continuous_fst.max continuous_const
  have hden : ∀ p : ℝ × ℝ, max p.1 (2 / 3 : ℝ) ≠ 0 := by
    intro p
    exact ne_of_gt (lt_of_lt_of_le (by norm_num) (le_max_right p.1 (2 / 3 : ℝ)))
  have hweight : Continuous (fun p : ℝ × ℝ => 3 / max p.1 (2 / 3 : ℝ)) :=
    Continuous.div₀ continuous_const hmax hden
  have heta : Continuous (fun p : ℝ × ℝ => eta (3 * p.1 * (1 + p.2) - 5)) :=
    eta_continuous.comp (by fun_prop)
  have hexp : Continuous (fun p : ℝ × ℝ =>
      Complex.exp (((2 * Real.pi * ξ * p.1 : ℝ) : ℂ) * Complex.I)) := by
    fun_prop
  exact ((Complex.continuous_ofReal.comp hweight).mul
    (Complex.continuous_ofReal.comp heta)).mul hexp

/-- The two-variable integrand is integrable on the rectangle needed for Fubini. -/
theorem highBandKernelTransformIntegrand_integrable (ξ : ℝ) :
    IntegrableOn (Function.uncurry (highBandKernelTransformIntegrand ξ))
      (Set.uIoc (2 / 3 : ℝ) 2 ×ˢ Set.uIoc (0 : ℝ) 1) := by
  have hcont : ContinuousOn (Function.uncurry (highBandKernelTransformIntegrand ξ))
      (Set.Icc (2 / 3 : ℝ) 2 ×ˢ Set.Icc (0 : ℝ) 1) :=
    (highBandKernelTransformIntegrand_continuous ξ).continuousOn
  have hrect : IsCompact
      (Set.Icc (2 / 3 : ℝ) 2 ×ˢ Set.Icc (0 : ℝ) 1) :=
    isCompact_Icc.prod isCompact_Icc
  have hint : IntegrableOn (Function.uncurry (highBandKernelTransformIntegrand ξ))
      (Set.Icc (2 / 3 : ℝ) 2 ×ˢ Set.Icc (0 : ℝ) 1) :=
    hcont.integrableOn_compact hrect
  apply hint.mono_set
  rintro ⟨v, t⟩ ⟨hv, ht⟩
  have hv' : v ∈ Set.Icc (2 / 3 : ℝ) 2 := by
    simpa only [Set.uIcc_of_le (by norm_num : (2 / 3 : ℝ) ≤ 2)] using
      Set.uIoc_subset_uIcc hv
  have ht' : t ∈ Set.Icc (0 : ℝ) 1 := by
    simpa only [Set.uIcc_of_le (by norm_num : (0 : ℝ) ≤ 1)] using
      Set.uIoc_subset_uIcc ht
  exact ⟨hv', ht'⟩

/-- Fubini may swap the compact v- and t-integrals in the active kernel. -/
theorem highBandKernelTransformIntegrand_swap (ξ : ℝ) :
    (∫ v in (2 / 3 : ℝ)..2, ∫ t in (0 : ℝ)..1,
      highBandKernelTransformIntegrand ξ v t) =
    ∫ t in (0 : ℝ)..1, ∫ v in (2 / 3 : ℝ)..2,
      highBandKernelTransformIntegrand ξ v t := by
  exact MeasureTheory.intervalIntegral_intervalIntegral_swap
    (highBandKernelTransformIntegrand_integrable ξ)

/-- For each v in the active band, integrating the parameter t recovers
the original complex kernel integrand. -/
theorem highBandKernelTransformIntegrand_inner (ξ v : ℝ)
    (hv0 : 2 / 3 ≤ v) (_hv2 : v ≤ 2) :
    (∫ t in (0 : ℝ)..1, highBandKernelTransformIntegrand ξ v t) =
      ((highThetaBand v * v ^ (-2 : ℝ) : ℝ) : ℂ) *
        Complex.exp (((2 * Real.pi * ξ * v : ℝ) : ℂ) * Complex.I) := by
  have hvpos : 0 < v := by linarith
  have hvne : v ≠ 0 := hvpos.ne'
  have hmax : max v (2 / 3 : ℝ) = v := max_eq_left hv0
  have hparam := highThetaBand_eq_paramIntegral v hvpos
  have harg : ∀ t : ℝ,
      3 * v * t + (3 * v - 5) = 3 * v * (1 + t) - 5 := by
    intro t
    ring
  have hparam' : highThetaBand v =
      (3 * v) * ∫ t in (0 : ℝ)..1, eta (3 * v * (1 + t) - 5) := by
    rw [hparam]
    congr 1
    apply intervalIntegral.integral_congr
    intro t _
    change eta (3 * v * t + (3 * v - 5)) =
      eta (3 * v * (1 + t) - 5)
    exact congrArg eta (harg t)
  have hpow : v ^ (-2 : ℝ) = (v ^ (2 : ℕ))⁻¹ := by
    rw [Real.rpow_neg hvpos.le,
      show (2 : ℝ) = ((2 : ℕ) : ℝ) by norm_num, Real.rpow_natCast]
  have hcoef : highThetaBand v * v ^ (-2 : ℝ) =
      (3 / v) * ∫ t in (0 : ℝ)..1, eta (3 * v * (1 + t) - 5) := by
    rw [hparam', hpow]
    field_simp [hvne] <;> ring
  let E : ℂ := Complex.exp (((2 * Real.pi * ξ * v : ℝ) : ℂ) * Complex.I)
  have hηcont : Continuous (fun t : ℝ => eta (3 * v * (1 + t) - 5)) :=
    eta_continuous.comp (by fun_prop)
  have hηint : IntervalIntegrable (fun t : ℝ =>
      eta (3 * v * (1 + t) - 5)) volume (0 : ℝ) 1 :=
    hηcont.intervalIntegrable _ _
  have hηcast :
      (∫ t in (0 : ℝ)..1, (eta (3 * v * (1 + t) - 5) : ℂ)) =
        ((∫ t in (0 : ℝ)..1, eta (3 * v * (1 + t) - 5) : ℝ) : ℂ) := by
    simpa only [Complex.ofRealCLM_apply] using
      (Complex.ofRealCLM.intervalIntegral_comp_comm hηint)
  have hprod :
      (∫ t in (0 : ℝ)..1,
        ((3 / v : ℝ) : ℂ) * (eta (3 * v * (1 + t) - 5) : ℂ) * E) =
      ((3 / v : ℝ) : ℂ) *
        ((∫ t in (0 : ℝ)..1, (eta (3 * v * (1 + t) - 5) : ℂ)) * E) := by
    calc
      (∫ t in (0 : ℝ)..1,
          ((3 / v : ℝ) : ℂ) * (eta (3 * v * (1 + t) - 5) : ℂ) * E) =
        ∫ t in (0 : ℝ)..1,
          ((3 / v : ℝ) : ℂ) *
            ((eta (3 * v * (1 + t) - 5) : ℂ) * E) := by
              apply intervalIntegral.integral_congr
              intro t _
              ring
      _ = ((3 / v : ℝ) : ℂ) *
          ∫ t in (0 : ℝ)..1,
            ((eta (3 * v * (1 + t) - 5) : ℂ) * E) := by
              rw [intervalIntegral.integral_const_mul]
      _ = ((3 / v : ℝ) : ℂ) *
          ((∫ t in (0 : ℝ)..1, (eta (3 * v * (1 + t) - 5) : ℂ)) * E) := by
              rw [intervalIntegral.integral_mul_const]
  calc
    (∫ t in (0 : ℝ)..1, highBandKernelTransformIntegrand ξ v t) =
        ((3 / v : ℝ) : ℂ) *
          ((∫ t in (0 : ℝ)..1, (eta (3 * v * (1 + t) - 5) : ℂ)) * E) := by
            unfold highBandKernelTransformIntegrand
            rw [hmax]
            exact hprod
    _ = ((3 / v : ℝ) : ℂ) *
          (((∫ t in (0 : ℝ)..1, eta (3 * v * (1 + t) - 5) : ℝ) : ℂ) * E) := by
            rw [hηcast]
    _ = ((3 / v * ∫ t in (0 : ℝ)..1,
          eta (3 * v * (1 + t) - 5) : ℝ) : ℂ) * E := by
            push_cast
            ring
    _ = ((highThetaBand v * v ^ (-2 : ℝ) : ℝ) : ℂ) * E := by
            exact congrArg (fun z : ℂ => z * E)
              (congrArg (fun x : ℝ => (x : ℂ)) hcoef).symm
    _ = ((highThetaBand v * v ^ (-2 : ℝ) : ℝ) : ℂ) *
          Complex.exp (((2 * Real.pi * ξ * v : ℝ) : ℂ) * Complex.I) := by
            rfl

/-- The complex kernel integral is the iterated two-variable integral
obtained by parameterizing the active cutoff and then applying Fubini. -/
theorem highBandKernel_complex_eq_transform (ξ : ℝ) :
    (∫ v in (2 / 3 : ℝ)..2,
      ((highThetaBand v * v ^ (-2 : ℝ) : ℝ) : ℂ) *
        Complex.exp (((2 * Real.pi * ξ * v : ℝ) : ℂ) * Complex.I)) =
    ∫ t in (0 : ℝ)..1, ∫ v in (2 / 3 : ℝ)..2,
      highBandKernelTransformIntegrand ξ v t := by
  calc
    (∫ v in (2 / 3 : ℝ)..2,
        ((highThetaBand v * v ^ (-2 : ℝ) : ℝ) : ℂ) *
          Complex.exp (((2 * Real.pi * ξ * v : ℝ) : ℂ) * Complex.I)) =
        ∫ v in (2 / 3 : ℝ)..2,
          ∫ t in (0 : ℝ)..1, highBandKernelTransformIntegrand ξ v t := by
            apply intervalIntegral.integral_congr
            intro v hv
            rw [Set.uIcc_of_le (by norm_num : (2 / 3 : ℝ) ≤ 2)] at hv
            exact (highBandKernelTransformIntegrand_inner ξ v hv.1 hv.2).symm
    _ = ∫ t in (0 : ℝ)..1, ∫ v in (2 / 3 : ℝ)..2,
          highBandKernelTransformIntegrand ξ v t :=
        highBandKernelTransformIntegrand_swap ξ

/-- The active real kernel is the real part of the swapped eta-parameter integral. -/
theorem highBandKernel_eq_transform (ξ : ℝ) :
    highBandKernel ξ =
      (∫ t in (0 : ℝ)..1, ∫ v in (2 / 3 : ℝ)..2,
        highBandKernelTransformIntegrand ξ v t).re := by
  rw [highBandKernel_eq_complex_re, highBandKernel_complex_eq_transform]

/-- The affine map from the eta coordinate back to the band coordinate.
For fixed t in [0,1], u ↦ u/(3(1+t)) + 5/(3(1+t)) maps
[2t-3, 1+6t] exactly onto [2/3,2]. -/
theorem highBandKernel_affine_endpoints (t : ℝ) (ht0 : 0 ≤ t) (_ht1 : t ≤ 1) :
    let c : ℝ := 1 / (3 * (1 + t))
    c * (2 * t - 3) + 5 * c = 2 / 3 ∧
      c * (1 + 6 * t) + 5 * c = 2 := by
  dsimp
  have hden : 3 * (1 + t) ≠ 0 := by positivity
  constructor <;> field_simp <;> ring

/-- The transformed eta interval always contains its full support [-1,1]. -/
theorem highBandKernel_affine_support (t : ℝ) (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    2 * t - 3 ≤ -1 ∧ 1 ≤ 1 + 6 * t := by
  constructor <;> linarith

/-- Under the fixed-t affine substitution, the eta argument becomes u. -/
theorem highBandKernel_affine_eta_argument (t u : ℝ) (ht : 1 + t ≠ 0) :
    3 * ((u + 5) / (3 * (1 + t))) * (1 + t) - 5 = u := by
  field_simp
  ring

/-- The oscillatory phase splits into its constant and u-dependent pieces. -/
theorem highBandKernel_affine_phase (t u ξ : ℝ) (ht : 1 + t ≠ 0) :
    2 * Real.pi * ξ * ((u + 5) / (3 * (1 + t))) =
      2 * Real.pi * (5 * ξ / (3 * (1 + t))) +
        2 * Real.pi * (ξ / (3 * (1 + t))) * u := by
  field_simp
  ring

/-- Jacobian times the transformed v^{-1} factor. -/
theorem highBandKernel_affine_jacobian (t u : ℝ)
    (ht : 1 + t ≠ 0) (hu : u + 5 ≠ 0) :
    (1 / (3 * (1 + t))) *
      (3 / ((u + 5) / (3 * (1 + t)))) = 3 / (u + 5) := by
  field_simp

/-- The transformed rational weight is exactly the s=-1 Mellin factor. -/
theorem highBandKernel_affine_weight (u : ℝ) (hu : -1 ≤ u) :
    3 / (u + 5) = (3 / 5) * (1 + u / 5) ^ (-1 : ℝ) := by
  have hpos : 0 < 1 + u / 5 := by linarith
  rw [Real.rpow_neg hpos.le, Real.rpow_one]
  field_simp
  ring

/-- The fixed-support eta Fourier integral is exactly the negative-exponent
Gevrey transform with its rational Jacobian weight. -/
theorem highBandKernel_etaFourier_eq_Fs (ζ : ℝ) :
    (∫ u in (-1 : ℝ)..1,
      ((3 / (u + 5) * eta u : ℝ) : ℂ) *
        Complex.exp (((2 * Real.pi * ζ * u : ℝ) : ℂ) * Complex.I)) =
      ((3 / 5 : ℝ) : ℂ) * Fs (-1) (1 / 5) ζ := by
  rw [Fs_eq_hk0]
  rw [← intervalIntegral.integral_const_mul]
  apply intervalIntegral.integral_congr
  intro u hu
  rw [Set.uIcc_of_le (by norm_num : (-1 : ℝ) ≤ 1)] at hu
  by_cases hlt : |u| < 1
  · change ((3 / (u + 5) * eta u : ℝ) : ℂ) *
        Complex.exp (((2 * Real.pi * ζ * u : ℝ) : ℂ) * Complex.I) =
      ((3 / 5 : ℝ) : ℂ) *
        (hk (-1) (1 / 5) 0 u * Ek (2 * Real.pi * ζ) u)
    rw [hk_of_lt (-1) (1 / 5) 0 u hlt, iteratedDeriv_zero]
    unfold fc Ek
    have hweight := highBandKernel_affine_weight u hu.1
    have harg : 1 + (1 / 5 : ℝ) * u = 1 + u / 5 := by ring
    rw [harg]
    have hreal :
        3 / (u + 5) * eta u =
          (3 / 5) * (eta u * (1 + u / 5) ^ (-1 : ℝ)) := by
      rw [hweight]
      ring
    rw [hreal]
    push_cast
    ring
  · change ((3 / (u + 5) * eta u : ℝ) : ℂ) *
        Complex.exp (((2 * Real.pi * ζ * u : ℝ) : ℂ) * Complex.I) =
      ((3 / 5 : ℝ) : ℂ) *
        (hk (-1) (1 / 5) 0 u * Ek (2 * Real.pi * ζ) u)
    have hη : eta u = 0 := eta_eq_zero u (not_lt.mp hlt)
    rw [hk_of_not_lt (-1) (1 / 5) 0 u hlt, hη]
    simp

/-- Pointwise complex-integrand transformation for the fixed-t affine substitution.
The factor c is the Jacobian; after multiplying it into 3/v, the rational
weight becomes 3/(u+5), and the oscillatory phase splits into its two factors. -/
theorem highBandKernel_affine_integrand (t u ξ : ℝ)
    (ht0 : 0 ≤ t) (_ht1 : t ≤ 1) (hu : -3 ≤ u) :
    let c : ℝ := 1 / (3 * (1 + t))
    let v : ℝ := c * u + 5 * c
    (c : ℂ) *
        (((3 / v * eta (3 * v * (1 + t) - 5) : ℝ) : ℂ) *
          Complex.exp (((2 * Real.pi * ξ * v : ℝ) : ℂ) * Complex.I)) =
      ((3 / (u + 5) * eta u : ℝ) : ℂ) *
        Complex.exp (((2 * Real.pi * (5 * ξ / (3 * (1 + t))) : ℝ) : ℂ) *
          Complex.I) *
        Complex.exp (((2 * Real.pi * (ξ / (3 * (1 + t)) * u) : ℝ) : ℂ) *
          Complex.I) := by
  dsimp
  let c : ℝ := 1 / (3 * (1 + t))
  let v : ℝ := c * u + 5 * c
  have hden : 1 + t ≠ 0 := by linarith
  have hu5 : u + 5 ≠ 0 := by linarith
  have hcv : c = 1 / (3 * (1 + t)) := rfl
  have hv : v = (u + 5) / (3 * (1 + t)) := by
    rw [show v = c * u + 5 * c by rfl, hcv]
    ring
  have harg : 3 * v * (1 + t) - 5 = u := by
    rw [hv]
    exact highBandKernel_affine_eta_argument t u hden
  have hjac : c * (3 / v) = 3 / (u + 5) := by
    rw [hcv, hv]
    exact highBandKernel_affine_jacobian t u hden hu5
  have hphase := highBandKernel_affine_phase t u ξ hden
  have hcoef :
      c * (3 / v) * eta (3 * v * (1 + t) - 5) =
        3 / (u + 5) * eta u := by
    rw [harg, hjac]
  let A : ℝ := 2 * Real.pi * (5 * ξ / (3 * (1 + t)))
  let B : ℝ := 2 * Real.pi * (ξ / (3 * (1 + t)) * u)
  have hphase' : 2 * Real.pi * ξ * v = A + B := by
    rw [hv]
    dsimp [A, B]
    calc
      2 * Real.pi * ξ * ((u + 5) / (3 * (1 + t))) =
          2 * Real.pi * (5 * ξ / (3 * (1 + t))) +
            (2 * Real.pi * (ξ / (3 * (1 + t)))) * u := hphase
      _ = 2 * Real.pi * (5 * ξ / (3 * (1 + t))) +
            2 * Real.pi * (ξ / (3 * (1 + t)) * u) := by ring
  have hphaseC :
      ((2 * Real.pi * ξ * v : ℝ) : ℂ) * Complex.I =
        (A : ℂ) * Complex.I + (B : ℂ) * Complex.I := by
    calc
      ((2 * Real.pi * ξ * v : ℝ) : ℂ) * Complex.I =
          ((A + B : ℝ) : ℂ) * Complex.I := by rw [hphase']
      _ = (A : ℂ) * Complex.I + (B : ℂ) * Complex.I := by
        rw [Complex.ofReal_add, add_mul]
  calc
    (c : ℂ) *
        (((3 / v * eta (3 * v * (1 + t) - 5) : ℝ) : ℂ) *
          Complex.exp (((2 * Real.pi * ξ * v : ℝ) : ℂ) * Complex.I)) =
        ((c * (3 / v) * eta (3 * v * (1 + t) - 5) : ℝ) : ℂ) *
          Complex.exp (((2 * Real.pi * ξ * v : ℝ) : ℂ) * Complex.I) := by
            push_cast
            ring
    _ = ((3 / (u + 5) * eta u : ℝ) : ℂ) *
          Complex.exp (((2 * Real.pi * ξ * v : ℝ) : ℂ) * Complex.I) := by
            rw [hcoef]
    _ = ((3 / (u + 5) * eta u : ℝ) : ℂ) *
          (Complex.exp (((2 * Real.pi * (5 * ξ / (3 * (1 + t))) : ℝ) : ℂ) *
            Complex.I) *
            Complex.exp (((2 * Real.pi * (ξ / (3 * (1 + t)) * u) : ℝ) : ℂ) *
              Complex.I)) := by
            rw [hphaseC, Complex.exp_add]
    _ = _ := by ring

/-- For fixed t, the affine change of variables u = 3(1+t)v - 5
turns the active band integral into an eta-Fourier integral. The interval
[2t-3, 1+6t] contains the full support [-1,1], so the two outer pieces vanish. -/
theorem highBandKernel_fixedT_transform (ξ t : ℝ)
    (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    (∫ v in (2 / 3 : ℝ)..2, highBandKernelTransformIntegrand ξ v t) =
      ((3 / 5 : ℝ) : ℂ) *
        Complex.exp
          (((2 * Real.pi * (5 * ξ / (3 * (1 + t))) : ℝ) : ℂ) * Complex.I) *
        Fs (-1) (1 / 5) (ξ / (3 * (1 + t))) := by
  let c : ℝ := 1 / (3 * (1 + t))
  let a : ℝ := 2 * t - 3
  let b : ℝ := 1 + 6 * t
  let A : ℝ := 2 * Real.pi * (5 * ξ / (3 * (1 + t)))
  let ζ : ℝ := ξ / (3 * (1 + t))
  let E : ℂ := Complex.exp ((A : ℂ) * Complex.I)
  let G : ℝ → ℂ := fun u =>
    E * (((3 / max (u + 5) (2 : ℝ) * eta u : ℝ) : ℂ) *
      Complex.exp (((2 * Real.pi * (ζ * u) : ℝ) : ℂ) * Complex.I))
  have hcpos : 0 < c := by
    dsimp [c]
    positivity
  have hden : 3 * (1 + t) ≠ 0 := by positivity
  have ha : a ≤ -1 := by
    dsimp [a]
    linarith
  have hb : 1 ≤ b := by
    dsimp [b]
    linarith
  have hab : a ≤ b := by linarith
  have hca : c * a + 5 * c = 2 / 3 := by
    dsimp [c, a]
    field_simp [hden]
    ring
  have hcb : c * b + 5 * c = 2 := by
    dsimp [c, b]
    field_simp [hden]
    ring
  have hpoint : ∀ u ∈ Set.uIcc a b,
      (c : ℂ) * highBandKernelTransformIntegrand ξ (c * u + 5 * c) t =
        G u := by
    intro u hu
    rw [Set.uIcc_of_le hab] at hu
    rcases hu with ⟨hua, hub⟩
    have hu3 : -3 ≤ u := by
      dsimp [a] at hua
      linarith
    have hmul : c * a ≤ c * u :=
      mul_le_mul_of_nonneg_left hua hcpos.le
    have hvmin : 2 / 3 ≤ c * u + 5 * c := by
      rw [← hca]
      nlinarith [hmul]
    have hmaxv : max (c * u + 5 * c) (2 / 3 : ℝ) = c * u + 5 * c :=
      max_eq_left hvmin
    have hmaxu : max (u + 5) (2 : ℝ) = u + 5 :=
      max_eq_left (by linarith [hu3])
    have hkey := highBandKernel_affine_integrand t u ξ ht0 ht1 hu3
    have hraw :
        (c : ℂ) * highBandKernelTransformIntegrand ξ (c * u + 5 * c) t =
          ((3 / (u + 5) * eta u : ℝ) : ℂ) *
            Complex.exp
              (((2 * Real.pi * (5 * ξ / (3 * (1 + t))) : ℝ) : ℂ) *
                Complex.I) *
            Complex.exp
              (((2 * Real.pi * (ζ * u) : ℝ) : ℂ) * Complex.I) := by
      simpa only [c, highBandKernelTransformIntegrand, hmaxv, ζ,
        Complex.ofReal_mul] using hkey
    calc
      (c : ℂ) * highBandKernelTransformIntegrand ξ (c * u + 5 * c) t =
          ((3 / (u + 5) * eta u : ℝ) : ℂ) *
            Complex.exp
              (((2 * Real.pi * (5 * ξ / (3 * (1 + t))) : ℝ) : ℂ) *
                Complex.I) *
            Complex.exp
              (((2 * Real.pi * (ζ * u) : ℝ) : ℂ) * Complex.I) := hraw
      _ = G u := by
        simp [G, E, A, ζ, hmaxu]
        ring
  have hcomp :
      (c : ℝ) •
          (∫ u in a..b, highBandKernelTransformIntegrand ξ (c * u + 5 * c) t) =
        ∫ v in (2 / 3 : ℝ)..2, highBandKernelTransformIntegrand ξ v t := by
    simpa only [hca, hcb] using
      (intervalIntegral.smul_integral_comp_mul_add
        (a := a) (b := b)
        (f := fun v : ℝ => highBandKernelTransformIntegrand ξ v t)
        c (5 * c))
  have hcompC :
      (c : ℂ) *
          (∫ u in a..b, highBandKernelTransformIntegrand ξ (c * u + 5 * c) t) =
        ∫ v in (2 / 3 : ℝ)..2, highBandKernelTransformIntegrand ξ v t := by
    simpa only [Complex.real_smul] using hcomp
  have hchange :
      (∫ v in (2 / 3 : ℝ)..2, highBandKernelTransformIntegrand ξ v t) =
        ∫ u in a..b, G u := by
    calc
      (∫ v in (2 / 3 : ℝ)..2, highBandKernelTransformIntegrand ξ v t) =
          (c : ℂ) *
            (∫ u in a..b, highBandKernelTransformIntegrand ξ (c * u + 5 * c) t) :=
        hcompC.symm
      _ = ∫ u in a..b,
            (c : ℂ) * highBandKernelTransformIntegrand ξ (c * u + 5 * c) t := by
        rw [← intervalIntegral.integral_const_mul]
      _ = ∫ u in a..b, G u := by
        apply intervalIntegral.integral_congr
        intro u hu
        exact hpoint u hu
  have hmaxden : ∀ u : ℝ, max (u + 5) (2 : ℝ) ≠ 0 := by
    intro u
    exact ne_of_gt (lt_of_lt_of_le (by norm_num) (le_max_right (u + 5) (2 : ℝ)))
  have hmaxcont : Continuous (fun u : ℝ => max (u + 5) (2 : ℝ)) :=
    (continuous_id.add continuous_const).max continuous_const
  have hcoeffcont : Continuous (fun u : ℝ => 3 / max (u + 5) (2 : ℝ)) :=
    Continuous.div₀ continuous_const hmaxcont hmaxden
  have hweightcont : Continuous (fun u : ℝ =>
      ((3 / max (u + 5) (2 : ℝ) * eta u : ℝ) : ℂ)) :=
    Complex.continuous_ofReal.comp (hcoeffcont.mul eta_continuous)
  have hexpcont : Continuous (fun u : ℝ =>
      Complex.exp (((2 * Real.pi * (ζ * u) : ℝ) : ℂ) * Complex.I)) := by
    fun_prop
  have hGcont : Continuous G := by
    dsimp [G]
    exact continuous_const.mul (hweightcont.mul hexpcont)
  have hGint : ∀ x y : ℝ, IntervalIntegrable G volume x y :=
    fun x y => hGcont.intervalIntegrable x y
  have hleftPt : ∀ u ∈ Set.uIcc a (-1 : ℝ), G u = 0 := by
    intro u hu
    rw [Set.uIcc_of_le ha] at hu
    rcases hu with ⟨hua, huLeft⟩
    have hu0 : u ≤ 0 := le_trans huLeft (by norm_num)
    have habs : 1 ≤ |u| := by
      rw [abs_of_nonpos hu0]
      linarith
    have hη : eta u = 0 := eta_eq_zero u habs
    simp [G, hη]
  have hrightPt : ∀ u ∈ Set.uIcc (1 : ℝ) b, G u = 0 := by
    intro u hu
    have hb' : (1 : ℝ) ≤ b := hb
    rw [Set.uIcc_of_le hb'] at hu
    rcases hu with ⟨huRight, hub⟩
    have hu0 : 0 ≤ u := le_trans (by norm_num) huRight
    have habs : 1 ≤ |u| := by
      rw [abs_of_nonneg hu0]
      exact huRight
    have hη : eta u = 0 := eta_eq_zero u habs
    simp [G, hη]
  have hleft : (∫ u in a..(-1 : ℝ), G u) = 0 := by
    rw [intervalIntegral.integral_congr hleftPt]
    simp
  have hright : (∫ u in (1 : ℝ)..b, G u) = 0 := by
    rw [intervalIntegral.integral_congr hrightPt]
    simp
  have hmidPt : ∀ u ∈ Set.uIcc (-1 : ℝ) 1,
      G u =
        E * (((3 / (u + 5) * eta u : ℝ) : ℂ) *
          Complex.exp (((2 * Real.pi * (ζ * u) : ℝ) : ℂ) * Complex.I)) := by
    intro u hu
    rw [Set.uIcc_of_le (by norm_num : (-1 : ℝ) ≤ 1)] at hu
    have huLower : -1 ≤ u := (Set.mem_Icc.mp hu).1
    have hmaxu : max (u + 5) (2 : ℝ) = u + 5 :=
      max_eq_left (by linarith)
    simp [G, hmaxu]
  have hmid :
      (∫ u in (-1 : ℝ)..1, G u) =
        E * (((3 / 5 : ℝ) : ℂ) * Fs (-1) (1 / 5) ζ) := by
    calc
      (∫ u in (-1 : ℝ)..1, G u) =
          E * (∫ u in (-1 : ℝ)..1,
            (((3 / (u + 5) * eta u : ℝ) : ℂ) *
              Complex.exp (((2 * Real.pi * (ζ * u) : ℝ) : ℂ) * Complex.I))) := by
        rw [intervalIntegral.integral_congr hmidPt,
          intervalIntegral.integral_const_mul]
      _ = E * (((3 / 5 : ℝ) : ℂ) * Fs (-1) (1 / 5) ζ) := by
        have hfrequency :
            (∫ u in (-1 : ℝ)..1,
              ((3 / (u + 5) * eta u : ℝ) : ℂ) *
                Complex.exp (((2 * Real.pi * (ζ * u) : ℝ) : ℂ) * Complex.I)) =
              (∫ u in (-1 : ℝ)..1,
                ((3 / (u + 5) * eta u : ℝ) : ℂ) *
                  Complex.exp (((2 * Real.pi * ζ * u : ℝ) : ℂ) * Complex.I)) := by
          apply intervalIntegral.integral_congr
          intro u _
          change ((3 / (u + 5) * eta u : ℝ) : ℂ) *
              Complex.exp (((2 * Real.pi * (ζ * u) : ℝ) : ℂ) * Complex.I) =
            ((3 / (u + 5) * eta u : ℝ) : ℂ) *
              Complex.exp (((2 * Real.pi * ζ * u : ℝ) : ℂ) * Complex.I)
          congr 2
          congr 1
          ring_nf
        rw [hfrequency, highBandKernel_etaFourier_eq_Fs ζ]
  have hsplit1 :
      (∫ u in a..b, G u) =
        (∫ u in a..(-1 : ℝ), G u) + (∫ u in (-1 : ℝ)..b, G u) := by
    exact (intervalIntegral.integral_add_adjacent_intervals
      (hGint a (-1)) (hGint (-1) b)).symm
  have hsplit2 :
      (∫ u in (-1 : ℝ)..b, G u) =
        (∫ u in (-1 : ℝ)..1, G u) + (∫ u in (1 : ℝ)..b, G u) := by
    exact (intervalIntegral.integral_add_adjacent_intervals
      (hGint (-1) 1) (hGint 1 b)).symm
  have hwhole : (∫ u in a..b, G u) =
      E * (((3 / 5 : ℝ) : ℂ) * Fs (-1) (1 / 5) ζ) := by
    calc
      (∫ u in a..b, G u) =
          (∫ u in a..(-1 : ℝ), G u) + (∫ u in (-1 : ℝ)..b, G u) := hsplit1
      _ = 0 + ((∫ u in (-1 : ℝ)..1, G u) + (∫ u in (1 : ℝ)..b, G u)) := by
        rw [hleft, hsplit2]
      _ = E * (((3 / 5 : ℝ) : ℂ) * Fs (-1) (1 / 5) ζ) := by
        rw [hright, hmid]
        simp
  calc
    (∫ v in (2 / 3 : ℝ)..2, highBandKernelTransformIntegrand ξ v t) =
        ∫ u in a..b, G u := hchange
    _ = E * (((3 / 5 : ℝ) : ℂ) * Fs (-1) (1 / 5) ζ) := hwhole
    _ = ((3 / 5 : ℝ) : ℂ) *
        Complex.exp
          (((2 * Real.pi * (5 * ξ / (3 * (1 + t))) : ℝ) : ℂ) * Complex.I) *
        Fs (-1) (1 / 5) (ξ / (3 * (1 + t))) := by
          dsimp [E, A, ζ]
          ring

/-- The active kernel is the exact t-average of the negative-exponent
Gevrey Fourier transform. This is the point where the active dyadic cutoff
is reduced to the existing Fs decay theorem. -/
theorem highBandKernel_eq_Fs_average (ξ : ℝ) :
    highBandKernel ξ =
      (∫ t in (0 : ℝ)..1,
        ((3 / 5 : ℝ) : ℂ) *
          Complex.exp
            (((2 * Real.pi * (5 * ξ / (3 * (1 + t))) : ℝ) : ℂ) * Complex.I) *
          Fs (-1) (1 / 5) (ξ / (3 * (1 + t)))).re := by
  have haverage :
      (∫ t in (0 : ℝ)..1, ∫ v in (2 / 3 : ℝ)..2,
        highBandKernelTransformIntegrand ξ v t) =
      ∫ t in (0 : ℝ)..1,
        ((3 / 5 : ℝ) : ℂ) *
          Complex.exp
            (((2 * Real.pi * (5 * ξ / (3 * (1 + t))) : ℝ) : ℂ) * Complex.I) *
          Fs (-1) (1 / 5) (ξ / (3 * (1 + t))) := by
    apply intervalIntegral.integral_congr
    intro t ht
    rw [Set.uIcc_of_le (by norm_num : (0 : ℝ) ≤ 1)] at ht
    exact highBandKernel_fixedT_transform ξ t ht.1 ht.2
  rw [highBandKernel_eq_transform ξ, haverage]

/-- Pointwise bound for the averaged Gevrey-transform integrand. The frequency
rescaling costs exactly a factor 1/√6 in the square-root exponent. -/
theorem highBandKernel_Fs_integrand_norm_le (ξ t : ℝ)
    (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    ‖((3 / 5 : ℝ) : ℂ) *
        Complex.exp
          (((2 * Real.pi * (5 * ξ / (3 * (1 + t))) : ℝ) : ℂ) * Complex.I) *
        Fs (-1) (1 / 5) (ξ / (3 * (1 + t)))‖ ≤
      (3 / 5) * 2 ^ 20 *
        Real.exp (-((2 / Real.sqrt 6) * Real.sqrt |ξ|)) := by
  let ζ : ℝ := ξ / (3 * (1 + t))
  have hden : 0 < 3 * (1 + t) := by positivity
  have hden_le : 3 * (1 + t) ≤ 6 := by linarith
  have hfreq : |ξ| / 6 ≤ |ζ| := by
    dsimp [ζ]
    have hdenAbs : |3 * (1 + t)| = 3 * (1 + t) := abs_of_pos hden
    rw [abs_div, hdenAbs]
    exact div_le_div_of_nonneg_left (abs_nonneg ξ) (by norm_num) hden_le
  have hsqrt : Real.sqrt (|ξ| / 6) ≤ Real.sqrt |ζ| :=
    Real.sqrt_le_sqrt hfreq
  have hroot : Real.sqrt (|ξ| / 6) = Real.sqrt |ξ| / Real.sqrt 6 := by
    exact Real.sqrt_div (abs_nonneg ξ) 6
  have hscale : (2 / Real.sqrt 6) * Real.sqrt |ξ| =
      2 * Real.sqrt (|ξ| / 6) := by
    rw [hroot]
    ring
  have hexp :
      Real.exp (-(2 * Real.sqrt |ζ|)) ≤
        Real.exp (-((2 / Real.sqrt 6) * Real.sqrt |ξ|)) := by
    apply Real.exp_le_exp.mpr
    rw [hscale]
    nlinarith [hsqrt]
  have hFs := Fs_norm_le_exp2 (-1) (1 / 5) ζ
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have hFs' :
      ‖Fs (-1) (1 / 5) ζ‖ ≤
        2 ^ 20 * Real.exp (-((2 / Real.sqrt 6) * Real.sqrt |ξ|)) :=
    hFs.trans (mul_le_mul_of_nonneg_left hexp (by positivity))
  have hphase :
      ‖Complex.exp
          (((2 * Real.pi * (5 * ξ / (3 * (1 + t))) : ℝ) : ℂ) * Complex.I)‖ = 1 := by
    rw [Complex.norm_exp]
    have hreal :
        ((((2 * Real.pi * (5 * ξ / (3 * (1 + t))) : ℝ) : ℂ) *
          Complex.I).re) = 0 := by
      rw [Complex.re_ofReal_mul, Complex.I_re]
      ring
    rw [hreal]
    simp
  have hconst : ‖((3 / 5 : ℝ) : ℂ)‖ = 3 / 5 := by
    rw [Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg (by norm_num)]
  calc
    ‖((3 / 5 : ℝ) : ℂ) *
        Complex.exp
          (((2 * Real.pi * (5 * ξ / (3 * (1 + t))) : ℝ) : ℂ) * Complex.I) *
        Fs (-1) (1 / 5) ζ‖ =
      (3 / 5) * ‖Fs (-1) (1 / 5) ζ‖ := by
        rw [norm_mul, norm_mul, hconst, hphase]
        ring
    _ ≤ (3 / 5) *
        (2 ^ 20 * Real.exp (-((2 / Real.sqrt 6) * Real.sqrt |ξ|))) :=
      mul_le_mul_of_nonneg_left hFs' (by norm_num)
    _ = (3 / 5) * 2 ^ 20 *
        Real.exp (-((2 / Real.sqrt 6) * Real.sqrt |ξ|)) := by ring

/-- Stretched-exponential decay of the active high-band Fourier kernel. -/
theorem highBandKernel_abs_le_exp (ξ : ℝ) :
    |highBandKernel ξ| ≤
      (3 / 5) * 2 ^ 20 *
        Real.exp (-((2 / Real.sqrt 6) * Real.sqrt |ξ|)) := by
  let f : ℝ → ℂ := fun t =>
    ((3 / 5 : ℝ) : ℂ) *
      Complex.exp
        (((2 * Real.pi * (5 * ξ / (3 * (1 + t))) : ℝ) : ℂ) * Complex.I) *
      Fs (-1) (1 / 5) (ξ / (3 * (1 + t)))
  let C : ℝ := (3 / 5) * 2 ^ 20 *
    Real.exp (-((2 / Real.sqrt 6) * Real.sqrt |ξ|))
  have hpoint : ∀ t ∈ Set.uIoc (0 : ℝ) 1, ‖f t‖ ≤ C := by
    intro t ht
    rw [Set.uIoc_of_le (by norm_num : (0 : ℝ) ≤ 1)] at ht
    have h := highBandKernel_Fs_integrand_norm_le ξ t (le_of_lt ht.1) ht.2
    simpa [f, C] using h
  have hnorm :
      ‖∫ t in (0 : ℝ)..1, f t‖ ≤ C * |(1 : ℝ) - 0| :=
    intervalIntegral.norm_integral_le_of_norm_le_const_ae
      (Filter.Eventually.of_forall fun t ht => hpoint t ht)
  rw [highBandKernel_eq_Fs_average ξ]
  calc
    |(∫ t in (0 : ℝ)..1,
        ((3 / 5 : ℝ) : ℂ) *
          Complex.exp
            (((2 * Real.pi * (5 * ξ / (3 * (1 + t))) : ℝ) : ℂ) * Complex.I) *
          Fs (-1) (1 / 5) (ξ / (3 * (1 + t)))).re| ≤
        ‖∫ t in (0 : ℝ)..1, f t‖ := by
          exact Complex.abs_re_le_norm _
    _ ≤ C := by
          simpa [f, C] using hnorm

/-- Scaling for the active high-band weight:
bandCos (Φ(·/T) ·⁻²) m M y = T⁻¹ κ(Ty). -/
theorem bandCos_highBandWeight (T : ℝ) (hT : 0 < T) (m M : ℕ)
    (hm : (m : ℝ) ≤ 2 * T / 3) (hM : 2 * T ≤ (M : ℝ)) (y : ℝ) :
    bandCos (highBandWeight T) m M y = T⁻¹ * highBandKernel (T * y) := by
  unfold bandCos
  set f : ℝ → ℝ := fun t =>
    highBandWeight T t * Real.cos (2 * Real.pi * t * y) with hf
  have hfc : Continuous f := (highBandWeight_continuous T hT).mul (by fun_prop)
  have hint : ∀ a b : ℝ, IntervalIntegrable f volume a b := fun a b =>
    hfc.intervalIntegrable a b
  have hsplit : ∫ t in (m : ℝ)..M, f t
      = (∫ t in (m : ℝ)..(2 * T / 3), f t) + (∫ t in (2 * T / 3)..(2 * T), f t)
        + ∫ t in (2 * T)..(M : ℝ), f t := by
    rw [intervalIntegral.integral_add_adjacent_intervals (hint _ _) (hint _ _),
      intervalIntegral.integral_add_adjacent_intervals (hint _ _) (hint _ _)]
  have hz1 : ∫ t in (m : ℝ)..(2 * T / 3), f t = 0 := by
    have hzero : ∀ t ∈ Set.uIcc (m : ℝ) (2 * T / 3), f t = 0 := by
      intro t ht
      rw [Set.uIcc_of_le hm] at ht
      simp only [hf]
      rw [highBandWeight_zero_of_le T hT t ht.2, zero_mul]
    rw [intervalIntegral.integral_congr hzero]
    simp
  have hz2 : ∫ t in (2 * T)..(M : ℝ), f t = 0 := by
    have hzero : ∀ t ∈ Set.uIcc (2 * T) (M : ℝ), f t = 0 := by
      intro t ht
      rw [Set.uIcc_of_le hM] at ht
      simp only [hf]
      rw [highBandWeight_zero_of_ge T hT t ht.1, zero_mul]
    rw [intervalIntegral.integral_congr hzero]
    simp
  have hcomp := intervalIntegral.integral_comp_mul_left (f := f) (a := (2 / 3 : ℝ))
    (b := 2) (c := T) hT.ne'
  rw [show T * (2 / 3 : ℝ) = 2 * T / 3 by ring,
    show T * (2 : ℝ) = 2 * T by ring, smul_eq_mul] at hcomp
  have hmid : ∫ t in (2 * T / 3)..(2 * T), f t =
      T * ∫ v in (2 / 3 : ℝ)..2, f (T * v) := by
    rw [hcomp]
    field_simp
  have hpt : ∀ v ∈ Set.uIcc (2 / 3 : ℝ) 2, f (T * v) =
      (T ^ 2)⁻¹ * (highThetaBand v * v ^ (-2 : ℝ) *
        Real.cos (2 * Real.pi * (T * y) * v)) := by
    intro v hv
    rw [Set.uIcc_of_le (by norm_num)] at hv
    have hv0 : 0 ≤ v := by linarith [hv.1]
    have hTv : T * v / T = v := by field_simp
    have hpow : (T * v) ^ (-2 : ℝ) =
        (T ^ 2)⁻¹ * v ^ (-2 : ℝ) := by
      rw [Real.mul_rpow hT.le hv0, Real.rpow_neg hT.le,
        show (2 : ℝ) = ((2 : ℕ) : ℝ) by norm_num, Real.rpow_natCast]
    simp only [hf, highBandWeight]
    rw [hTv, hpow]
    have hphase : 2 * Real.pi * (T * v) * y =
        2 * Real.pi * (T * y) * v := by ring
    rw [hphase]
    ring
  have hk : highBandKernel (T * y) =
      ∫ v in (2 / 3 : ℝ)..2, highThetaBand v * v ^ (-2 : ℝ) *
        Real.cos (2 * Real.pi * (T * y) * v) := rfl
  rw [hsplit, hz1, hz2, hmid, intervalIntegral.integral_congr hpt,
    intervalIntegral.integral_const_mul, ← hk]
  field_simp
  ring

/-- The scaled Poisson identity for the active telescoping band. -/
theorem poisson_highBandWeight (T : ℝ) (hT : 0 < T) (m M : ℕ)
    (hm1 : 1 ≤ m) (hmT : (m : ℝ) ≤ 2 * T / 3)
    (hMT : 2 * T ≤ (M : ℝ)) (x : ℝ) :
    HasSum
      (fun k : ℕ => T⁻¹ * highBandKernel (T * (x + ((k : ℝ) + 1)))
        + T⁻¹ * highBandKernel (T * (x - ((k : ℝ) + 1))))
      (∑ n ∈ Finset.Ioc m M,
        highBandWeight T (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)
        - T⁻¹ * highBandKernel (T * x)) := by
  have hmM : m ≤ M := by
    have : (m : ℝ) ≤ M := by linarith
    exact_mod_cast this
  have h := poisson_band_identity (highBandWeight T)
    (highBandWeight_contDiffOn T hT) (highBandWeight_continuous T hT)
    m M hm1 hmM
    (fun t ht => highBandWeight_zero_of_le T hT t (le_trans ht hmT))
    (fun t ht => highBandWeight_zero_of_ge T hT t (le_trans hMT ht)) x
  rw [bandCos_highBandWeight T hT m M hmT hMT x] at h
  have hfun :
      (fun k : ℕ =>
        bandCos (highBandWeight T) m M (x + ((k : ℝ) + 1))
          + bandCos (highBandWeight T) m M (x - ((k : ℝ) + 1))) =
      fun k : ℕ =>
        T⁻¹ * highBandKernel (T * (x + ((k : ℝ) + 1)))
          + T⁻¹ * highBandKernel (T * (x - ((k : ℝ) + 1))) := by
    funext k
    rw [bandCos_highBandWeight T hT m M hmT hMT,
      bandCos_highBandWeight T hT m M hmT hMT]
  rw [hfun] at h
  exact h


end ThreeTen
end DirichletDivisor
