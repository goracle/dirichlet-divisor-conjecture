module

public import DirichletDivisor.FrequencyLocalized.BandKernel
public import DirichletDivisor.FrequencyLocalized.BandPoisson

@[expose] public section

set_option linter.style.whitespace false

open MeasureTheory

namespace DirichletDivisor
namespace ThreeTen

/-! # The scaled band weight `w_T(t) = η((t/T − 4/3)·3/2) · t⁻²`

Supported on `[2T/3, 2T]`.  `bandCos w_T m M y = T⁻¹ κ(T y)` (scaling), hence the Poisson dual
terms are `T⁻¹ κ(T(x ± k))`, which decay like `exp(-2√(2T|x ± k|/3))`. -/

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

theorem bandWeight_contDiffOn (T : ℝ) (hT : 0 < T) :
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

end ThreeTen
end DirichletDivisor
