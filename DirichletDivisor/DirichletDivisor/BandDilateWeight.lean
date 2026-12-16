module
public import DirichletDivisor.BandDilate
public import DirichletDivisor.BandWeight
public import DirichletDivisor.DualBandTail


@[expose] public section
set_option linter.style.whitespace false

open MeasureTheory

namespace DirichletDivisor
namespace ThreeTen

/-! # Dilated-bump weights `wd R t = ρ(t/R) t⁻¹` and their Poisson / dual-tail bound

`wd R` is supported in `[R, 2R]`, `C²` on `t > 0`, and `bandCos (wd R) m M y = dilKernel (R y)`.
The partition band `ψ(t/T) t⁻²` is an average of `T⁻¹ wd (T/s)` over `s ∈ [1/2, 1]`. -/

theorem rhoBump_zero_of_le (u : ℝ) (hu : u ≤ 1) : rhoBump u = 0 := by
  unfold rhoBump
  rw [eta_eq_zero _ (by rw [abs_of_nonpos (by linarith)]; linarith), mul_zero]

theorem rhoBump_zero_of_ge (u : ℝ) (hu : 2 ≤ u) : rhoBump u = 0 := by
  unfold rhoBump
  rw [eta_eq_zero _ (by rw [abs_of_nonneg (by linarith)]; linarith), mul_zero]

theorem rhoBump_contDiff : ContDiff ℝ 2 rhoBump := by
  unfold rhoBump
  exact contDiff_const.mul (eta_contDiff.comp (by fun_prop))

/-- The dilated weight. -/
noncomputable def wd (R t : ℝ) : ℝ := rhoBump (t / R) * t ^ (-1 : ℝ)

theorem wd_zero_of_le (R : ℝ) (hR : 0 < R) (t : ℝ) (ht : t ≤ R) : wd R t = 0 := by
  unfold wd
  rw [rhoBump_zero_of_le _ (by rw [div_le_one hR]; exact ht), zero_mul]

theorem wd_zero_of_ge (R : ℝ) (hR : 0 < R) (t : ℝ) (ht : 2 * R ≤ t) : wd R t = 0 := by
  unfold wd
  rw [rhoBump_zero_of_ge _ (by rw [le_div_iff₀ hR]; linarith), zero_mul]

theorem wd_contDiffOn (R : ℝ) (hR : 0 < R) : ContDiffOn ℝ 2 (wd R) (Set.Ioi 0) := by
  unfold wd
  have h1 : ContDiff ℝ 2 (fun t : ℝ => rhoBump (t / R)) :=
    rhoBump_contDiff.comp (by fun_prop)
  exact h1.contDiffOn.mul
    (ContDiffOn.rpow_const_of_ne contDiff_id.contDiffOn (fun x hx => hx.ne'))

theorem wd_continuous (R : ℝ) (hR : 0 < R) : Continuous (wd R) := by
  rw [continuous_iff_continuousAt]
  intro t
  by_cases ht : 0 < t
  · exact (wd_contDiffOn R hR).continuousOn.continuousAt (Ioi_mem_nhds ht)
  · have hlt : t < R := by
      have := not_lt.mp ht
      linarith
    have hev : wd R =ᶠ[nhds t] fun _ => (0 : ℝ) := by
      filter_upwards [Iio_mem_nhds hlt] with u hu
      exact wd_zero_of_le R hR u (le_of_lt hu)
    exact continuousAt_const.congr hev.symm

/-- Scaling: `bandCos (wd R) m M y = dilKernel (R y)` once `[m, M] ⊇ [R, 2R]`. -/
theorem bandCos_wd (R : ℝ) (hR : 0 < R) (m M : ℕ) (hm : (m : ℝ) ≤ R) (hM : 2 * R ≤ (M : ℝ))
    (y : ℝ) : bandCos (wd R) m M y = dilKernel (R * y) := by
  unfold bandCos
  set f : ℝ → ℝ := fun t => wd R t * Real.cos (2 * Real.pi * t * y) with hf
  have hfc : Continuous f := (wd_continuous R hR).mul (by fun_prop)
  have hint : ∀ a b : ℝ, IntervalIntegrable f volume a b := fun a b =>
    hfc.intervalIntegrable a b
  have hsplit : ∫ t in (m : ℝ)..M, f t
      = (∫ t in (m : ℝ)..R, f t) + (∫ t in R..(2 * R), f t)
        + ∫ t in (2 * R)..(M : ℝ), f t := by
    rw [intervalIntegral.integral_add_adjacent_intervals (hint _ _) (hint _ _),
      intervalIntegral.integral_add_adjacent_intervals (hint _ _) (hint _ _)]
  have hz1 : ∫ t in (m : ℝ)..R, f t = 0 := by
    have : ∀ t ∈ Set.uIcc (m : ℝ) R, f t = 0 := by
      intro t ht
      rw [Set.uIcc_of_le hm] at ht
      simp only [hf]
      rw [wd_zero_of_le R hR t ht.2, zero_mul]
    rw [intervalIntegral.integral_congr this]
    simp
  have hz2 : ∫ t in (2 * R)..(M : ℝ), f t = 0 := by
    have : ∀ t ∈ Set.uIcc (2 * R) (M : ℝ), f t = 0 := by
      intro t ht
      rw [Set.uIcc_of_le hM] at ht
      simp only [hf]
      rw [wd_zero_of_ge R hR t ht.1, zero_mul]
    rw [intervalIntegral.integral_congr this]
    simp
  have hcomp := intervalIntegral.integral_comp_mul_left (f := f) (a := (1 : ℝ)) (b := 2)
    (c := R) hR.ne'
  rw [show R * (1 : ℝ) = R by ring, show R * (2 : ℝ) = 2 * R by ring, smul_eq_mul] at hcomp
  have hmid : ∫ t in R..(2 * R), f t = R * ∫ v in (1 : ℝ)..2, f (R * v) := by
    rw [hcomp]
    field_simp
  have hpt : ∀ v ∈ Set.uIcc (1 : ℝ) 2, f (R * v) =
      R⁻¹ * (rhoBump v * v ^ (-1 : ℝ) * Real.cos (2 * Real.pi * (R * y) * v)) := by
    intro v hv
    rw [Set.uIcc_of_le (by norm_num)] at hv
    have hv0 : 0 ≤ v := by linarith [hv.1]
    have hRv : R * v / R = v := by field_simp
    have hpow : (R * v) ^ (-1 : ℝ) = R⁻¹ * v ^ (-1 : ℝ) := by
      rw [Real.mul_rpow hR.le hv0]
      simp only [Real.rpow_neg_one]
    simp only [hf, wd]
    rw [hRv, hpow]
    have : 2 * Real.pi * (R * v) * y = 2 * Real.pi * (R * y) * v := by ring
    rw [this]
    ring
  have hk : dilKernel (R * y) = ∫ v in (1 : ℝ)..2, rhoBump v * v ^ (-1 : ℝ) *
      Real.cos (2 * Real.pi * (R * y) * v) := rfl
  rw [hsplit, hz1, hz2, hmid, intervalIntegral.integral_congr hpt,
    intervalIntegral.integral_const_mul, ← hk]
  field_simp
  ring

/-- Poisson identity for one dilated bump. -/
theorem poisson_wd (R : ℝ) (hR : 0 < R) (m M : ℕ) (hm1 : 1 ≤ m)
    (hmR : (m : ℝ) ≤ R) (hMR : 2 * R ≤ (M : ℝ)) (x : ℝ) :
    HasSum
      (fun k : ℕ => dilKernel (R * (x + ((k : ℝ) + 1))) + dilKernel (R * (x - ((k : ℝ) + 1))))
      (∑ n ∈ Finset.Ioc m M, wd R (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)
        - dilKernel (R * x)) := by
  have hmM : m ≤ M := by
    have : (m : ℝ) ≤ M := by linarith
    exact_mod_cast this
  have h := poisson_band_identity (wd R) (wd_contDiffOn R hR) (wd_continuous R hR) m M hm1 hmM
    (fun t ht => wd_zero_of_le R hR t (le_trans ht hmR))
    (fun t ht => wd_zero_of_ge R hR t (le_trans hMR ht)) x
  rw [bandCos_wd R hR m M hmR hMR x] at h
  have hfun : (fun k : ℕ => bandCos (wd R) m M (x + ((k : ℝ) + 1))
        + bandCos (wd R) m M (x - ((k : ℝ) + 1)))
      = fun k : ℕ => dilKernel (R * (x + ((k : ℝ) + 1)))
        + dilKernel (R * (x - ((k : ℝ) + 1))) := by
    funext k
    rw [bandCos_wd R hR m M hmR hMR, bandCos_wd R hR m M hmR hMR]
  rw [hfun] at h
  exact h

/-- One dilated bump: the cosine sum equals the central dual term up to exponentially small tails
(`0 ≤ x ≤ 1/2`, `R ≥ 1`). -/
theorem wd_cos_sum_sub_central_le (R : ℝ) (hR : 1 ≤ R) (m M : ℕ) (hm1 : 1 ≤ m)
    (hmR : (m : ℝ) ≤ R) (hMR : 2 * R ≤ (M : ℝ)) (x : ℝ) (hx0 : 0 ≤ x) (hx1 : x ≤ 1 / 2) :
    |∑ n ∈ Finset.Ioc m M, wd R (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)
        - dilKernel (R * x)| ≤
      dilK * (Real.exp (-((dilC / 2) * Real.sqrt R)) * (1 + 768 / dilC ^ 4))
      + 2 * dilK * (Real.exp (-(dilC * Real.sqrt (R * x)))
          + Real.exp (-((dilC / 2) * Real.sqrt (R / 2))) * (1 + 768 / dilC ^ 4)) := by
  have hR0 : 0 < R := by linarith
  have hS := poisson_wd R hR0 m M hm1 hmR hMR x
  have hlim := hS.tendsto_sum_nat
  refine le_of_tendsto' hlim.abs (fun n => ?_)
  have hplus := dual_plus_tail dilK dilC R x dilKernel dilKernel_decay dilK_nonneg
    dilC_pos hR hx0 n
  have hminus := dual_minus_tail dilK dilC R x dilKernel dilKernel_decay dilK_nonneg
    dilC_pos hR 0 (by simpa [abs_of_nonneg hx0] using hx1) n
  simp only [Int.cast_zero, sub_zero, abs_of_nonneg hx0] at hminus
  calc |∑ k ∈ Finset.range n,
        (dilKernel (R * (x + ((k : ℝ) + 1))) + dilKernel (R * (x - ((k : ℝ) + 1))))|
      ≤ ∑ k ∈ Finset.range n,
        |dilKernel (R * (x + ((k : ℝ) + 1))) + dilKernel (R * (x - ((k : ℝ) + 1)))| :=
        Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ k ∈ Finset.range n,
        (|dilKernel (R * (x + ((k : ℝ) + 1)))| + |dilKernel (R * (x - ((k : ℝ) + 1)))|) :=
        Finset.sum_le_sum (fun k _ => abs_add_le _ _)
    _ = ∑ k ∈ Finset.range n, |dilKernel (R * (x + ((k : ℝ) + 1)))| +
        ∑ k ∈ Finset.range n, |dilKernel (R * (x - ((k : ℝ) + 1)))| := Finset.sum_add_distrib
    _ ≤ _ := add_le_add hplus hminus

end ThreeTen
end DirichletDivisor
