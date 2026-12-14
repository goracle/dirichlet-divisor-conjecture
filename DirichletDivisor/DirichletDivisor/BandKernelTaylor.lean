import DirichletDivisor.BandNearContinuity
import DirichletDivisor.ThreeTen.ReciprocalMomentTable

set_option linter.style.whitespace false

open MeasureTheory

namespace DirichletDivisor
namespace ThreeTen

/-- Smooth, globally continuous version of the kernel weight `ρ(u)/u` (agrees on `[1,2]`). -/
noncomputable def dilW (u : ℝ) : ℝ := rhoBump u * (max u 1)⁻¹

theorem dilW_continuous : Continuous dilW := by
  unfold dilW
  have h1 : Continuous fun u : ℝ => (max u 1)⁻¹ := by
    apply Continuous.inv₀ (continuous_id.max continuous_const)
    intro u
    exact (lt_of_lt_of_le one_pos (le_max_right u 1)).ne'
  exact rhoBump_contDiff.continuous.mul h1

theorem dilW_nonneg (u : ℝ) : 0 ≤ dilW u := by
  unfold dilW
  have h1 : 0 ≤ rhoBump u := by
    unfold rhoBump
    have := eta_nonneg (2 * u - 3)
    linarith
  have h2 : 0 < max u 1 := lt_of_lt_of_le one_pos (le_max_right u 1)
  exact mul_nonneg h1 (inv_nonneg.2 h2.le)

theorem dilW_le_rho (u : ℝ) (hu : 1 ≤ u) : dilW u ≤ rhoBump u := by
  unfold dilW
  have h1 : 0 ≤ rhoBump u := by
    unfold rhoBump
    have := eta_nonneg (2 * u - 3)
    linarith
  rw [max_eq_left hu]
  have : u⁻¹ ≤ 1 := inv_le_one_of_one_le₀ hu
  calc rhoBump u * u⁻¹ ≤ rhoBump u * 1 := mul_le_mul_of_nonneg_left this h1
    _ = rhoBump u := mul_one _

theorem dilKernel_eq_W (ζ : ℝ) :
    dilKernel ζ = ∫ u in (1 : ℝ)..2, dilW u * Real.cos (2 * Real.pi * ζ * u) := by
  unfold dilKernel
  apply intervalIntegral.integral_congr
  intro u hu
  rw [Set.uIcc_of_le (by norm_num)] at hu
  simp only [dilW]
  rw [max_eq_left hu.1, Real.rpow_neg_one]

/-- Moments of the kernel weight: the precomputed table of the `κ` evaluator. -/
noncomputable def dilMom (m : ℕ) : ℝ := ∫ u in (1 : ℝ)..2, dilW u * u ^ m

/-- Taylor polynomial (in `ζ`) of the kernel, with `n` terms. -/
noncomputable def dilTaylor (n : ℕ) (ζ : ℝ) : ℝ :=
  ∑ m ∈ Finset.range n,
    ((2 * Real.pi * Complex.I * (ζ : ℂ)) ^ m / (m.factorial : ℂ)).re * dilMom m

theorem bandTaylor_norm_two_pi_I (x : ℝ) : ‖2 * (Real.pi : ℂ) * Complex.I * (x : ℂ)‖ = 2 * Real.pi * |x| := by
  rw [norm_mul, norm_mul, norm_mul]
  simp [abs_of_pos Real.pi_pos]

/-- Pointwise Taylor bound for the cosine at `ζ u`, `1 ≤ u ≤ 2`. -/
theorem cos_sub_taylor_le (n : ℕ) (ζ u : ℝ) (hu1 : 1 ≤ u) (hu2 : u ≤ 2)
    (hζ : 4 * Real.pi * |ζ| / ((n : ℝ) + 1) ≤ 1 / 2) :
    |Real.cos (2 * Real.pi * ζ * u)
        - ∑ m ∈ Finset.range n,
            ((2 * Real.pi * Complex.I * (ζ : ℂ)) ^ m / (m.factorial : ℂ)).re * u ^ m|
      ≤ (4 * Real.pi * |ζ|) ^ n / (n.factorial : ℝ) * 2 := by
  have hpi := Real.pi_pos
  have hnorm : ‖2 * (Real.pi : ℂ) * Complex.I * ((ζ * u : ℝ) : ℂ)‖ = 2 * Real.pi * |ζ * u| :=
    bandTaylor_norm_two_pi_I (ζ * u)
  have habs : |ζ * u| ≤ 2 * |ζ| := by
    rw [abs_mul, abs_of_nonneg (by linarith : (0 : ℝ) ≤ u)]
    nlinarith [abs_nonneg ζ]
  have hr : ‖2 * (Real.pi : ℂ) * Complex.I * ((ζ * u : ℝ) : ℂ)‖ ≤ 4 * Real.pi * |ζ| := by
    rw [hnorm]
    nlinarith
  have hratio : ‖2 * (Real.pi : ℂ) * Complex.I * ((ζ * u : ℝ) : ℂ)‖ / ((n.succ : ℕ) : ℝ) ≤ 1 / 2 := by
    have hpos : (0 : ℝ) < ((n.succ : ℕ) : ℝ) := by positivity
    have : ((n.succ : ℕ) : ℝ) = (n : ℝ) + 1 := by push_cast; ring
    rw [this]
    refine le_trans (div_le_div_of_nonneg_right hr (by positivity)) hζ
  have hT := norm_unitPhase_sub_taylor_le n (ζ * u) hratio
  have hpow : ‖2 * (Real.pi : ℂ) * Complex.I * ((ζ * u : ℝ) : ℂ)‖ ^ n ≤ (4 * Real.pi * |ζ|) ^ n :=
    pow_le_pow_left₀ (norm_nonneg _) hr n
  have hfac : (0 : ℝ) < (n.factorial : ℝ) := by exact_mod_cast Nat.factorial_pos n
  have hB : ‖unitPhase (ζ * u) - unitPhaseTaylor n (ζ * u)‖
      ≤ (4 * Real.pi * |ζ|) ^ n / (n.factorial : ℝ) * 2 := by
    refine hT.trans ?_
    exact mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_right hpow hfac.le) (by norm_num)
  -- real part identification
  have hre1 : (unitPhase (ζ * u)).re = Real.cos (2 * Real.pi * ζ * u) := by
    unfold unitPhase
    have : (2 * (Real.pi : ℂ) * Complex.I * ((ζ * u : ℝ) : ℂ))
        = ((2 * Real.pi * ζ * u : ℝ) : ℂ) * Complex.I := by
      push_cast; ring
    rw [this, Complex.exp_ofReal_mul_I_re]
  have hre2 : (unitPhaseTaylor n (ζ * u)).re
      = ∑ m ∈ Finset.range n,
          ((2 * Real.pi * Complex.I * (ζ : ℂ)) ^ m / (m.factorial : ℂ)).re * u ^ m := by
    unfold unitPhaseTaylor
    rw [Complex.re_sum]
    apply Finset.sum_congr rfl
    intro m _
    have : (2 * (Real.pi : ℂ) * Complex.I * ((ζ * u : ℝ) : ℂ)) ^ m / (m.factorial : ℂ)
        = ((2 * Real.pi * Complex.I * (ζ : ℂ)) ^ m / (m.factorial : ℂ)) * ((u ^ m : ℝ) : ℂ) := by
      push_cast
      rw [show (2 * (Real.pi : ℂ) * Complex.I * ((ζ : ℂ) * (u : ℂ))) =
        (2 * (Real.pi : ℂ) * Complex.I * (ζ : ℂ)) * (u : ℂ) by ring, mul_pow]
      ring
    rw [this]
    first
      | exact Complex.re_mul_ofReal _ _
      | simp [Complex.mul_re]
  rw [← hre1, ← hre2, ← Complex.sub_re]
  exact (Complex.abs_re_le_norm _).trans hB

/-- **Taylor truncation of the kernel.**  For `4π|ζ|/(n+1) ≤ 1/2`,
`|dilKernel ζ − dilTaylor n ζ| ≤ 2 (4π|ζ|)^n / n!`.  With `|ζ| ≤ Z = polylog` and
`n ≈ 8π Z + B ln N` this is `≤ N^{-B}`: the `κ` evaluator costs `n` terms given the moments. -/
theorem dilKernel_taylor_le (n : ℕ) (ζ : ℝ)
    (hζ : 4 * Real.pi * |ζ| / ((n : ℝ) + 1) ≤ 1 / 2) :
    |dilKernel ζ - dilTaylor n ζ| ≤ (4 * Real.pi * |ζ|) ^ n / (n.factorial : ℝ) * 2 := by
  set B : ℝ := (4 * Real.pi * |ζ|) ^ n / (n.factorial : ℝ) * 2 with hBdef
  have hcont : ∀ m : ℕ, Continuous fun u : ℝ => dilW u * u ^ m :=
    fun m => dilW_continuous.mul (continuous_pow m)
  have hpoly : dilTaylor n ζ = ∫ u in (1 : ℝ)..2,
      dilW u * ∑ m ∈ Finset.range n,
        ((2 * Real.pi * Complex.I * (ζ : ℂ)) ^ m / (m.factorial : ℂ)).re * u ^ m := by
    have e1 : ∀ u : ℝ, dilW u * ∑ m ∈ Finset.range n,
        ((2 * Real.pi * Complex.I * (ζ : ℂ)) ^ m / (m.factorial : ℂ)).re * u ^ m
        = ∑ m ∈ Finset.range n,
          ((2 * Real.pi * Complex.I * (ζ : ℂ)) ^ m / (m.factorial : ℂ)).re * (dilW u * u ^ m) := by
      intro u
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro m _
      ring
    have hfs : ∫ u in (1 : ℝ)..2, ∑ m ∈ Finset.range n,
          ((2 * Real.pi * Complex.I * (ζ : ℂ)) ^ m / (m.factorial : ℂ)).re * (dilW u * u ^ m)
        = ∑ m ∈ Finset.range n, ∫ u in (1 : ℝ)..2,
          ((2 * Real.pi * Complex.I * (ζ : ℂ)) ^ m / (m.factorial : ℂ)).re * (dilW u * u ^ m) := by
      first
        | exact intervalIntegral.integral_finsetSum
            (fun m _ => (continuous_const.mul (hcont m)).intervalIntegrable _ _)
        | exact intervalIntegral.integral_finset_sum
            (fun m _ => (continuous_const.mul (hcont m)).intervalIntegrable _ _)
    rw [intervalIntegral.integral_congr (fun u _ => e1 u), hfs]
    unfold dilTaylor dilMom
    apply Finset.sum_congr rfl
    intro m _
    rw [intervalIntegral.integral_const_mul]
  have hcosint : IntervalIntegrable (fun u : ℝ => dilW u * Real.cos (2 * Real.pi * ζ * u))
      volume 1 2 :=
    (dilW_continuous.mul (by fun_prop)).intervalIntegrable _ _
  have hpolyint : IntervalIntegrable (fun u : ℝ => dilW u * ∑ m ∈ Finset.range n,
        ((2 * Real.pi * Complex.I * (ζ : ℂ)) ^ m / (m.factorial : ℂ)).re * u ^ m) volume 1 2 :=
    (by
      have hc : Continuous fun u : ℝ => ∑ m ∈ Finset.range n,
          ((2 * Real.pi * Complex.I * (ζ : ℂ)) ^ m / (m.factorial : ℂ)).re * u ^ m := by
        first
          | exact continuous_finset_sum _ (fun m _ => continuous_const.mul (continuous_pow m))
          | exact continuous_finsetSum _ (fun m _ => continuous_const.mul (continuous_pow m))
      exact (dilW_continuous.mul hc).intervalIntegrable _ _)
  rw [dilKernel_eq_W, hpoly, ← intervalIntegral.integral_sub hcosint hpolyint]
  have hrho : ∫ u in (1 : ℝ)..2, rhoBump u * B = B := by
    rw [intervalIntegral.integral_mul_const, rhoBump_integral, thetaCut_eq_one 1 le_rfl,
      thetaCut_eq_zero 2 le_rfl]
    ring
  have hbd := intervalIntegral.norm_integral_le_of_norm_le (a := (1 : ℝ)) (b := 2)
    (f := fun u : ℝ => dilW u * Real.cos (2 * Real.pi * ζ * u)
      - dilW u * ∑ m ∈ Finset.range n,
        ((2 * Real.pi * Complex.I * (ζ : ℂ)) ^ m / (m.factorial : ℂ)).re * u ^ m)
    (g := fun u : ℝ => rhoBump u * B) (by norm_num)
    (MeasureTheory.ae_of_all _ (fun u hu => by
      obtain ⟨hu1, hu2⟩ := hu
      rw [Real.norm_eq_abs, ← mul_sub, abs_mul, abs_of_nonneg (dilW_nonneg u)]
      have hb := cos_sub_taylor_le n ζ u hu1.le hu2 hζ
      have hB0 : 0 ≤ B := by rw [hBdef]; positivity
      calc dilW u * |Real.cos (2 * Real.pi * ζ * u) - ∑ m ∈ Finset.range n,
              ((2 * Real.pi * Complex.I * (ζ : ℂ)) ^ m / (m.factorial : ℂ)).re * u ^ m|
          ≤ dilW u * B := mul_le_mul_of_nonneg_left hb (dilW_nonneg u)
        _ ≤ rhoBump u * B := mul_le_mul_of_nonneg_right (dilW_le_rho u hu1.le) hB0))
    (show IntervalIntegrable (fun u : ℝ => rhoBump u * B) volume 1 2 from
      (rhoBump_contDiff.continuous.mul continuous_const).intervalIntegrable _ _)
  rw [hrho, Real.norm_eq_abs] at hbd
  exact hbd

end ThreeTen
end DirichletDivisor
