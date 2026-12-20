module

public import DirichletDivisor.FrequencyLocalized.CubicSaddleFullMoments

@[expose] public section

set_option linter.style.whitespace false

/-!
# Core saddle error (Hiary Lemma 5.5; WP C7)

Combining `saddle_main_bound` with the full-moment replacement gives

`∫_0^K saddleIntegrand = Σ_{m<n} coeff_m · M_{i+3m} + error`

with four explicit error terms: the Gaussian tail beyond `T`, the closing
segment (the genuine endpoint contribution at `K`, which decays only like
`K^{i-1}/β` and is expanded separately), the Taylor remainder, and the moment
truncation.
-/

open MeasureTheory

namespace DirichletDivisor
namespace ThreeTen

theorem saddle_tail_a_le (i : ℕ) (β R T : ℝ) (hβ : 0 < β) (hT : 0 ≤ T) (hTR : T ≤ R) :
    (∫ r in T..R, r ^ i * Real.exp (-(Real.pi * β * r ^ 2))) ≤
      R ^ (i + 1) * Real.exp (-(Real.pi * β * T ^ 2)) := by
  have hpb : 0 ≤ Real.pi * β := mul_nonneg Real.pi_pos.le hβ.le
  have hcont : Continuous fun r : ℝ => r ^ i * Real.exp (-(Real.pi * β * r ^ 2)) := by
    fun_prop
  have hle : (∫ r in T..R, r ^ i * Real.exp (-(Real.pi * β * r ^ 2))) ≤
      ∫ r in T..R, R ^ i * Real.exp (-(Real.pi * β * T ^ 2)) := by
    apply intervalIntegral.integral_mono_on hTR (hcont.intervalIntegrable _ _)
      intervalIntegrable_const
    intro r hr
    have hr0 : 0 ≤ r := le_trans hT hr.1
    apply mul_le_mul (pow_le_pow_left₀ hr0 hr.2 i) _ (Real.exp_pos _).le (pow_nonneg (le_trans hr0 hr.2) i)
    apply Real.exp_le_exp.mpr
    have : T ^ 2 ≤ r ^ 2 := pow_le_pow_left₀ hT hr.1 2
    nlinarith [mul_le_mul_of_nonneg_left this hpb]
  refine hle.trans ?_
  rw [intervalIntegral.integral_const]
  simp only [smul_eq_mul]
  have hE := (Real.exp_pos (-(Real.pi * β * T ^ 2))).le
  have hRi : 0 ≤ R ^ i := pow_nonneg (le_trans hT hTR) i
  calc (R - T) * (R ^ i * Real.exp (-(Real.pi * β * T ^ 2)))
      ≤ R * (R ^ i * Real.exp (-(Real.pi * β * T ^ 2))) :=
        mul_le_mul_of_nonneg_right (by linarith) (mul_nonneg hRi hE)
    _ = R ^ (i + 1) * Real.exp (-(Real.pi * β * T ^ 2)) := by ring

theorem saddle_taylor_c_le (i : ℕ) (c β T : ℝ) (n : ℕ) (hβ : 0 < β) (hT : 0 ≤ T)
    (hz : 2 * Real.pi * |c| * T ^ 3 ≤ 1) :
    (∫ r in (0 : ℝ)..T, r ^ i * Real.exp (-(2 * Real.pi * β * r ^ 2)) *
        ((2 * Real.pi * |c| * r ^ 3) ^ n * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹))) ≤
      T ^ (i + 1) * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹) := by
  set C : ℝ := (n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹ with hCdef
  have hC : 0 ≤ C := by
    rw [hCdef]
    exact mul_nonneg (Nat.cast_nonneg _) (inv_nonneg.mpr (mul_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _)))
  have hcont : Continuous fun r : ℝ => r ^ i * Real.exp (-(2 * Real.pi * β * r ^ 2)) *
      ((2 * Real.pi * |c| * r ^ 3) ^ n * C) := by fun_prop
  have hA : 0 ≤ 2 * Real.pi * |c| :=
    mul_nonneg (mul_nonneg (by norm_num) Real.pi_pos.le) (abs_nonneg c)
  have hle : (∫ r in (0 : ℝ)..T, r ^ i * Real.exp (-(2 * Real.pi * β * r ^ 2)) *
        ((2 * Real.pi * |c| * r ^ 3) ^ n * C)) ≤ ∫ r in (0 : ℝ)..T, T ^ i * 1 * (1 * C) := by
    apply intervalIntegral.integral_mono_on hT (hcont.intervalIntegrable _ _)
      intervalIntegrable_const
    intro r hr
    have hr0 : 0 ≤ r := hr.1
    have h1 : r ^ i ≤ T ^ i := pow_le_pow_left₀ hr0 hr.2 i
    have hexp : 0 ≤ 2 * Real.pi * β * r ^ 2 :=
      mul_nonneg (mul_nonneg (mul_nonneg (by norm_num) Real.pi_pos.le) hβ.le) (sq_nonneg r)
    have h2 : Real.exp (-(2 * Real.pi * β * r ^ 2)) ≤ 1 :=
      Real.exp_le_one_iff.mpr (by linarith)
    have hbase0 : 0 ≤ 2 * Real.pi * |c| * r ^ 3 := mul_nonneg hA (pow_nonneg hr0 3)
    have hbase1 : 2 * Real.pi * |c| * r ^ 3 ≤ 1 :=
      le_trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hr0 hr.2 3) hA) hz
    have h3 : (2 * Real.pi * |c| * r ^ 3) ^ n ≤ 1 := pow_le_one₀ hbase0 hbase1
    exact mul_le_mul (mul_le_mul h1 h2 (Real.exp_pos _).le (pow_nonneg hT i))
      (mul_le_mul h3 le_rfl hC zero_le_one)
      (mul_nonneg (pow_nonneg hbase0 n) hC) (by positivity)
  refine hle.trans ?_
  rw [intervalIntegral.integral_const]
  simp only [smul_eq_mul]
  have : (T - 0) * (T ^ i * 1 * (1 * C)) = T ^ (i + 1) * C := by ring
  rw [this]

/-- **Core saddle error.** -/
theorem saddle_core_error (i : ℕ) (c β R T : ℝ) (n : ℕ) (hn : 0 < n) (hβ : 0 < β)
    (hR : 0 < R) (hcR : |c| * R ≤ β / 3) (hT : 0 < T) (hTR : T ≤ R)
    (hz : 2 * Real.pi * |c| * T ^ 3 ≤ 1) :
    ‖(∫ y in (0 : ℝ)..(R * (Real.sqrt 2 / 2)), saddleIntegrand i c β (y : ℂ)) -
        ∑ m ∈ Finset.range n, saddleMomentCoeff i c m *
          ((saddleFullMoment (2 * Real.pi * β) (i + 3 * m) : ℝ) : ℂ)‖ ≤
      R ^ (i + 1) * Real.exp (-(Real.pi * β * T ^ 2)) +
        (2 * (R * (Real.sqrt 2 / 2))) ^ i /
          (2 * Real.pi * β * (R * (Real.sqrt 2 / 2))) +
        T ^ (i + 1) * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹) +
        ∑ m ∈ Finset.range n, ‖saddleMomentCoeff i c m‖ *
          saddleTailBound (2 * Real.pi * β) T (i + 3 * m) := by
  have hmain := saddle_main_bound i c β R T n hn hβ hR hcR hT.le hTR hz
  have hpoly := saddle_poly_integral_eq i c β T n
  have hsum := saddle_moment_sum_error i c β T n hβ hT
  have ha := saddle_tail_a_le i β R T hβ hT.le hTR
  have hc := saddle_taylor_c_le i c β T n hβ hT.le hz
  have h2 : ‖uRot * (∫ r in (0 : ℝ)..T, saddleTaylorPoly i c β n r) -
      ∑ m ∈ Finset.range n, saddleMomentCoeff i c m *
        ((saddleFullMoment (2 * Real.pi * β) (i + 3 * m) : ℝ) : ℂ)‖ ≤
      ∑ m ∈ Finset.range n, ‖saddleMomentCoeff i c m‖ *
        saddleTailBound (2 * Real.pi * β) T (i + 3 * m) := by
    rw [hpoly]
    exact hsum
  have e : (∫ y in (0 : ℝ)..(R * (Real.sqrt 2 / 2)), saddleIntegrand i c β (y : ℂ)) -
        ∑ m ∈ Finset.range n, saddleMomentCoeff i c m *
          ((saddleFullMoment (2 * Real.pi * β) (i + 3 * m) : ℝ) : ℂ) =
      ((∫ y in (0 : ℝ)..(R * (Real.sqrt 2 / 2)), saddleIntegrand i c β (y : ℂ)) -
        uRot * (∫ r in (0 : ℝ)..T, saddleTaylorPoly i c β n r)) +
      (uRot * (∫ r in (0 : ℝ)..T, saddleTaylorPoly i c β n r) -
        ∑ m ∈ Finset.range n, saddleMomentCoeff i c m *
          ((saddleFullMoment (2 * Real.pi * β) (i + 3 * m) : ℝ) : ℂ)) := by ring
  rw [e]
  refine (norm_add_le _ _).trans ?_
  linarith

end ThreeTen
end DirichletDivisor
