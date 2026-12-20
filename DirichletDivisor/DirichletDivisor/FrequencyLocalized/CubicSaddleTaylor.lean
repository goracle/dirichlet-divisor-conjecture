module

public import DirichletDivisor.FrequencyLocalized.CubicSaddleBound

@[expose] public section

set_option linter.style.whitespace false

/-!
# Taylor step for the perturbed Gaussian on the ray (Hiary Lemma 5.5; WP C7)

On the ray `y = r uRot` the integrand factors as `(r u)^i e^{-2πβ r²} exp(z r³)` with
`z = 2π i c u³`, `‖z‖ = 2π|c|`.  Replacing `exp(z r³)` by its degree-`n-1` Taylor polynomial gives
the polynomial-weighted Gaussian integrand `saddleTaylorPoly`, whose integrals are explicit
Gaussian moments.  Main result `saddle_main_bound`:

  `‖∫_0^K y^i e(c y³ - β y²) dy - uRot ∫_0^T saddleTaylorPoly‖
      ≤ ∫_T^R r^i e^{-πβ r²} + (2K)^i/(2πβK)
        + ∫_0^T r^i e^{-2πβ r²} (2π|c|r³)^n (n+1)/(n! n)`,

for `K = R√2/2`, `T ≤ R`, `|c| R ≤ β/3`, `2π|c|T³ ≤ 1`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- The Taylor-polynomial replacement of the integrand on the ray. -/
noncomputable def saddleTaylorPoly (i : ℕ) (c β : ℝ) (n : ℕ) (r : ℝ) : ℂ :=
  ((r : ℂ) * uRot) ^ i * ((Real.exp (-(2 * Real.pi * β * r ^ 2)) : ℝ) : ℂ) *
    ∑ m ∈ Finset.range n,
      (2 * (Real.pi : ℂ) * Complex.I * (c : ℂ) * uRot ^ 3 * (r : ℂ) ^ 3) ^ m /
        (m.factorial : ℂ)

theorem saddle_ray_factor (i : ℕ) (c β r : ℝ) :
    saddleIntegrand i c β ((r : ℂ) * uRot) =
      ((r : ℂ) * uRot) ^ i * ((Real.exp (-(2 * Real.pi * β * r ^ 2)) : ℝ) : ℂ) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (c : ℂ) * uRot ^ 3 * (r : ℂ) ^ 3) := by
  have hAB : 2 * (Real.pi : ℂ) * Complex.I *
      ((c : ℂ) * ((r : ℂ) * uRot) ^ 3 - (β : ℂ) * ((r : ℂ) * uRot) ^ 2) =
      ((-(2 * Real.pi * β * r ^ 2) : ℝ) : ℂ) +
        2 * (Real.pi : ℂ) * Complex.I * (c : ℂ) * uRot ^ 3 * (r : ℂ) ^ 3 := by
    push_cast
    linear_combination (-2 * (Real.pi : ℂ) * Complex.I * (β : ℂ) * (r : ℂ) ^ 2) * uRot_sq +
      (2 * (Real.pi : ℂ) * (β : ℂ) * (r : ℂ) ^ 2) * Complex.I_sq
  unfold saddleIntegrand
  rw [mul_assoc (((r : ℂ) * uRot) ^ i), Complex.ofReal_exp, ← Complex.exp_add, ← hAB]

theorem saddle_z_norm (c r : ℝ) (hr : 0 ≤ r) :
    ‖2 * (Real.pi : ℂ) * Complex.I * (c : ℂ) * uRot ^ 3 * (r : ℂ) ^ 3‖ =
      2 * Real.pi * |c| * r ^ 3 := by
  simp only [norm_mul, norm_pow, uRot_norm, Complex.norm_real, Complex.norm_I,
    Real.norm_eq_abs, abs_of_nonneg hr, abs_of_pos Real.pi_pos]
  simp
  try ring

theorem saddle_taylor_pt (i : ℕ) (c β r : ℝ) (n : ℕ) (hn : 0 < n) (hr : 0 ≤ r)
    (hz : 2 * Real.pi * |c| * r ^ 3 ≤ 1) :
    ‖saddleIntegrand i c β ((r : ℂ) * uRot) - saddleTaylorPoly i c β n r‖ ≤
      r ^ i * Real.exp (-(2 * Real.pi * β * r ^ 2)) *
        ((2 * Real.pi * |c| * r ^ 3) ^ n * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹)) := by
  have hdiff : saddleIntegrand i c β ((r : ℂ) * uRot) - saddleTaylorPoly i c β n r =
      (((r : ℂ) * uRot) ^ i * ((Real.exp (-(2 * Real.pi * β * r ^ 2)) : ℝ) : ℂ)) *
        (Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (c : ℂ) * uRot ^ 3 * (r : ℂ) ^ 3) -
          ∑ m ∈ Finset.range n,
            (2 * (Real.pi : ℂ) * Complex.I * (c : ℂ) * uRot ^ 3 * (r : ℂ) ^ 3) ^ m /
              (m.factorial : ℂ)) := by
    rw [saddle_ray_factor]
    unfold saddleTaylorPoly
    ring
  have hzn := saddle_z_norm c r hr
  have hx : ‖2 * (Real.pi : ℂ) * Complex.I * (c : ℂ) * uRot ^ 3 * (r : ℂ) ^ 3‖ ≤ 1 := by
    rw [hzn]; exact hz
  have hb := Complex.exp_bound hx hn
  rw [hzn] at hb
  rw [hdiff, norm_mul]
  have hA : ‖((r : ℂ) * uRot) ^ i * ((Real.exp (-(2 * Real.pi * β * r ^ 2)) : ℝ) : ℂ)‖ =
      r ^ i * Real.exp (-(2 * Real.pi * β * r ^ 2)) := by
    rw [norm_mul, norm_pow, norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg hr,
      uRot_norm, mul_one, Complex.norm_real, Real.norm_eq_abs,
      abs_of_pos (Real.exp_pos _)]
  rw [hA]
  exact mul_le_mul_of_nonneg_left hb (by positivity)

theorem saddle_ray_continuous (i : ℕ) (c β : ℝ) :
    Continuous fun r : ℝ => saddleIntegrand i c β ((r : ℂ) * uRot) :=
  (saddleIntegrand_differentiable i c β).continuous.comp (by fun_prop)

theorem saddleTaylorPoly_continuous (i : ℕ) (c β : ℝ) (n : ℕ) :
    Continuous fun r : ℝ => saddleTaylorPoly i c β n r := by
  unfold saddleTaylorPoly
  refine ((by fun_prop : Continuous fun r : ℝ => ((r : ℂ) * uRot) ^ i).mul
    (by fun_prop : Continuous fun r : ℝ =>
      ((Real.exp (-(2 * Real.pi * β * r ^ 2)) : ℝ) : ℂ))).mul ?_
  first
    | fun_prop
    | exact continuous_finsetSum _ (fun m _ => by fun_prop)
    | exact continuous_finset_sum _ (fun m _ => by fun_prop)

/-- **Integrated Taylor step on `[0, T]`.** -/
theorem saddle_taylor_integral (i : ℕ) (c β T : ℝ) (n : ℕ) (hn : 0 < n) (hT : 0 ≤ T)
    (hz : 2 * Real.pi * |c| * T ^ 3 ≤ 1) :
    ‖uRot * (∫ r in (0 : ℝ)..T, saddleIntegrand i c β ((r : ℂ) * uRot)) -
        uRot * ∫ r in (0 : ℝ)..T, saddleTaylorPoly i c β n r‖ ≤
      ∫ r in (0 : ℝ)..T, r ^ i * Real.exp (-(2 * Real.pi * β * r ^ 2)) *
        ((2 * Real.pi * |c| * r ^ 3) ^ n * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹)) := by
  rw [← mul_sub, norm_mul, uRot_norm, one_mul,
    ← intervalIntegral.integral_sub
      ((saddle_ray_continuous i c β).intervalIntegrable _ _)
      ((saddleTaylorPoly_continuous i c β n).intervalIntegrable _ _)]
  have hcont : Continuous fun r : ℝ => r ^ i * Real.exp (-(2 * Real.pi * β * r ^ 2)) *
      ((2 * Real.pi * |c| * r ^ 3) ^ n * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹)) := by
    fun_prop
  refine intervalIntegral.norm_integral_le_of_norm_le hT (MeasureTheory.ae_of_all _ ?_)
    (hcont.intervalIntegrable _ _)
  intro r hr
  have hr0 : 0 ≤ r := hr.1.le
  have hrz : 2 * Real.pi * |c| * r ^ 3 ≤ 1 := by
    have : r ^ 3 ≤ T ^ 3 := pow_le_pow_left₀ hr0 hr.2 3
    have h2 : 0 ≤ 2 * Real.pi * |c| := by positivity
    nlinarith [mul_le_mul_of_nonneg_left this h2]
  exact saddle_taylor_pt i c β r n hn hr0 hrz

/-- **Main bound.**  Tail beyond `T` + closing segment + Taylor remainder. -/
theorem saddle_main_bound (i : ℕ) (c β R T : ℝ) (n : ℕ) (hn : 0 < n) (hβ : 0 < β)
    (hR : 0 < R) (hcR : |c| * R ≤ β / 3) (hT : 0 ≤ T) (hTR : T ≤ R)
    (hz : 2 * Real.pi * |c| * T ^ 3 ≤ 1) :
    ‖(∫ y in (0 : ℝ)..(R * (Real.sqrt 2 / 2)), saddleIntegrand i c β (y : ℂ)) -
        uRot * ∫ r in (0 : ℝ)..T, saddleTaylorPoly i c β n r‖ ≤
      (∫ r in T..R, r ^ i * Real.exp (-(Real.pi * β * r ^ 2))) +
        (2 * (R * (Real.sqrt 2 / 2))) ^ i /
          (2 * Real.pi * β * (R * (Real.sqrt 2 / 2))) +
        ∫ r in (0 : ℝ)..T, r ^ i * Real.exp (-(2 * Real.pi * β * r ^ 2)) *
          ((2 * Real.pi * |c| * r ^ 3) ^ n * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹)) := by
  have hs1 : Real.sqrt 2 / 2 ≤ 1 := by
    have h2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
    nlinarith [Real.sqrt_nonneg 2]
  have hcK : |c| * (R * (Real.sqrt 2 / 2)) ≤ β / 3 := by
    have : R * (Real.sqrt 2 / 2) ≤ R := by nlinarith
    nlinarith [mul_le_mul_of_nonneg_left this (abs_nonneg c)]
  have hV := saddle_vertical_le i c β R hβ hR hcK
  have hTay := saddle_taylor_integral i c β T n hn hT hz
  have hi1 : IntervalIntegrable (fun r : ℝ => saddleIntegrand i c β ((r : ℂ) * uRot))
      MeasureTheory.volume 0 T := (saddle_ray_continuous i c β).intervalIntegrable 0 T
  have hi2 : IntervalIntegrable (fun r : ℝ => saddleIntegrand i c β ((r : ℂ) * uRot))
      MeasureTheory.volume T R := (saddle_ray_continuous i c β).intervalIntegrable T R
  have hadj := intervalIntegral.integral_add_adjacent_intervals hi1 hi2
  have hTail : ‖uRot * ∫ r in T..R, saddleIntegrand i c β ((r : ℂ) * uRot)‖ ≤
      ∫ r in T..R, r ^ i * Real.exp (-(Real.pi * β * r ^ 2)) := by
    rw [norm_mul, uRot_norm, one_mul]
    have hcont : Continuous fun r : ℝ => r ^ i * Real.exp (-(Real.pi * β * r ^ 2)) := by
      fun_prop
    refine intervalIntegral.norm_integral_le_of_norm_le hTR (MeasureTheory.ae_of_all _ ?_)
      (hcont.intervalIntegrable _ _)
    intro r hr
    have hr0 : 0 ≤ r := le_trans hT hr.1.le
    have hcr : c * r ≤ β / 2 := by
      have h1 : c * r ≤ |c| * r := mul_le_mul_of_nonneg_right (le_abs_self c) hr0
      have h2 : |c| * r ≤ |c| * R := mul_le_mul_of_nonneg_left hr.2 (abs_nonneg c)
      linarith
    exact saddle_ray_norm_le i c β r hr0 hβ.le hcr
  rw [saddle_ray_decomposition i c β (R * (Real.sqrt 2 / 2)) R hR.ne']
  have e : uRot * (∫ r in (0 : ℝ)..R, saddleIntegrand i c β ((r : ℂ) * uRot)) +
        (∫ t in (0 : ℝ)..1,
          saddleIntegrand i c β (((R : ℂ) * uRot) + (t : ℂ) *
            (((R * (Real.sqrt 2 / 2) : ℝ) : ℂ) - ((R : ℂ) * uRot))) *
            (((R * (Real.sqrt 2 / 2) : ℝ) : ℂ) - ((R : ℂ) * uRot))) -
        uRot * ∫ r in (0 : ℝ)..T, saddleTaylorPoly i c β n r =
      (uRot * (∫ r in (0 : ℝ)..T, saddleIntegrand i c β ((r : ℂ) * uRot)) -
          uRot * ∫ r in (0 : ℝ)..T, saddleTaylorPoly i c β n r) +
        uRot * (∫ r in T..R, saddleIntegrand i c β ((r : ℂ) * uRot)) +
        ∫ t in (0 : ℝ)..1,
          saddleIntegrand i c β (((R : ℂ) * uRot) + (t : ℂ) *
            (((R * (Real.sqrt 2 / 2) : ℝ) : ℂ) - ((R : ℂ) * uRot))) *
            (((R * (Real.sqrt 2 / 2) : ℝ) : ℂ) - ((R : ℂ) * uRot)) := by
    rw [← hadj]
    ring
  rw [e]
  refine le_trans (norm_add_le _ _) ?_
  refine le_trans (add_le_add_right (norm_add_le _ _) _) ?_
  linarith [hTay, hTail, hV]

end ThreeTen
end DirichletDivisor
