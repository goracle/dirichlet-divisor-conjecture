module

public import DirichletDivisor.FrequencyLocalized.GaussianContourShift
public import DirichletDivisor.FrequencyLocalized.QuadFresnelLinear

@[expose] public section

set_option linter.style.whitespace false

/-!
# Exact rotated-ray formula for the half-line Fresnel value (route (B), brick 1)

For `q = -m < 0` the segment `[0, K]` of `e(qx - βx²)` is deformed to the ray `x = -i t`,
`0 ≤ t ≤ K`, on which the phase is `e^{-2π m t} e^{2πiβt²}`: exponentially decaying and no stationary
point.  The closing diagonal segment is bounded by `1/(π(m+βK)) + 2K e^{-πKm}`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem quadPhase_ray_down (q β r : ℝ) :
    quadPhase q β ((r : ℂ) * (-Complex.I)) =
      ((Real.exp (2 * Real.pi * q * r) : ℝ) : ℂ) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((β * r ^ 2 : ℝ) : ℂ)) := by
  unfold quadPhase
  rw [Complex.ofReal_exp, ← Complex.exp_add]
  congr 1
  push_cast
  have hI : Complex.I * Complex.I = -1 := Complex.I_mul_I
  linear_combination (-(2 * (Real.pi : ℂ) * (q : ℂ) * (r : ℂ) + 2 * (Real.pi : ℂ) * (β : ℂ) * (r : ℂ) ^ 2 * Complex.I)) * hI

/-- Pointwise size on the closing diagonal segment (`R = K`). -/
theorem quad_close_norm (m β K t : ℝ) (hK : 0 ≤ K) (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    ‖quadPhase (-m) β (((K : ℂ) * (-Complex.I)) + (t : ℂ) * ((K : ℂ) - ((K : ℂ) * (-Complex.I)))) *
        ((K : ℂ) - ((K : ℂ) * (-Complex.I)))‖ ≤
      2 * K * Real.exp (-(2 * Real.pi * K * (1 - t) * (m + 2 * β * t * K))) := by
  have hpt : ((K : ℂ) * (-Complex.I)) + (t : ℂ) * ((K : ℂ) - ((K : ℂ) * (-Complex.I))) =
      (⟨t * K, -(K * (1 - t))⟩ : ℂ) := by
    apply Complex.ext <;> simp <;> ring
  have hd : ((K : ℂ) - ((K : ℂ) * (-Complex.I))) = (K : ℂ) * (1 + Complex.I) := by ring
  rw [hpt, hd, norm_mul, quadPhase_norm, norm_mul, Complex.norm_real, Real.norm_eq_abs,
    abs_of_nonneg hK]
  have hn : ‖(1 + Complex.I : ℂ)‖ ≤ 2 := by
    rw [Complex.norm_def, Complex.normSq_apply]
    simp
    rw [Real.sqrt_le_left (by norm_num)]
    norm_num
  have hE : Real.exp (-(2 * Real.pi * (-m) * -(K * (1 - t))) + 4 * Real.pi * β * (t * K) * -(K * (1 - t))) =
      Real.exp (-(2 * Real.pi * K * (1 - t) * (m + 2 * β * t * K))) := by
    congr 1; ring
  rw [hE]
  have hex := Real.exp_pos (-(2 * Real.pi * K * (1 - t) * (m + 2 * β * t * K)))
  calc Real.exp _ * (K * ‖(1 + Complex.I : ℂ)‖) ≤ Real.exp _ * (K * 2) := by gcongr
    _ = _ := by ring

theorem exp_close_le (m β K t : ℝ) (hm : 0 < m) (hβ : 0 < β) (hK : 0 ≤ K) (ht0 : 0 ≤ t)
    (ht1 : t ≤ 1) :
    Real.exp (-(2 * Real.pi * K * (1 - t) * (m + 2 * β * t * K))) ≤
      Real.exp (-(2 * Real.pi * K * (m + β * K)) * (1 - t)) + Real.exp (-(Real.pi * K * m)) := by
  have h1 : 0 ≤ 1 - t := by linarith
  rcases le_or_gt (1 / 2) t with ht | ht
  · have : -(2 * Real.pi * K * (1 - t) * (m + 2 * β * t * K)) ≤
        -(2 * Real.pi * K * (m + β * K)) * (1 - t) := by
      have hh : 0 ≤ 2 * Real.pi * K * (1 - t) := by positivity
      nlinarith [mul_nonneg hh (by nlinarith [mul_nonneg hβ.le hK] : 0 ≤ β * K * (2 * t - 1))]
    have := Real.exp_le_exp.2 this
    linarith [Real.exp_pos (-(Real.pi * K * m))]
  · have : -(2 * Real.pi * K * (1 - t) * (m + 2 * β * t * K)) ≤ -(Real.pi * K * m) := by
      have hh : 0 ≤ Real.pi * K := by positivity
      nlinarith [mul_nonneg hh (mul_nonneg h1 (by positivity : 0 ≤ 2 * β * t * K)),
        mul_nonneg hh (mul_nonneg hm.le (by linarith : 0 ≤ 1 - 2 * t))]
    have := Real.exp_le_exp.2 this
    linarith [Real.exp_pos (-(2 * Real.pi * K * (m + β * K)) * (1 - t))]

theorem quad_close_integral_le (m β K : ℝ) (hm : 0 < m) (hβ : 0 < β) (hK : 0 < K) :
    ‖∫ t in (0 : ℝ)..1,
        quadPhase (-m) β (((K : ℂ) * (-Complex.I)) + (t : ℂ) * ((K : ℂ) - ((K : ℂ) * (-Complex.I)))) *
          ((K : ℂ) - ((K : ℂ) * (-Complex.I)))‖ ≤
      1 / (Real.pi * (m + β * K)) + 2 * K * Real.exp (-(Real.pi * K * m)) := by
  set c : ℝ := 2 * Real.pi * K * (m + β * K) with hc
  have hcpos : 0 < c := by positivity
  refine (intervalIntegral.norm_integral_le_integral_norm (by norm_num : (0 : ℝ) ≤ 1)).trans ?_
  have hb : ∀ t ∈ Set.Icc (0 : ℝ) 1, ‖quadPhase (-m) β (((K : ℂ) * (-Complex.I)) +
      (t : ℂ) * ((K : ℂ) - ((K : ℂ) * (-Complex.I)))) *
        ((K : ℂ) - ((K : ℂ) * (-Complex.I)))‖ ≤
      2 * K * (Real.exp (-c * (1 - t)) + Real.exp (-(Real.pi * K * m))) := by
    intro t ht
    refine (quad_close_norm m β K t hK.le ht.1 ht.2).trans ?_
    exact mul_le_mul_of_nonneg_left (exp_close_le m β K t hm hβ hK.le ht.1 ht.2) (by positivity)
  have hcont : Continuous fun t : ℝ => ‖quadPhase (-m) β (((K : ℂ) * (-Complex.I)) +
      (t : ℂ) * ((K : ℂ) - ((K : ℂ) * (-Complex.I)))) *
        ((K : ℂ) - ((K : ℂ) * (-Complex.I)))‖ := by
    have h1 : Continuous fun t : ℝ => quadPhase (-m) β (((K : ℂ) * (-Complex.I)) +
        (t : ℂ) * ((K : ℂ) - ((K : ℂ) * (-Complex.I)))) :=
      (quadPhase_differentiable (-m) β).continuous.comp (by fun_prop)
    exact (h1.mul continuous_const).norm
  refine (intervalIntegral.integral_mono_on (by norm_num) (hcont.intervalIntegrable (μ := MeasureTheory.volume) _ _) ?_ hb).trans ?_
  · refine Continuous.intervalIntegrable ?_ _ _; fun_prop
  · rw [intervalIntegral.integral_const_mul, intervalIntegral.integral_add
      ((by fun_prop : Continuous fun t : ℝ => Real.exp (-c * (1 - t))).intervalIntegrable _ _)
      (continuous_const.intervalIntegrable _ _)]
    have h := integral_exp_one_sub_le c hcpos
    simp only [intervalIntegral.integral_const, sub_zero, one_smul, smul_eq_mul, one_mul]
    have h2c : 2 * K * (1 / c) = 1 / (Real.pi * (m + β * K)) := by
      rw [hc]; field_simp
    nlinarith [h, h2c, Real.exp_pos (-(Real.pi * K * m))]

/-- **Rotated ray, finite form.**  For `m, β, K > 0`, `∫₀^K e(-m x - βx²) dx` equals
`-i ∫₀^K e^{-2π m t} e^{2πiβt²} dt` up to `1/(π(m+βK)) + 2K e^{-πKm}`. -/
theorem quad_ray_exact_finite (m β K : ℝ) (hm : 0 < m) (hβ : 0 < β) (hK : 0 < K) :
    ‖(∫ x in (0 : ℝ)..K, quadPhase (-m) β (x : ℂ)) -
        (-Complex.I) * ∫ t in (0 : ℝ)..K,
          (((Real.exp (-(2 * Real.pi * m * t)) : ℝ) : ℂ) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((β * t ^ 2 : ℝ) : ℂ)))‖ ≤
      1 / (Real.pi * (m + β * K)) + 2 * K * Real.exp (-(Real.pi * K * m)) := by
  have hdec := real_segment_integral_eq_two_segments (quadPhase (-m) β)
    (quadPhase_differentiable (-m) β) K ((K : ℂ) * (-Complex.I))
  rw [hdec, ray_param_gen _ (-Complex.I) K hK.ne']
  have hray : ∀ r : ℝ, quadPhase (-m) β ((r : ℂ) * (-Complex.I)) =
      (((Real.exp (-(2 * Real.pi * m * r)) : ℝ) : ℂ) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((β * r ^ 2 : ℝ) : ℂ))) := by
    intro r
    rw [quadPhase_ray_down]
    congr 3
    ring
  simp only [hray]
  have h := quad_close_integral_le m β K hm hβ hK
  simp only [add_sub_cancel_left]
  exact h

/-- Tail of the decaying exponential. -/
theorem integral_exp_tail_le (κ T K : ℝ) (hκ : 0 < κ) (hT : 0 ≤ T) (hTK : T ≤ K) :
    ∫ t in T..K, Real.exp (-(κ * t)) ≤ Real.exp (-(κ * T)) / κ := by
  have h := integral_exp_neg_le κ (K - T) hκ (by linarith)
  have hsh : ∫ t in T..K, Real.exp (-(κ * t)) =
      Real.exp (-(κ * T)) * ∫ r in (0 : ℝ)..(K - T), Real.exp (-κ * r) := by
    have := intervalIntegral.integral_comp_add_left (fun t : ℝ => Real.exp (-(κ * t))) T
      (a := 0) (b := K - T)
    simp only [add_zero, add_sub_cancel] at this
    rw [← this, ← intervalIntegral.integral_const_mul]
    refine intervalIntegral.integral_congr (fun r _ => ?_)
    rw [← Real.exp_add]; congr 1; ring
  rw [hsh]
  calc Real.exp (-(κ * T)) * ∫ r in (0 : ℝ)..(K - T), Real.exp (-κ * r)
      ≤ Real.exp (-(κ * T)) * (1 / κ) :=
        mul_le_mul_of_nonneg_left h (Real.exp_pos _).le
    _ = _ := by ring

/-- **Truncated ray formula.**  For `0 < T ≤ K`, `∫₀^K e(-m x - βx²) dx` equals `-i ∫₀^T e^{-2πmt}e^{2πiβt²}dt`
up to `1/(π(m+βK)) + 2K e^{-πKm} + e^{-2πmT}/(2πm)`. -/
theorem quad_ray_exact_trunc (m β K T : ℝ) (hm : 0 < m) (hβ : 0 < β) (hK : 0 < K) (hT : 0 ≤ T)
    (hTK : T ≤ K) :
    ‖(∫ x in (0 : ℝ)..K, quadPhase (-m) β (x : ℂ)) -
        (-Complex.I) * ∫ t in (0 : ℝ)..T,
          (((Real.exp (-(2 * Real.pi * m * t)) : ℝ) : ℂ) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((β * t ^ 2 : ℝ) : ℂ)))‖ ≤
      1 / (Real.pi * (m + β * K)) + 2 * K * Real.exp (-(Real.pi * K * m)) +
        Real.exp (-(2 * Real.pi * m * T)) / (2 * Real.pi * m) := by
  have h1 := quad_ray_exact_finite m β K hm hβ hK
  set f : ℝ → ℂ := fun t => (((Real.exp (-(2 * Real.pi * m * t)) : ℝ) : ℂ) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((β * t ^ 2 : ℝ) : ℂ))) with hf
  have hfc : Continuous f := by
    simp only [hf]; fun_prop
  have hsplit : (∫ t in (0 : ℝ)..K, f t) = (∫ t in (0 : ℝ)..T, f t) + ∫ t in T..K, f t :=
    (intervalIntegral.integral_add_adjacent_intervals (hfc.intervalIntegrable _ _)
      (hfc.intervalIntegrable _ _)).symm
  have hnorm : ∀ t : ℝ, ‖f t‖ = Real.exp (-(2 * Real.pi * m * t)) := by
    intro t
    simp only [hf]
    rw [norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
    have : ‖Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((β * t ^ 2 : ℝ) : ℂ))‖ = 1 := by
      have e : 2 * (Real.pi : ℂ) * Complex.I * ((β * t ^ 2 : ℝ) : ℂ) =
          ((2 * Real.pi * (β * t ^ 2) : ℝ) : ℂ) * Complex.I := by push_cast; ring
      rw [e, Complex.norm_exp_ofReal_mul_I]
    rw [this, mul_one]
  have htail : ‖∫ t in T..K, f t‖ ≤ Real.exp (-(2 * Real.pi * m * T)) / (2 * Real.pi * m) := by
    refine (intervalIntegral.norm_integral_le_integral_norm hTK).trans ?_
    simp only [hnorm]
    have := integral_exp_tail_le (2 * Real.pi * m) T K (by positivity) hT hTK
    simpa [mul_assoc] using this
  have : (∫ x in (0 : ℝ)..K, quadPhase (-m) β (x : ℂ)) - (-Complex.I) * ∫ t in (0 : ℝ)..T, f t =
      ((∫ x in (0 : ℝ)..K, quadPhase (-m) β (x : ℂ)) - (-Complex.I) * ∫ t in (0 : ℝ)..K, f t) +
        (-Complex.I) * ∫ t in T..K, f t := by
    rw [hsplit]; ring
  rw [this]
  refine (norm_add_le _ _).trans ?_
  have h2 : ‖(-Complex.I) * ∫ t in T..K, f t‖ ≤ Real.exp (-(2 * Real.pi * m * T)) / (2 * Real.pi * m) := by
    rw [norm_mul]; simpa using htail
  linarith

end ThreeTen
end DirichletDivisor
