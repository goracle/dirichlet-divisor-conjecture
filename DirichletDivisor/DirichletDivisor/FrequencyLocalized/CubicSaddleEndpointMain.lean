module

public import DirichletDivisor.FrequencyLocalized.CubicSaddleEndpointBound

@[expose] public section

set_option linter.style.whitespace false

/-!
# Endpoint main bound (Hiary Lemma 5.5; WP C7)

`‖saddleEndpointInt - ∫_0^T saddleEndpointPoly‖` is at most the exponential
tail beyond `T` plus the Taylor remainder, mirroring `saddle_main_bound`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem saddleEndpoint_f_continuous (i : ℕ) (c β K : ℝ) :
    Continuous fun w : ℝ => saddleIntegrand i c β ((K : ℂ) - Complex.I * (w : ℂ)) :=
  (saddleIntegrand_differentiable i c β).continuous.comp (by fun_prop)

theorem saddleEndpointPoly_continuous (i : ℕ) (c β K : ℝ) (n : ℕ) :
    Continuous fun w : ℝ => saddleEndpointPoly i c β K n w := by
  unfold saddleEndpointPoly
  refine ((by unfold endRate; fun_prop : Continuous fun w : ℝ =>
    ((K : ℂ) - Complex.I * (w : ℂ)) ^ i * endPhase c β K *
      ((Real.exp (-(endRate c β K * w)) : ℝ) : ℂ))).mul ?_
  first
    | exact continuous_finsetSum _ (fun m _ => by unfold endKappa; fun_prop)
    | exact continuous_finset_sum _ (fun m _ => by unfold endKappa; fun_prop)

theorem endRate_ge (c β K : ℝ) (hβ : 0 < β) (hK : 0 < K) (hcK : |c| * K ≤ β / 3) :
    Real.pi * β * K ≤ endRate c β K := by
  unfold endRate
  have h1 : c * K ≤ β / 3 := le_trans (mul_le_mul_of_nonneg_right (le_abs_self c) hK.le) hcK
  have h2 : 0 ≤ Real.pi * K := mul_nonneg Real.pi_pos.le hK.le
  nlinarith [mul_le_mul_of_nonneg_left h1 h2, mul_pos (mul_pos Real.pi_pos hβ) hK]

/-- **Endpoint main bound.** -/
theorem saddle_endpoint_main_bound (i : ℕ) (c β K T : ℝ) (n : ℕ) (hn : 0 < n)
    (hβ : 0 < β) (hK : 0 < K) (hcK : |c| * K ≤ β / 3) (hT : 0 < T) (hTK : T ≤ K)
    (hQ : 4 * Real.pi * β * T ^ 2 + 2 * Real.pi * |c| * T ^ 3 ≤ 1) :
    ‖saddleEndpointInt i c β K - ∫ w in (0 : ℝ)..T, saddleEndpointPoly i c β K n w‖ ≤
      (2 * K) ^ i * Real.exp (-(Real.pi * β * K * T)) / (Real.pi * β * K) +
        (2 * K) ^ i * ((4 * Real.pi * β * T ^ 2 + 2 * Real.pi * |c| * T ^ 3) ^ n *
          ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹)) / (Real.pi * β * K) := by
  have hb : 0 < Real.pi * β * K := mul_pos (mul_pos Real.pi_pos hβ) hK
  set Q : ℝ := 4 * Real.pi * β * T ^ 2 + 2 * Real.pi * |c| * T ^ 3 with hQdef
  set C : ℝ := (n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹ with hCdef
  have hC : 0 ≤ C := by
    rw [hCdef]
    exact mul_nonneg (Nat.cast_nonneg _)
      (inv_nonneg.mpr (mul_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _)))
  have hQ0 : 0 ≤ Q := by
    rw [hQdef]; positivity
  have hfc := saddleEndpoint_f_continuous i c β K
  have hpc := saddleEndpointPoly_continuous i c β K n
  have hadj := intervalIntegral.integral_add_adjacent_intervals
    (hfc.intervalIntegrable (μ := MeasureTheory.volume) 0 T) (hfc.intervalIntegrable (μ := MeasureTheory.volume) T K)
  have hsplit : saddleEndpointInt i c β K - ∫ w in (0 : ℝ)..T, saddleEndpointPoly i c β K n w =
      (∫ w in (0 : ℝ)..T, (saddleIntegrand i c β ((K : ℂ) - Complex.I * (w : ℂ)) -
          saddleEndpointPoly i c β K n w)) +
        ∫ w in T..K, saddleIntegrand i c β ((K : ℂ) - Complex.I * (w : ℂ)) := by
    rw [intervalIntegral.integral_sub (hfc.intervalIntegrable (μ := MeasureTheory.volume) 0 T) (hpc.intervalIntegrable (μ := MeasureTheory.volume) 0 T)]
    unfold saddleEndpointInt
    rw [← hadj]
    ring
  have h2K : 0 ≤ 2 * K := by linarith
  have hA : ‖∫ w in (0 : ℝ)..T, (saddleIntegrand i c β ((K : ℂ) - Complex.I * (w : ℂ)) -
          saddleEndpointPoly i c β K n w)‖ ≤
      ∫ w in (0 : ℝ)..T, ((2 * K) ^ i * Real.exp (-(Real.pi * β * K * w)) * (Q ^ n * C)) := by
    apply intervalIntegral.norm_integral_le_of_norm_le hT.le (MeasureTheory.ae_of_all _ ?_)
      ((by fun_prop : Continuous fun w : ℝ =>
        (2 * K) ^ i * Real.exp (-(Real.pi * β * K * w)) * (Q ^ n * C)).intervalIntegrable _ _)
    intro w hw
    have hw0 : 0 ≤ w := hw.1.le
    have hwT : w ≤ T := hw.2
    have hwK : w ≤ K := hwT.trans hTK
    have hκQ : ‖endKappa c β K w‖ ≤ Q := by
      refine (endKappa_norm_le c β K w hw0 hβ hK hcK).trans ?_
      have h2 := pow_le_pow_left₀ hw0 hwT 2
      have h3 := pow_le_pow_left₀ hw0 hwT 3
      have hp1 : 0 ≤ 4 * Real.pi * β := by positivity
      have hp2 : 0 ≤ 2 * Real.pi * |c| := by positivity
      rw [hQdef]
      nlinarith [mul_le_mul_of_nonneg_left h2 hp1, mul_le_mul_of_nonneg_left h3 hp2]
    have hκ1 : ‖endKappa c β K w‖ ≤ 1 := hκQ.trans hQ
    have hpt := saddle_endpoint_taylor_pt i c β K w n hn hκ1
    refine hpt.trans ?_
    have hn2 := saddle_endpoint_norm_le K w hK hw0 hwK
    have e1 : ‖(K : ℂ) - Complex.I * (w : ℂ)‖ ^ i ≤ (2 * K) ^ i :=
      pow_le_pow_left₀ (norm_nonneg _) hn2 i
    have e2 : Real.exp (-(endRate c β K * w)) ≤ Real.exp (-(Real.pi * β * K * w)) := by
      apply Real.exp_le_exp.mpr
      linarith [mul_le_mul_of_nonneg_right (endRate_ge c β K hβ hK hcK) hw0]
    have e3 : ‖endKappa c β K w‖ ^ n ≤ Q ^ n := pow_le_pow_left₀ (norm_nonneg _) hκQ n
    exact mul_le_mul (mul_le_mul e1 e2 (Real.exp_pos _).le (pow_nonneg h2K i))
      (mul_le_mul_of_nonneg_right e3 hC) (mul_nonneg (pow_nonneg (norm_nonneg _) n) hC)
      (mul_nonneg (pow_nonneg h2K i) (Real.exp_pos _).le)
  have hA2 : (∫ w in (0 : ℝ)..T, ((2 * K) ^ i * Real.exp (-(Real.pi * β * K * w)) * (Q ^ n * C))) ≤
      (2 * K) ^ i * (Q ^ n * C) / (Real.pi * β * K) := by
    rw [intervalIntegral.integral_mul_const, intervalIntegral.integral_const_mul]
    have hE := exp_neg_integral_le (Real.pi * β * K) 0 T hb hT.le
    rw [mul_zero, neg_zero, Real.exp_zero] at hE
    have hpos : 0 ≤ (2 * K) ^ i * (Q ^ n * C) :=
      mul_nonneg (pow_nonneg h2K i) (mul_nonneg (pow_nonneg hQ0 n) hC)
    calc (2 * K) ^ i * (∫ w in (0 : ℝ)..T, Real.exp (-(Real.pi * β * K * w))) * (Q ^ n * C)
        = ((∫ w in (0 : ℝ)..T, Real.exp (-(Real.pi * β * K * w)))) *
            ((2 * K) ^ i * (Q ^ n * C)) := by ring
      _ ≤ (1 / (Real.pi * β * K)) * ((2 * K) ^ i * (Q ^ n * C)) :=
          mul_le_mul_of_nonneg_right hE hpos
      _ = (2 * K) ^ i * (Q ^ n * C) / (Real.pi * β * K) := by ring
  have hB : ‖∫ w in T..K, saddleIntegrand i c β ((K : ℂ) - Complex.I * (w : ℂ))‖ ≤
      ∫ w in T..K, (2 * K) ^ i * Real.exp (-(Real.pi * β * K * w)) := by
    apply intervalIntegral.norm_integral_le_of_norm_le hTK (MeasureTheory.ae_of_all _ ?_)
      ((by fun_prop : Continuous fun w : ℝ =>
        (2 * K) ^ i * Real.exp (-(Real.pi * β * K * w))).intervalIntegrable _ _)
    intro w hw
    exact saddle_endpoint_pt_le i c β K w hβ hK hcK (by linarith [hw.1]) hw.2
  have hB2 : (∫ w in T..K, (2 * K) ^ i * Real.exp (-(Real.pi * β * K * w))) ≤
      (2 * K) ^ i * Real.exp (-(Real.pi * β * K * T)) / (Real.pi * β * K) := by
    rw [intervalIntegral.integral_const_mul]
    have hE := exp_neg_integral_le (Real.pi * β * K) T K hb hTK
    calc (2 * K) ^ i * (∫ w in T..K, Real.exp (-(Real.pi * β * K * w)))
        ≤ (2 * K) ^ i * (Real.exp (-(Real.pi * β * K * T)) / (Real.pi * β * K)) :=
          mul_le_mul_of_nonneg_left hE (pow_nonneg h2K i)
      _ = (2 * K) ^ i * Real.exp (-(Real.pi * β * K * T)) / (Real.pi * β * K) := by ring
  rw [hsplit]
  have := norm_add_le (∫ w in (0 : ℝ)..T, (saddleIntegrand i c β ((K : ℂ) - Complex.I * (w : ℂ)) -
          saddleEndpointPoly i c β K n w))
    (∫ w in T..K, saddleIntegrand i c β ((K : ℂ) - Complex.I * (w : ℂ)))
  linarith

end ThreeTen
end DirichletDivisor
