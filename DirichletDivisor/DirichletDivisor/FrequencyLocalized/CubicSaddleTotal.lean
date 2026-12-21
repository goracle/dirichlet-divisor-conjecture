module

public import DirichletDivisor.FrequencyLocalized.CubicSaddleEndpointEval
public import DirichletDivisor.FrequencyLocalized.CubicSaddleAssembly

@[expose] public section

set_option linter.style.whitespace false

/-!
# Total saddle evaluator (Hiary Lemma 5.5; WP C7)

`∫_0^K saddleIntegrand` equals the saddle moment sum plus `i · endPhase ·`
(endpoint moment sum), up to a sum of explicit error terms.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- The ray part of `saddle_main_bound`, without the closing segment. -/
theorem saddle_ray_part_bound (i : ℕ) (c β R T : ℝ) (n : ℕ) (hn : 0 < n) (hβ : 0 < β)
    (hcR : |c| * R ≤ β / 3) (hT : 0 ≤ T) (hTR : T ≤ R)
    (hz : 2 * Real.pi * |c| * T ^ 3 ≤ 1) :
    ‖uRot * (∫ r in (0 : ℝ)..R, saddleIntegrand i c β ((r : ℂ) * uRot)) -
        uRot * ∫ r in (0 : ℝ)..T, saddleTaylorPoly i c β n r‖ ≤
      (∫ r in T..R, r ^ i * Real.exp (-(Real.pi * β * r ^ 2))) +
        ∫ r in (0 : ℝ)..T, r ^ i * Real.exp (-(2 * Real.pi * β * r ^ 2)) *
          ((2 * Real.pi * |c| * r ^ 3) ^ n * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹)) := by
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
  have e : uRot * (∫ r in (0 : ℝ)..R, saddleIntegrand i c β ((r : ℂ) * uRot)) -
        uRot * ∫ r in (0 : ℝ)..T, saddleTaylorPoly i c β n r =
      (uRot * (∫ r in (0 : ℝ)..T, saddleIntegrand i c β ((r : ℂ) * uRot)) -
          uRot * ∫ r in (0 : ℝ)..T, saddleTaylorPoly i c β n r) +
        uRot * (∫ r in T..R, saddleIntegrand i c β ((r : ℂ) * uRot)) := by
    rw [← hadj]
    ring
  rw [e]
  refine (norm_add_le _ _).trans ?_
  linarith

/-- **Total saddle evaluator.** -/
theorem saddle_total_error (i : ℕ) (c β R K T T' : ℝ) (n nE : ℕ) (hKdef : K = R * (Real.sqrt 2 / 2))
    (hn : 0 < n) (hnE : 0 < nE) (hβ : 0 < β) (hR : 0 < R) (hcR : |c| * R ≤ β / 3)
    (hT : 0 < T) (hTR : T ≤ R) (hz : 2 * Real.pi * |c| * T ^ 3 ≤ 1)
    (hT' : 0 < T') (hT'K : T' ≤ K)
    (hQ : 4 * Real.pi * β * T' ^ 2 + 2 * Real.pi * |c| * T' ^ 3 ≤ 1) :
    ‖(∫ y in (0 : ℝ)..K, saddleIntegrand i c β (y : ℂ)) -
        ((∑ m ∈ Finset.range n, saddleMomentCoeff i c m *
            ((saddleFullMoment (2 * Real.pi * β) (i + 3 * m) : ℝ) : ℂ)) +
          Complex.I * (endPhase c β K *
            ∑ p ∈ Finset.range ((endPolyP i c β K nE).natDegree + 1),
              (endPolyP i c β K nE).coeff p *
                ((endMomentFull (endRate c β K) p : ℝ) : ℂ)))‖ ≤
      (R ^ (i + 1) * Real.exp (-(Real.pi * β * T ^ 2)) +
        T ^ (i + 1) * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹) +
        ∑ m ∈ Finset.range n, ‖saddleMomentCoeff i c m‖ *
          saddleTailBound (2 * Real.pi * β) T (i + 3 * m)) +
      ((2 * K) ^ i * Real.exp (-(Real.pi * β * K * T')) / (Real.pi * β * K) +
        (2 * K) ^ i * ((4 * Real.pi * β * T' ^ 2 + 2 * Real.pi * |c| * T' ^ 3) ^ nE *
          ((nE.succ : ℝ) * ((nE.factorial : ℝ) * nE)⁻¹)) / (Real.pi * β * K) +
        ∑ p ∈ Finset.range ((endPolyP i c β K nE).natDegree + 1),
          ‖(endPolyP i c β K nE).coeff p‖ * endMomentTail (endRate c β K) T' p) := by
  have hs2 : Real.sqrt 2 / 2 ≤ 1 := by
    have h2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
    nlinarith [Real.sqrt_nonneg 2]
  have hs2p : 0 < Real.sqrt 2 / 2 := by positivity
  have hKR : K ≤ R := by rw [hKdef]; nlinarith
  have hKpos : 0 < K := by rw [hKdef]; exact mul_pos hR hs2p
  have hcK : |c| * K ≤ β / 3 :=
    le_trans (mul_le_mul_of_nonneg_left hKR (abs_nonneg c)) hcR
  -- ray part
  have hray := saddle_ray_part_bound i c β R T n hn hβ hcR hT.le hTR hz
  have ha := saddle_tail_a_le i β R T hβ hT.le hTR
  have hc := saddle_taylor_c_le i c β T n hβ hT.le hz
  have hpoly := saddle_poly_integral_eq i c β T n
  have hsum := saddle_moment_sum_error i c β T n hβ hT
  have hmom : ‖uRot * (∫ r in (0 : ℝ)..T, saddleTaylorPoly i c β n r) -
      ∑ m ∈ Finset.range n, saddleMomentCoeff i c m *
        ((saddleFullMoment (2 * Real.pi * β) (i + 3 * m) : ℝ) : ℂ)‖ ≤
      ∑ m ∈ Finset.range n, ‖saddleMomentCoeff i c m‖ *
        saddleTailBound (2 * Real.pi * β) T (i + 3 * m) := by
    rw [hpoly]
    exact hsum
  -- endpoint part
  have hE1 := saddle_endpoint_main_bound i c β K T' nE hnE hβ hKpos hcK hT' hT'K hQ
  have hE2 := saddleEndpointPoly_eval_error i c β K T' nE hβ hKpos hcK hT'.le
  -- decomposition
  have hdec := saddle_ray_decomposition i c β K R hR.ne'
  rw [hKdef] at hdec ⊢
  rw [saddle_closing_eq i c β R hR.ne'] at hdec
  rw [hKdef] at hE1 hE2
  rw [hdec]
  set Sm := ∑ m ∈ Finset.range n, saddleMomentCoeff i c m *
        ((saddleFullMoment (2 * Real.pi * β) (i + 3 * m) : ℝ) : ℂ) with hSm
  set Se := endPhase c β (R * (Real.sqrt 2 / 2)) *
            ∑ p ∈ Finset.range ((endPolyP i c β (R * (Real.sqrt 2 / 2)) nE).natDegree + 1),
              (endPolyP i c β (R * (Real.sqrt 2 / 2)) nE).coeff p *
                ((endMomentFull (endRate c β (R * (Real.sqrt 2 / 2))) p : ℝ) : ℂ) with hSe
  set A := uRot * (∫ r in (0 : ℝ)..R, saddleIntegrand i c β ((r : ℂ) * uRot)) with hA
  set Pm := uRot * (∫ r in (0 : ℝ)..T, saddleTaylorPoly i c β n r) with hPm
  set Ei := saddleEndpointInt i c β (R * (Real.sqrt 2 / 2)) with hEi
  set Pe := ∫ w in (0 : ℝ)..T', saddleEndpointPoly i c β (R * (Real.sqrt 2 / 2)) nE w with hPe
  have e : A + Complex.I * Ei - (Sm + Complex.I * Se) =
      ((A - Pm) + (Pm - Sm)) + Complex.I * ((Ei - Pe) + (Pe - Se)) := by ring
  rw [e]
  have hI1 : ‖Complex.I * ((Ei - Pe) + (Pe - Se))‖ ≤ ‖Ei - Pe‖ + ‖Pe - Se‖ := by
    rw [norm_mul, Complex.norm_I, one_mul]
    exact norm_add_le _ _
  have hI0 := norm_add_le ((A - Pm) + (Pm - Sm)) (Complex.I * ((Ei - Pe) + (Pe - Se)))
  have hI2 := norm_add_le (A - Pm) (Pm - Sm)
  linarith

end ThreeTen
end DirichletDivisor
