module

public import DirichletDivisor.FrequencyLocalized.CubicSaddleTotal

@[expose] public section

set_option linter.style.whitespace false

/-!
# Two-sided saddle evaluator (Hiary Lemma 5.5; WP C7)

After recentering at the saddle, the integral runs over `[-L, M]`.  The left
half reflects to a right half with `c ↦ -c` and a sign `(-1)^i`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- The explicit approximation produced by `saddle_total_error`. -/
noncomputable def saddleTotalApprox (i : ℕ) (c β K : ℝ) (n nE : ℕ) : ℂ :=
  (∑ m ∈ Finset.range n, saddleMomentCoeff i c m *
      ((saddleFullMoment (2 * Real.pi * β) (i + 3 * m) : ℝ) : ℂ)) +
    Complex.I * (endPhase c β K *
      ∑ p ∈ Finset.range ((endPolyP i c β K nE).natDegree + 1),
        (endPolyP i c β K nE).coeff p * ((endMomentFull (endRate c β K) p : ℝ) : ℂ))

/-- The explicit error budget of `saddle_total_error`. -/
noncomputable def saddleTotalErr (i : ℕ) (c β K R T T' : ℝ) (n nE : ℕ) : ℝ :=
  (R ^ (i + 1) * Real.exp (-(Real.pi * β * T ^ 2)) +
      T ^ (i + 1) * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹) +
      ∑ m ∈ Finset.range n, ‖saddleMomentCoeff i c m‖ *
        saddleTailBound (2 * Real.pi * β) T (i + 3 * m)) +
    ((2 * K) ^ i * Real.exp (-(Real.pi * β * K * T')) / (Real.pi * β * K) +
      (2 * K) ^ i * ((4 * Real.pi * β * T' ^ 2 + 2 * Real.pi * |c| * T' ^ 3) ^ nE *
        ((nE.succ : ℝ) * ((nE.factorial : ℝ) * nE)⁻¹)) / (Real.pi * β * K) +
      ∑ p ∈ Finset.range ((endPolyP i c β K nE).natDegree + 1),
        ‖(endPolyP i c β K nE).coeff p‖ * endMomentTail (endRate c β K) T' p)

theorem saddle_total_error' (i : ℕ) (c β R K T T' : ℝ) (n nE : ℕ)
    (hKdef : K = R * (Real.sqrt 2 / 2))
    (hn : 0 < n) (hnE : 0 < nE) (hβ : 0 < β) (hR : 0 < R) (hcR : |c| * R ≤ β / 3)
    (hT : 0 < T) (hTR : T ≤ R) (hz : 2 * Real.pi * |c| * T ^ 3 ≤ 1)
    (hT' : 0 < T') (hT'K : T' ≤ K)
    (hQ : 4 * Real.pi * β * T' ^ 2 + 2 * Real.pi * |c| * T' ^ 3 ≤ 1) :
    ‖(∫ y in (0 : ℝ)..K, saddleIntegrand i c β (y : ℂ)) - saddleTotalApprox i c β K n nE‖ ≤
      saddleTotalErr i c β K R T T' n nE :=
  saddle_total_error i c β R K T T' n nE hKdef hn hnE hβ hR hcR hT hTR hz hT' hT'K hQ

theorem saddle_reflect_pt (i : ℕ) (c β x : ℝ) :
    saddleIntegrand i c β (((-x : ℝ)) : ℂ) =
      (-1 : ℂ) ^ i * saddleIntegrand i (-c) β (x : ℂ) := by
  have hexp : 2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (-(x : ℂ)) ^ 3 - (β : ℂ) * (-(x : ℂ)) ^ 2) =
      2 * (Real.pi : ℂ) * Complex.I * ((-(c : ℂ)) * (x : ℂ) ^ 3 - (β : ℂ) * (x : ℂ) ^ 2) := by
    ring
  unfold saddleIntegrand
  push_cast
  rw [hexp, neg_pow]
  ring

theorem saddle_reflect (i : ℕ) (c β L : ℝ) :
    (∫ y in (-L)..0, saddleIntegrand i c β (y : ℂ)) =
      (-1 : ℂ) ^ i * ∫ y in (0 : ℝ)..L, saddleIntegrand i (-c) β (y : ℂ) := by
  have h := intervalIntegral.integral_comp_neg (a := 0) (b := L)
    (fun x : ℝ => saddleIntegrand i c β (x : ℂ))
  rw [neg_zero] at h
  rw [← h]
  rw [← intervalIntegral.integral_const_mul]
  refine intervalIntegral.integral_congr (fun x _ => ?_)
  exact saddle_reflect_pt i c β x

/-- **Two-sided saddle evaluator.** -/
theorem saddle_two_sided_error (i : ℕ) (c β : ℝ)
    (R K T T' : ℝ) (n nE : ℕ) (R2 K2 T2 T2' : ℝ) (n2 nE2 : ℕ)
    (hKdef : K = R * (Real.sqrt 2 / 2)) (hK2def : K2 = R2 * (Real.sqrt 2 / 2))
    (hn : 0 < n) (hnE : 0 < nE) (hn2 : 0 < n2) (hnE2 : 0 < nE2) (hβ : 0 < β)
    (hR : 0 < R) (hcR : |c| * R ≤ β / 3) (hR2 : 0 < R2) (hcR2 : |c| * R2 ≤ β / 3)
    (hT : 0 < T) (hTR : T ≤ R) (hz : 2 * Real.pi * |c| * T ^ 3 ≤ 1)
    (hT' : 0 < T') (hT'K : T' ≤ K)
    (hQ : 4 * Real.pi * β * T' ^ 2 + 2 * Real.pi * |c| * T' ^ 3 ≤ 1)
    (hT2 : 0 < T2) (hT2R : T2 ≤ R2) (hz2 : 2 * Real.pi * |c| * T2 ^ 3 ≤ 1)
    (hT2' : 0 < T2') (hT2'K : T2' ≤ K2)
    (hQ2 : 4 * Real.pi * β * T2' ^ 2 + 2 * Real.pi * |c| * T2' ^ 3 ≤ 1) :
    ‖(∫ y in (-K2)..K, saddleIntegrand i c β (y : ℂ)) -
        ((-1 : ℂ) ^ i * saddleTotalApprox i (-c) β K2 n2 nE2 +
          saddleTotalApprox i c β K n nE)‖ ≤
      saddleTotalErr i (-c) β K2 R2 T2 T2' n2 nE2 + saddleTotalErr i c β K R T T' n nE := by
  have hKpos : 0 < K := by
    rw [hKdef]; exact mul_pos hR (by positivity)
  have hK2pos : 0 < K2 := by
    rw [hK2def]; exact mul_pos hR2 (by positivity)
  have hc : Continuous fun y : ℝ => saddleIntegrand i c β (y : ℂ) :=
    (saddleIntegrand_differentiable i c β).continuous.comp Complex.continuous_ofReal
  have hadj := intervalIntegral.integral_add_adjacent_intervals
    (hc.intervalIntegrable (μ := MeasureTheory.volume) (-K2) 0)
    (hc.intervalIntegrable (μ := MeasureTheory.volume) 0 K)
  have hplus := saddle_total_error' i c β R K T T' n nE hKdef hn hnE hβ hR hcR hT hTR hz
    hT' hT'K hQ
  have hminus := saddle_total_error' i (-c) β R2 K2 T2 T2' n2 nE2 hK2def hn2 hnE2 hβ hR2
    (by rw [abs_neg]; exact hcR2) hT2 hT2R (by rw [abs_neg]; exact hz2) hT2' hT2'K
    (by rw [abs_neg]; exact hQ2)
  have href := saddle_reflect i c β K2
  have hsplit : (∫ y in (-K2)..K, saddleIntegrand i c β (y : ℂ)) =
      (-1 : ℂ) ^ i * (∫ y in (0 : ℝ)..K2, saddleIntegrand i (-c) β (y : ℂ)) +
        ∫ y in (0 : ℝ)..K, saddleIntegrand i c β (y : ℂ) := by
    rw [← hadj, href]
  rw [hsplit]
  have e : (-1 : ℂ) ^ i * (∫ y in (0 : ℝ)..K2, saddleIntegrand i (-c) β (y : ℂ)) +
        (∫ y in (0 : ℝ)..K, saddleIntegrand i c β (y : ℂ)) -
      ((-1 : ℂ) ^ i * saddleTotalApprox i (-c) β K2 n2 nE2 + saddleTotalApprox i c β K n nE) =
      (-1 : ℂ) ^ i * ((∫ y in (0 : ℝ)..K2, saddleIntegrand i (-c) β (y : ℂ)) -
          saddleTotalApprox i (-c) β K2 n2 nE2) +
        ((∫ y in (0 : ℝ)..K, saddleIntegrand i c β (y : ℂ)) - saddleTotalApprox i c β K n nE) := by
    ring
  rw [e]
  refine (norm_add_le _ _).trans ?_
  rw [norm_mul, norm_pow, norm_neg, norm_one, one_pow, one_mul]
  linarith

end ThreeTen
end DirichletDivisor
