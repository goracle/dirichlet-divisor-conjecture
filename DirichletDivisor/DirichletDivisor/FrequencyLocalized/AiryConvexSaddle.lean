module

public import DirichletDivisor.FrequencyLocalized.QuadAiryTails
public import DirichletDivisor.FrequencyLocalized.QuadAirySaddleBridge

@[expose] public section

set_option linter.style.whitespace false

/-!
# The convex saddle by complex conjugation

`airy_eval_real_saddle` needs `3 c y0 + η4 = -s` with `s > 0` (the concave saddle of the phase).
At the other root of `φ'` the curvature has the opposite sign; negating all four coefficients
conjugates the integral, which reduces that saddle to the concave case.
-/

open Complex MeasureTheory intervalIntegral Filter Topology

namespace DirichletDivisor
namespace ThreeTen

theorem airyPhaseTerm_neg_conj (c η4 η3 η0 : ℝ) (j : ℕ) (y : ℝ) :
    airyPhaseTerm (-c) (-η4) (-η3) (-η0) j y =
      starRingEnd ℂ (airyPhaseTerm c η4 η3 η0 j y) := by
  unfold airyPhaseTerm
  rw [map_mul, map_pow, Complex.conj_ofReal, ← Complex.exp_conj]
  congr 2
  simp only [map_mul, map_add, map_pow, Complex.conj_ofReal, Complex.conj_I, map_ofNat]
  push_cast
  ring

theorem airy_integral_neg_conj (c η4 η3 η0 a b : ℝ) (j : ℕ) :
    (∫ y in a..b, airyPhaseTerm (-c) (-η4) (-η3) (-η0) j y) =
      starRingEnd ℂ (∫ y in a..b, airyPhaseTerm c η4 η3 η0 j y) := by
  have hf : IntervalIntegrable (fun y : ℝ => airyPhaseTerm c η4 η3 η0 j y)
      MeasureTheory.volume a b :=
    (airyPhaseTerm_continuous c η4 η3 η0 j).intervalIntegrable a b
  have h := ContinuousLinearMap.intervalIntegral_comp_comm
    (Complex.conjCLE : ℂ →L[ℝ] ℂ) hf
  rw [intervalIntegral.integral_congr (fun y _ => airyPhaseTerm_neg_conj c η4 η3 η0 j y)]
  simpa using h


/-- **Convex-saddle evaluator.** At the root `y0` of `φ'` with `3 c y0 + η4 = s > 0`
(`φ'' > 0`), the integral is the complex conjugate of the concave-saddle value for the
negated phase. -/
theorem airy_eval_convex_saddle (c η4 η3 η0 y0 s δ U1 U2 : ℝ) (j : ℕ)
    (hp : 3 * c * y0 + η4 = s)
    (hq : 3 * c * y0 ^ 2 + 2 * η4 * y0 + η3 = 0) (hs : 0 < s) (hδ : 0 < δ)
    (hδU : δ ≤ U1) (hδU2 : δ ≤ U2)
    (hcU : 5 * |c| * U1 ≤ s) (hcU2 : 3 * |c| * U2 ≤ s) (ha : 0 ≤ y0 - U1)
    (T T' T2 T2' : ℝ) (n nE n2 nE2 : ℕ)
    (hn : 0 < n) (hnE : 0 < nE) (hn2 : 0 < n2) (hnE2 : 0 < nE2)
    (hT : 0 < T) (hTR : T ≤ δ * Real.sqrt 2) (hz : 2 * Real.pi * |c| * T ^ 3 ≤ 1)
    (hT' : 0 < T') (hT'K : T' ≤ δ)
    (hQ : 4 * Real.pi * s * T' ^ 2 + 2 * Real.pi * |c| * T' ^ 3 ≤ 1)
    (hT2 : 0 < T2) (hT2R : T2 ≤ δ * Real.sqrt 2) (hz2 : 2 * Real.pi * |c| * T2 ^ 3 ≤ 1)
    (hT2' : 0 < T2') (hT2'K : T2' ≤ δ)
    (hQ2 : 4 * Real.pi * s * T2' ^ 2 + 2 * Real.pi * |c| * T2' ^ 3 ≤ 1)
    (ε : ℝ)
    (ht1 : 2 * (y0 - δ) ^ j * (3 / (2 * Real.pi * (s * δ))) ≤ ε / 4)
    (ht2 : 2 * (y0 + U2) ^ j * (3 / (2 * Real.pi * (s * δ))) ≤ ε / 4)
    (hsum : ∑ i ∈ Finset.range (j + 1),
          ‖(((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i))‖ *
            (saddleTotalErr i (-(-c)) s δ (δ * Real.sqrt 2) T2 T2' n2 nE2 +
              saddleTotalErr i (-c) s δ (δ * Real.sqrt 2) T T' n nE) ≤ ε / 2) :
    ‖(∫ y in (y0 - U1)..(y0 + U2), airyPhaseTerm c η4 η3 η0 j y) -
        starRingEnd ℂ (Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            (((-c) * y0 ^ 3 + (-η4) * y0 ^ 2 + (-η3) * y0 + (-η0) : ℝ) : ℂ)) *
          ∑ i ∈ Finset.range (j + 1),
            (((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i)) *
              ((-1 : ℂ) ^ i * saddleTotalApprox i (-(-c)) s δ n2 nE2 +
                saddleTotalApprox i (-c) s δ n nE))‖ ≤ ε := by
  have h := airy_eval_real_saddle (-c) (-η4) (-η3) (-η0) y0 s δ U1 U2 j
    (by linarith) (by linarith) hs hδ hδU hδU2
    (by simpa [abs_neg] using hcU) (by simpa [abs_neg] using hcU2) ha
    T T' T2 T2' n nE n2 nE2 hn hnE hn2 hnE2 hT hTR (by simpa [abs_neg] using hz) hT' hT'K
    (by simpa [abs_neg] using hQ) hT2 hT2R (by simpa [abs_neg] using hz2) hT2' hT2'K
    (by simpa [abs_neg] using hQ2) ε ht1 ht2 hsum
  rw [airy_integral_neg_conj] at h
  set I := ∫ y in (y0 - U1)..(y0 + U2), airyPhaseTerm c η4 η3 η0 j y
  set E := Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            (((-c) * y0 ^ 3 + (-η4) * y0 ^ 2 + (-η3) * y0 + (-η0) : ℝ) : ℂ)) *
          ∑ i ∈ Finset.range (j + 1),
            (((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i)) *
              ((-1 : ℂ) ^ i * saddleTotalApprox i (-(-c)) s δ n2 nE2 +
                saddleTotalApprox i (-c) s δ n nE)
  have e : starRingEnd ℂ (I - starRingEnd ℂ E) = starRingEnd ℂ I - E := by simp
  calc ‖I - starRingEnd ℂ E‖ = ‖starRingEnd ℂ (I - starRingEnd ℂ E)‖ :=
        (RCLike.norm_conj _).symm
    _ = ‖starRingEnd ℂ I - E‖ := by rw [e]
    _ ≤ ε := h

end ThreeTen
end DirichletDivisor
