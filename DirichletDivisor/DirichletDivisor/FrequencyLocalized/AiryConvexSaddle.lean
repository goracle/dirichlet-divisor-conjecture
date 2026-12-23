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

end ThreeTen
end DirichletDivisor
