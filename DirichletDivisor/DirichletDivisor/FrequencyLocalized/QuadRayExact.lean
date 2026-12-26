module

public import DirichletDivisor.FrequencyLocalized.GaussianContourShift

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

end ThreeTen
end DirichletDivisor
