module

public import DirichletDivisor.FrequencyLocalized.CubicSaddleCenter

@[expose] public section

set_option linter.style.whitespace false

/-!
# Rotated contour for the perturbed Gaussian `y^i e(c y³ - β y²)` (Hiary Lemma 5.5; WP C7)

After saddle-centering (`CubicSaddleCenter`) the remaining integrals are
`∫ t^i e(q t² + c t³) dt`.  With `β = -q` (conjugating if necessary) the integrand is
`saddleIntegrand i c β y = y^i e(c y³ - β y²)`, an entire function.  This file:

* `saddle_ray_decomposition`: the real segment `[0,K]` equals `uRot ∫_0^R (ray)` plus a closing
  vertical segment (Cauchy, as in `quad_ray_decomposition`), `uRot = e^{-iπ/4}`;
* `saddle_ray_norm`: on the ray `y = r uRot`, `‖y^i e(c y³ - β y²)‖
  = r^i exp(-2πβ r² + 2π c r³ (√2/2))`;
* `saddle_ray_norm_le`: if `β ≥ 0` and `c r ≤ β/2`, this is at most `r^i exp(-π β r²)`, i.e. the
  cubic perturbation does not spoil the Gaussian decay.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- The perturbed Gaussian integrand `y ↦ y^i e(c y³ - β y²)`. -/
noncomputable def saddleIntegrand (i : ℕ) (c β : ℝ) (y : ℂ) : ℂ :=
  y ^ i * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * y ^ 3 - (β : ℂ) * y ^ 2))

theorem saddleIntegrand_differentiable (i : ℕ) (c β : ℝ) :
    Differentiable ℂ (saddleIntegrand i c β) := by
  unfold saddleIntegrand
  fun_prop

/-- Decomposition of the real integral into the `-π/4` ray and a closing segment. -/
theorem saddle_ray_decomposition (i : ℕ) (c β K R : ℝ) (hR : R ≠ 0) :
    (∫ y in (0 : ℝ)..K, saddleIntegrand i c β (y : ℂ)) =
      uRot * (∫ r in (0 : ℝ)..R, saddleIntegrand i c β ((r : ℂ) * uRot)) +
        ∫ t in (0 : ℝ)..1,
          saddleIntegrand i c β (((R : ℂ) * uRot) + (t : ℂ) * ((K : ℂ) - ((R : ℂ) * uRot))) *
            ((K : ℂ) - ((R : ℂ) * uRot)) := by
  rw [real_segment_integral_eq_two_segments _ (saddleIntegrand_differentiable i c β) K
    ((R : ℂ) * uRot), ray_param_gen _ uRot R hR]

theorem ray_point_eq (r : ℝ) :
    ((r : ℂ) * uRot) = (⟨r * (Real.sqrt 2 / 2), -(r * (Real.sqrt 2 / 2))⟩ : ℂ) := by
  apply Complex.ext <;> simp [uRot]

/-- **Modulus on the ray.** -/
theorem saddle_ray_norm (i : ℕ) (c β r : ℝ) (hr : 0 ≤ r) :
    ‖saddleIntegrand i c β ((r : ℂ) * uRot)‖ =
      r ^ i * Real.exp (-(2 * Real.pi * β * r ^ 2) +
        2 * Real.pi * c * r ^ 3 * (Real.sqrt 2 / 2)) := by
  have h2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  have ha : (Real.sqrt 2 / 2) ^ 2 = 1 / 2 := by nlinarith [h2]
  unfold saddleIntegrand
  rw [norm_mul, norm_pow, Complex.norm_exp]
  have hn : ‖(r : ℂ) * uRot‖ = r := by
    rw [norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg hr, uRot_norm, mul_one]
  rw [hn]
  congr 2
  rw [ray_point_eq]
  simp [Complex.mul_re, Complex.mul_im, pow_succ]
  linear_combination (2 * (2 * Real.pi * c * r ^ 3 * (Real.sqrt 2 / 2) -
    2 * Real.pi * β * r ^ 2)) * ha

/-- **Decay survives the cubic perturbation.**  For `β ≥ 0` and `c r ≤ β/2`. -/
theorem saddle_ray_norm_le (i : ℕ) (c β r : ℝ) (hr : 0 ≤ r) (hβ : 0 ≤ β)
    (hcr : c * r ≤ β / 2) :
    ‖saddleIntegrand i c β ((r : ℂ) * uRot)‖ ≤ r ^ i * Real.exp (-(Real.pi * β * r ^ 2)) := by
  rw [saddle_ray_norm i c β r hr]
  refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ?_) (pow_nonneg hr _)
  have h2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  have hs0 : 0 ≤ Real.sqrt 2 := Real.sqrt_nonneg 2
  have hs1 : Real.sqrt 2 / 2 ≤ 1 := by nlinarith [h2, hs0]
  have hcra : c * r * (Real.sqrt 2 / 2) ≤ β / 2 := by
    rcases le_or_gt (c * r) 0 with h | h
    · nlinarith [mul_nonneg (neg_nonneg.mpr h) (by linarith : 0 ≤ Real.sqrt 2 / 2)]
    · nlinarith [mul_le_mul_of_nonneg_left hs1 h.le]
  have hm := mul_le_mul_of_nonneg_left hcra
    (by positivity : 0 ≤ 2 * Real.pi * r ^ 2)
  have e1 : 2 * Real.pi * c * r ^ 3 * (Real.sqrt 2 / 2) =
      2 * Real.pi * r ^ 2 * (c * r * (Real.sqrt 2 / 2)) := by ring
  have e2 : 2 * Real.pi * r ^ 2 * (β / 2) = Real.pi * β * r ^ 2 := by ring
  linarith [hm, e1, e2]

end ThreeTen
end DirichletDivisor
