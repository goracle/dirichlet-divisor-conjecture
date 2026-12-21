module

public import TauCeti.Analysis.SpecialFunctions.Airy.RealIntegral

@[expose] public section

set_option linter.style.whitespace false

/-!
# The cubic oscillatory integral `∫₀^∞ e(c y³ + x y) dy` is an Airy integral (WP C6, via Tau Ceti)

Tau Ceti proves `∫₀^R exp(i(t³/3 + ξ t)) dt → π (Ai(ξ) + i Gi(ξ))`
(`TauCeti.tendstoLocallyUniformly_integral_cexp_I_mul_cube_div_three_add_mul`).  Substituting
`t = λ y` with `λ³ = 6π c` turns `exp(i(t³/3 + ξ t))` into `e(c y³ + x y)` for `ξ = 2π x / λ`:

`∫₀^R e(c y³ + x y) dy → λ⁻¹ π (Ai(ξ) + i Gi(ξ))`  as `R → ∞`.

This is the Airy-type integral that appears in Hiary's Lemmas 5.5/5.6.
-/

open Complex Filter MeasureTheory Set
open scoped Real Topology

namespace DirichletDivisor
namespace ThreeTen

/-- A positive real cube root of `6 π c`. -/
theorem exists_cubic_scale (c : ℝ) (hc : 0 < c) :
    ∃ lam : ℝ, 0 < lam ∧ lam ^ 3 = 6 * Real.pi * c := by
  have hpos : 0 < 6 * Real.pi * c := by positivity
  refine ⟨(6 * Real.pi * c) ^ (1 / 3 : ℝ), Real.rpow_pos_of_pos hpos _, ?_⟩
  rw [← Real.rpow_natCast, ← Real.rpow_mul hpos.le]
  norm_num

/-- **The cubic oscillatory integral as an Airy integral.** -/
theorem cubic_oscillatory_limit (c x lam : ℝ) (hlam : 0 < lam)
    (hlam3 : lam ^ 3 = 6 * Real.pi * c) :
    Tendsto (fun R : ℝ => ∫ y in (0 : ℝ)..R,
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c * y ^ 3 + x * y : ℝ) : ℂ)))
      atTop
      (𝓝 ((lam : ℂ)⁻¹ * ((Real.pi : ℂ) *
        (TauCeti.airyAi ((2 * Real.pi * x / lam : ℝ) : ℂ) +
          Complex.I * TauCeti.scorerGi ((2 * Real.pi * x / lam : ℝ) : ℂ))))) := by
  set ξ : ℝ := 2 * Real.pi * x / lam with hξdef
  have hlim := (tendstoLocallyUniformlyOn_univ.mpr
    TauCeti.tendstoLocallyUniformly_integral_cexp_I_mul_cube_div_three_add_mul).tendsto_at
    (mem_univ ξ)
  have hcomp := hlim.comp (tendsto_id.const_mul_atTop hlam)
  have h2 := hcomp.const_mul ((lam : ℂ)⁻¹)
  have hlamne : lam ≠ 0 := hlam.ne'
  have hlamne' : (lam : ℂ) ≠ 0 := by exact_mod_cast hlamne
  have hlam3c : (lam : ℂ) ^ 3 = 6 * (Real.pi : ℂ) * (c : ℂ) := by exact_mod_cast hlam3
  have hξ : ((2 * Real.pi * x / lam : ℝ) : ℂ) * (lam : ℂ) = 2 * (Real.pi : ℂ) * (x : ℂ) := by
    push_cast
    field_simp
  have key : ∀ y : ℝ,
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c * y ^ 3 + x * y : ℝ) : ℂ)) =
        (fun t : ℝ => Complex.exp (Complex.I * ((t : ℂ) ^ 3 / 3 + (ξ : ℂ) * (t : ℂ))))
          (lam * y) := by
    intro y
    simp only []
    congr 1
    push_cast
    linear_combination (-(Complex.I * (y : ℂ) ^ 3 / 3)) * hlam3c +
      (-(Complex.I * (y : ℂ))) * hξ
  refine h2.congr (fun R => ?_)
  have hc := intervalIntegral.integral_comp_mul_left (a := 0) (b := R)
    (fun t : ℝ => Complex.exp (Complex.I * ((t : ℂ) ^ 3 / 3 + (ξ : ℂ) * (t : ℂ)))) hlamne
  rw [mul_zero] at hc
  have e : (∫ y in (0 : ℝ)..R,
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c * y ^ 3 + x * y : ℝ) : ℂ))) =
      ∫ y in (0 : ℝ)..R,
        (fun t : ℝ => Complex.exp (Complex.I * ((t : ℂ) ^ 3 / 3 + (ξ : ℂ) * (t : ℂ))))
          (lam * y) :=
    intervalIntegral.integral_congr (fun y _ => key y)
  rw [e, hc, Complex.real_smul, Complex.ofReal_inv]
  rfl

end ThreeTen
end DirichletDivisor
