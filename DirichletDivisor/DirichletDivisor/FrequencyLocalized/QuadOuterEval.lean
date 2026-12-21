module

public import DirichletDivisor.FrequencyLocalized.QuadFresnelLinear

@[expose] public section

set_option linter.style.whitespace false

/-!
# Replacing the inner `x`-integral by its exact half-line value (Hiary Lemma 5.5)

On a piece `[a,b] ⊂ [0,K]` of the outer `y`-integral where the stationary point is at least
`g0` to the right of the window (`α - θy ≤ 2βw - g0`), the inner integral
`∫₀^w e((α-θy)x - βx²) dx` equals the exact value `quadHalfLineValue (α-θy) β` up to
`C/g0`, `C = 1/(√2π) + 1/(2π)`.  Integrating, the outer piece equals the outer integral of the
exact value up to `K^j (C/g0)(b-a)`.
-/

open Complex MeasureTheory intervalIntegral Filter Topology

namespace DirichletDivisor
namespace ThreeTen

theorem quadOuter_replace_inner (α β θ c w K : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (a b g0 : ℝ) (ha : 0 ≤ a) (hab : a ≤ b) (hbK : b ≤ K) (hg0 : 0 < g0)
    (hgap : ∀ y ∈ Set.Ioc a b, α - θ * y ≤ 2 * β * w - g0)
    (hint : IntervalIntegrable (fun y : ℝ =>
      (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
        quadHalfLineValue (α - θ * y) β) MeasureTheory.volume a b) :
    ‖(∫ y in a..b, quadOuterTerm α β θ c w j y) -
        ∫ y in a..b,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
            quadHalfLineValue (α - θ * y) β‖ ≤
      K ^ j * (1 / (Real.sqrt 2 * Real.pi * g0) + 1 / (2 * Real.pi * g0)) * (b - a) := by
  have hs2 : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
  rw [← intervalIntegral.integral_sub
    ((quadOuterTerm_continuous α β θ c w j).intervalIntegrable a b) hint]
  have hB : ∀ y ∈ Set.uIoc a b,
      ‖quadOuterTerm α β θ c w j y -
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
            quadHalfLineValue (α - θ * y) β‖ ≤
        K ^ j * (1 / (Real.sqrt 2 * Real.pi * g0) + 1 / (2 * Real.pi * g0)) := by
    intro y hy
    rw [Set.uIoc_of_le hab] at hy
    obtain ⟨h1, h2⟩ := hy
    have hy0 : 0 ≤ y := by linarith
    have hyK : y ≤ K := by linarith
    have hexp : ‖Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))‖ = 1 := by
      have := lin_exp_norm (c * y ^ 3) 1
      push_cast at this
      simpa using this
    have hu : ‖((y : ℂ) ^ j) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))‖ ≤ K ^ j := by
      rw [norm_mul, hexp, mul_one, norm_pow, Complex.norm_real, Real.norm_eq_abs,
        abs_of_nonneg hy0]
      exact pow_le_pow_left₀ hy0 hyK j
    have hgy := hgap y ⟨h1, h2⟩
    have hlt : α - θ * y < 2 * β * w := by linarith
    have hfin := quad_finite_interval_error (α - θ * y) β w hβ hlt
    have hgpos : g0 ≤ 2 * β * w - (α - θ * y) := by linarith
    have hm1 : 1 / (Real.sqrt 2 * Real.pi * (2 * β * w - (α - θ * y))) ≤
        1 / (Real.sqrt 2 * Real.pi * g0) :=
      one_div_le_one_div_of_le (by positivity)
        (mul_le_mul_of_nonneg_left hgpos (by positivity))
    have hm2 : 1 / (2 * Real.pi * (2 * β * w - (α - θ * y))) ≤
        1 / (2 * Real.pi * g0) :=
      one_div_le_one_div_of_le (by positivity)
        (mul_le_mul_of_nonneg_left hgpos (by positivity))
    have hbound : ‖(∫ x in (0 : ℝ)..w, quadPhase (α - θ * y) β (x : ℂ)) -
        quadHalfLineValue (α - θ * y) β‖ ≤
        1 / (Real.sqrt 2 * Real.pi * g0) + 1 / (2 * Real.pi * g0) := by
      linarith
    unfold quadOuterTerm
    rw [← mul_sub, norm_mul]
    exact mul_le_mul hu hbound (norm_nonneg _) (pow_nonneg hK j)
  have := intervalIntegral.norm_integral_le_of_norm_le_const hB
  rw [abs_of_nonneg (sub_nonneg.mpr hab)] at this
  exact this


/-- `quadHalfLineValue` is continuous in the linear coefficient. -/
theorem quadHalfLineValue_continuous (β : ℝ) :
    Continuous fun α : ℝ => quadHalfLineValue α β := by
  have hcont : Continuous fun x : ℝ => quadPhase 0 β (x : ℂ) :=
    (quadPhase_differentiable 0 β).continuous.comp Complex.continuous_ofReal
  have hI : ∀ a b : ℝ, IntervalIntegrable (fun x : ℝ => quadPhase 0 β (x : ℂ))
      MeasureTheory.volume a b := fun a b => hcont.intervalIntegrable a b
  have hprim : Continuous fun s : ℝ => ∫ x in (0 : ℝ)..s, quadPhase 0 β (x : ℂ) :=
    intervalIntegral.continuous_primitive hI 0
  unfold quadHalfLineValue
  refine Continuous.mul ?_ (continuous_const.add ?_)
  · exact Complex.continuous_exp.comp (by fun_prop)
  · exact hprim.comp (continuous_id.div_const _)

/-- The outer integrand with the exact inner value is continuous, hence integrable. -/
theorem quadOuterExact_intervalIntegrable (α β θ c : ℝ) (j : ℕ) (a b : ℝ) :
    IntervalIntegrable (fun y : ℝ =>
      (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
        quadHalfLineValue (α - θ * y) β) MeasureTheory.volume a b := by
  have hV : Continuous fun y : ℝ => quadHalfLineValue (α - θ * y) β :=
    (quadHalfLineValue_continuous β).comp (by fun_prop)
  have hfac : Continuous fun y : ℝ =>
      ((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3)) := by
    fun_prop
  exact (hfac.mul hV).intervalIntegrable a b

/-- **Outer piece = exact outer integral up to `K^j (C/g0)(b-a)`** (no integrability hypothesis). -/
theorem quadOuter_replace_inner' (α β θ c w K : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (a b g0 : ℝ) (ha : 0 ≤ a) (hab : a ≤ b) (hbK : b ≤ K) (hg0 : 0 < g0)
    (hgap : ∀ y ∈ Set.Ioc a b, α - θ * y ≤ 2 * β * w - g0) :
    ‖(∫ y in a..b, quadOuterTerm α β θ c w j y) -
        ∫ y in a..b,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
            quadHalfLineValue (α - θ * y) β‖ ≤
      K ^ j * (1 / (Real.sqrt 2 * Real.pi * g0) + 1 / (2 * Real.pi * g0)) * (b - a) :=
  quadOuter_replace_inner α β θ c w K j hβ hK a b g0 ha hab hbK hg0 hgap
    (quadOuterExact_intervalIntegrable α β θ c j a b)


/-- The exact half-line value obeys the uniform van der Corput bound. -/
theorem quadHalfLineValue_norm_le (α β : ℝ) (hβ : 0 < β) :
    ‖quadHalfLineValue α β‖ ≤ 4 / Real.sqrt β :=
  le_of_tendsto (quad_half_line_tendsto' α β hβ).norm
    (by
      filter_upwards [eventually_ge_atTop (0 : ℝ)] with t ht
      exact quad_uniform_le α β t hβ ht)

/-- With no stationary point (`α < 0`) the exact half-line value is `O(1/|α|)`. -/
theorem quadHalfLineValue_norm_le_neg (α β : ℝ) (hβ : 0 < β) (hα : α < 0) :
    ‖quadHalfLineValue α β‖ ≤
      1 / (Real.sqrt 2 * Real.pi * (-α)) + 1 / (2 * Real.pi * (-α)) :=
  le_of_tendsto (quad_half_line_tendsto' α β hβ).norm
    (by
      filter_upwards [eventually_ge_atTop (0 : ℝ)] with t ht
      exact quad_neg_alpha_le α β t hβ ht hα)

end ThreeTen
end DirichletDivisor
