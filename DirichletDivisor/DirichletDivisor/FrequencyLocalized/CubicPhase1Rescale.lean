module

public import DirichletDivisor.FrequencyLocalized.CubicPhase1Levels
public import DirichletDivisor.FrequencyLocalized.CubicEndpointL53

@[expose] public section

set_option linter.style.whitespace false

/-!
# Rescaling the Lemma 5.3 objects to slope `α` (Hiary §4.1, pieces S₁/S₃/S₄ at level `i`)

At level `i` the quadratic factor is `y ↦ F(a, b; α y)`.  The substitution `z = α y` gives
`∫_u^v F(αy)·y^l·e(ty) dy = α^{-(l+1)} ∫_{αu}^{αv} F(z)·z^l·e((t/α) z) dz`, i.e. a slope-one
`l53Obj` with frequency `t/α`; this is how the endpoint terms of `cubicEMMain` are evaluated by
`lemma53_closed` at every level.
-/

open intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem weighted_rescale (s l : ℕ) (a b α t u v : ℝ) (hα : 0 < α) :
    ∫ y in u..v, quadSumF s a b (α * y) * (((y : ℂ)) ^ l * unitPhase (t * y)) =
      ((α : ℂ) ^ (l + 1))⁻¹ *
        ∫ z in (α * u)..(α * v), quadSumF s a b z * (((z : ℂ)) ^ l * unitPhase ((t / α) * z)) := by
  have := intervalIntegral.integral_comp_mul_left
    (fun z : ℝ => quadSumF s a b z * (((z : ℂ)) ^ l * unitPhase ((t / α) * z)))
    (a := u) (b := v) (c := α) hα.ne'
  have e : ∀ y : ℝ, (t / α) * (α * y) = t * y := fun y => by field_simp
  simp only [e] at this
  -- `this : ∫ F(αy)·((αy)^l·e(ty)) = α⁻¹ • ∫ F z (z^l e(..))`
  have h2 : ∀ y : ℝ, quadSumF s a b (α * y) * (((y : ℂ)) ^ l * unitPhase (t * y)) =
      ((α : ℂ) ^ l)⁻¹ * (quadSumF s a b (α * y) * ((((α * y : ℝ) : ℂ)) ^ l * unitPhase (t * y))) := by
    intro y
    have : (α : ℂ) ≠ 0 := by exact_mod_cast hα.ne'
    push_cast
    rw [mul_pow]
    field_simp
  simp_rw [h2]
  rw [intervalIntegral.integral_const_mul, this, Complex.real_smul]
  have : (α : ℂ) ≠ 0 := by exact_mod_cast hα.ne'
  push_cast
  rw [pow_succ]
  field_simp

end ThreeTen
end DirichletDivisor
