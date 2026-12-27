module

public import DirichletDivisor.FrequencyLocalized.QuadPhase1Tables
public import DirichletDivisor.FrequencyLocalized.CubicPhase1Rescale
public import DirichletDivisor.FrequencyLocalized.CubicEndpointL53

@[expose] public section

set_option linter.style.whitespace false

/-!
# Phase 1 endpoint moments as slope-one quadratic-sum moments

`l53G` of the level-`i` theta factor (shifted by `h`) equals a rescaled `l53Obj`, the object that
`lemma53_near_explicit_cost` evaluates.
-/

open intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem weighted_rescale_ne (s l : ℕ) (a b α t u v : ℝ) (hα : α ≠ 0) :
    ∫ y in u..v, quadSumF s a b (α * y) * (((y : ℂ)) ^ l * unitPhase (t * y)) =
      ((α : ℂ) ^ (l + 1))⁻¹ *
        ∫ z in (α * u)..(α * v), quadSumF s a b z * (((z : ℂ)) ^ l * unitPhase ((t / α) * z)) := by
  have := intervalIntegral.integral_comp_mul_left
    (fun z : ℝ => quadSumF s a b z * (((z : ℂ)) ^ l * unitPhase ((t / α) * z)))
    (a := u) (b := v) (c := α) hα
  have e : ∀ y : ℝ, (t / α) * (α * y) = t * y := fun y => by field_simp
  simp only [e] at this
  have h2 : ∀ y : ℝ, quadSumF s a b (α * y) * (((y : ℂ)) ^ l * unitPhase (t * y)) =
      ((α : ℂ) ^ l)⁻¹ * (quadSumF s a b (α * y) * ((((α * y : ℝ) : ℂ)) ^ l * unitPhase (t * y))) := by
    intro y
    have : (α : ℂ) ≠ 0 := by exact_mod_cast hα
    push_cast
    rw [mul_pow]
    field_simp
  simp_rw [h2]
  rw [intervalIntegral.integral_const_mul, this, Complex.real_smul]
  have : (α : ℂ) ≠ 0 := by exact_mod_cast hα
  push_cast
  rw [pow_succ]
  field_simp

/-- The level-`i` shifted theta factor as a slope-`α` quadratic sum, `α = -αG/2^i`. -/
theorem phase1G_theta_shift_eq (n0 : ℕ) (a0 αG b0 h : ℝ) (i : ℕ) (y : ℝ) :
    phase1G (thetaG0 n0 a0 αG b0) i (y - h) =
      quadSumF n0 (a0 - αG / 2 ^ i * h) b0 ((-(αG / 2 ^ i)) * y) := by
  rw [phase1G_theta]
  unfold thetaSum quadSumF phase1State
  refine Finset.sum_congr rfl fun k _ => ?_
  congr 1
  ring

theorem l53G_theta_eq_obj (n0 : ℕ) (a0 αG b0 h : ℝ) (i l : ℕ) (hα : αG ≠ 0) (t w z : ℝ) :
    l53G (fun y => phase1G (thetaG0 n0 a0 αG b0) i (y - h)) l t w z =
      (((-(αG / 2 ^ i) : ℝ) : ℂ) ^ (l + 1))⁻¹ *
        l53Obj n0 l (a0 - αG / 2 ^ i * h) b0 (t / (-(αG / 2 ^ i)))
          ((-(αG / 2 ^ i)) * w) ((-(αG / 2 ^ i)) * z) := by
  have hne : (-(αG / 2 ^ i)) ≠ 0 := by
    have : (2 : ℝ) ^ i ≠ 0 := by positivity
    simpa [this] using hα
  unfold l53G l53Obj
  have : ∀ y : ℝ, phase1G (thetaG0 n0 a0 αG b0) i (y - h) * (((y : ℂ)) ^ l * unitPhase (t * y)) =
      quadSumF n0 (a0 - αG / 2 ^ i * h) b0 ((-(αG / 2 ^ i)) * y) *
        (((y : ℂ)) ^ l * unitPhase (t * y)) := fun y => by rw [phase1G_theta_shift_eq]
  simp_rw [this]
  exact weighted_rescale_ne _ _ _ _ _ _ _ _ hne

end ThreeTen
end DirichletDivisor
