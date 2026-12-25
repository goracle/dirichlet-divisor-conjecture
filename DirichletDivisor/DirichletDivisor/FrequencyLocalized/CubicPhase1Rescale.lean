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

open Polynomial Finset in
/-- Slope-`α` endpoint expansion: every endpoint contribution of `∫ F(αx)·cubicEMMain` is a
combination of slope-one `l53Obj`s with frequency `y/α` on `[αw, αz]`. -/
noncomputable def emEndpointL53α (K j n m : ℕ) (a b c α : ℝ) (y : ℝ) (w z : ℝ) : ℂ :=
  unitPhase (c * y ^ 3) *
    ∑ l ∈ range (m + 1), (cubicPX K j c m l).eval ((y : ℂ)) *
      (((α : ℂ) ^ (l + 1))⁻¹ * l53Obj n l a b (y / α) (α * w) (α * z))

open Polynomial Finset in
theorem quadSumF_alpha_mul_cubicP_integral_eq (K j n m : ℕ) (a b c α : ℝ) (hα : 0 < α) (y : ℝ)
    (w z : ℝ) :
    (∫ x in w..z, quadSumF n a b (α * x) *
        ((cubicP K j x c m).eval ((y : ℂ)) * unitPhase (c * y ^ 3 + x * y)))
      = emEndpointL53α K j n m a b c α y w z := by
  have hpt : ∀ x : ℝ, quadSumF n a b (α * x) *
      ((cubicP K j x c m).eval ((y : ℂ)) * unitPhase (c * y ^ 3 + x * y))
      = ∑ l ∈ range (m + 1),
          (unitPhase (c * y ^ 3) * (cubicPX K j c m l).eval ((y : ℂ))) *
            (quadSumF n a b (α * x) * (((x : ℂ)) ^ l * unitPhase (y * x))) := by
    intro x
    have hadd : unitPhase (c * y ^ 3 + x * y) = unitPhase (c * y ^ 3) * unitPhase (y * x) := by
      rw [show c * y ^ 3 + x * y = c * y ^ 3 + y * x by ring, unitPhase_add]
    rw [hadd, cubicP_eq_sum_x_pow K j x c m]
    have heval : ((∑ l ∈ range (m + 1), C (((x : ℂ)) ^ l) * cubicPX K j c m l).eval ((y : ℂ)))
        = ∑ l ∈ range (m + 1), ((x : ℂ)) ^ l * (cubicPX K j c m l).eval ((y : ℂ)) := by
      rw [Polynomial.eval_finsetSum]
      exact Finset.sum_congr rfl fun l _ => by rw [eval_mul, eval_C]
    rw [heval]
    rw [Finset.sum_mul, Finset.mul_sum]
    exact Finset.sum_congr rfl fun l _ => by ring
  have hcont : ∀ l : ℕ, Continuous fun x : ℝ =>
      quadSumF n a b (α * x) * (((x : ℂ)) ^ l * unitPhase (y * x)) := by
    intro l
    have h1 : Continuous fun x : ℝ => quadSumF n a b (α * x) :=
      (quadSumF_continuous n a b).comp (continuous_const.mul continuous_id)
    have h2 : Continuous fun x : ℝ => unitPhase (y * x) :=
      unitPhase_continuous.comp (continuous_const.mul continuous_id)
    exact h1.mul ((Complex.continuous_ofReal.pow l).mul h2)
  have hint : ∀ l ∈ range (m + 1), IntervalIntegrable
      (fun x : ℝ => (unitPhase (c * y ^ 3) * (cubicPX K j c m l).eval ((y : ℂ))) *
        (quadSumF n a b (α * x) * (((x : ℂ)) ^ l * unitPhase (y * x)))) MeasureTheory.volume w z :=
    fun l _ => (continuous_const.mul (hcont l)).intervalIntegrable w z
  simp only [hpt]
  rw [intervalIntegral.integral_finsetSum hint]
  unfold emEndpointL53α
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun l _ => ?_
  rw [intervalIntegral.integral_const_mul, weighted_rescale n l a b α y w z hα]
  unfold l53Obj
  ring

end ThreeTen
end DirichletDivisor
