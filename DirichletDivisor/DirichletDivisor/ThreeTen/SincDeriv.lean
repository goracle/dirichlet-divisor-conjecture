module

public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Sinc
public import Mathlib.Analysis.Calculus.ParametricIntervalIntegral
public import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
public import Mathlib.Analysis.Calculus.IteratedDeriv.Defs

set_option linter.style.whitespace false

@[expose] public section

/-!
# Derivatives of `sinc`

Mathlib provides `Real.sinc` and its continuity, but no derivative API.  Here
`sinc u = ∫₀¹ cos (u t) dt`, so differentiating under the integral sign gives
`sincD q u = ∫₀¹ t^q cos (u t + q π/2) dt` with
`d/du (sincD q) = sincD (q+1)`, and `|sincD q u| ≤ 1` for all `q` and `u`.
Consequently `iteratedDeriv q Real.sinc = sincD q`: all derivatives of `sinc` are
bounded by one, and `sinc` is smooth.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The `q`-th derivative of `sinc`, as an integral. -/
noncomputable def sincD (q : ℕ) (u : ℝ) : ℝ :=
  ∫ t in (0 : ℝ)..1, t ^ q * Real.cos (u * t + (q : ℝ) * (Real.pi / 2))

theorem abs_pow_mul_cos_le (q : ℕ) (t y : ℝ) (ht : t ∈ Set.Ioc (0 : ℝ) 1) :
    |t ^ q * Real.cos y| ≤ 1 := by
  rw [abs_mul, abs_pow]
  have h1 : |t| ^ q ≤ 1 :=
    pow_le_one₀ (abs_nonneg _) (by rw [abs_of_pos ht.1]; exact ht.2)
  have h2 := Real.abs_cos_le_one y
  calc |t| ^ q * |Real.cos y| ≤ 1 * 1 :=
        mul_le_mul h1 h2 (abs_nonneg _) zero_le_one
    _ = 1 := one_mul 1

theorem hasDerivAt_sincD (q : ℕ) (x₀ : ℝ) :
    HasDerivAt (sincD q) (sincD (q + 1) x₀) x₀ := by
  have h := intervalIntegral.hasDerivAt_integral_of_dominated_loc_of_deriv_le
    (F := fun u t => t ^ q * Real.cos (u * t + (q : ℝ) * (Real.pi / 2)))
    (F' := fun u t => t ^ (q + 1) *
      Real.cos (u * t + ((q + 1 : ℕ) : ℝ) * (Real.pi / 2)))
    (μ := MeasureTheory.volume) (x₀ := x₀) (a := 0) (b := 1)
    (bound := fun _ => 1) (s := Set.univ)
    Filter.univ_mem
    (Filter.Eventually.of_forall fun x =>
      Continuous.aestronglyMeasurable (by
        show Continuous (fun t : ℝ =>
          t ^ q * Real.cos (x * t + (q : ℝ) * (Real.pi / 2)))
        fun_prop))
    (Continuous.intervalIntegrable (by
      show Continuous (fun t : ℝ =>
        t ^ q * Real.cos (x₀ * t + (q : ℝ) * (Real.pi / 2)))
      fun_prop) 0 1)
    (Continuous.aestronglyMeasurable (by
      show Continuous (fun t : ℝ =>
        t ^ (q + 1) * Real.cos (x₀ * t + ((q + 1 : ℕ) : ℝ) * (Real.pi / 2)))
      fun_prop))
    (Filter.Eventually.of_forall fun t ht x _ => by
      have ht' : t ∈ Set.Ioc (0 : ℝ) 1 := by
        rwa [Set.uIoc_of_le zero_le_one] at ht
      show ‖t ^ (q + 1) *
        Real.cos (x * t + ((q + 1 : ℕ) : ℝ) * (Real.pi / 2))‖ ≤ 1
      rw [Real.norm_eq_abs]
      exact abs_pow_mul_cos_le (q + 1) t _ ht')
    intervalIntegrable_const
    (Filter.Eventually.of_forall fun t _ x _ => by
      have h1 : HasDerivAt (fun x : ℝ => x * t + (q : ℝ) * (Real.pi / 2)) t x := by
        simpa using ((hasDerivAt_id x).mul_const t).add_const
          ((q : ℝ) * (Real.pi / 2))
      have h2 := (h1.cos).const_mul (t ^ q)
      convert h2 using 1
      have e : x * t + ((q + 1 : ℕ) : ℝ) * (Real.pi / 2) =
          (x * t + (q : ℝ) * (Real.pi / 2)) + Real.pi / 2 := by
        push_cast
        ring
      rw [e, Real.cos_add_pi_div_two]
      ring)
  exact h.2

theorem sincD_zero (u : ℝ) : sincD 0 u = Real.sinc u := by
  unfold sincD
  simp only [pow_zero, one_mul, Nat.cast_zero, zero_mul, add_zero]
  by_cases hu : u = 0
  · subst hu
    simp
  · rw [Real.sinc_of_ne_zero hu]
    have h := intervalIntegral.integral_comp_mul_left
      (fun x : ℝ => Real.cos x) (a := 0) (b := 1) hu
    simp only [mul_zero, mul_one, integral_cos, Real.sin_zero, sub_zero,
      smul_eq_mul] at h
    rw [h]
    field_simp

theorem abs_sincD_le_one (q : ℕ) (u : ℝ) : |sincD q u| ≤ 1 := by
  unfold sincD
  have h := intervalIntegral.norm_integral_le_of_norm_le_const (a := 0) (b := 1)
    (C := 1)
    (f := fun t : ℝ => t ^ q * Real.cos (u * t + (q : ℝ) * (Real.pi / 2)))
    (fun t ht => by
      have ht' : t ∈ Set.Ioc (0 : ℝ) 1 := by
        rwa [Set.uIoc_of_le zero_le_one] at ht
      rw [Real.norm_eq_abs]
      exact abs_pow_mul_cos_le q t _ ht')
  simpa using h

/-- All derivatives of `sinc` are the integrals `sincD q`. -/
theorem iteratedDeriv_sinc (q : ℕ) : iteratedDeriv q Real.sinc = sincD q := by
  induction q with
  | zero =>
      rw [iteratedDeriv_zero]
      funext u
      exact (sincD_zero u).symm
  | succ q ih =>
      rw [iteratedDeriv_succ, ih]
      funext x
      exact (hasDerivAt_sincD q x).deriv

theorem abs_iteratedDeriv_sinc_le_one (q : ℕ) (u : ℝ) :
    |iteratedDeriv q Real.sinc u| ≤ 1 := by
  rw [iteratedDeriv_sinc]
  exact abs_sincD_le_one q u

theorem differentiableAt_iteratedDeriv_sinc (q : ℕ) (u : ℝ) :
    DifferentiableAt ℝ (iteratedDeriv q Real.sinc) u := by
  rw [iteratedDeriv_sinc]
  exact (hasDerivAt_sincD q u).differentiableAt

end ThreeTen
end DirichletDivisor
