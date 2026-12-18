module

public import DirichletDivisor.FrequencyLocalized.CubicBoundaryIntegral

@[expose] public section

set_option linter.style.whitespace false

/-!
# Integration-by-parts recursion for `∫ x^l e(s x) dx` (Hiary (5.12), WP C5)

With `c = 2π i s ≠ 0` and `J_l = ∫_w^z x^l e(s x) dx`:

  `J_{l+1} = (z^{l+1} e(s z) - w^{l+1} e(s w)) / c - ((l+1)/c) · J_l`,   `J_0 = (e(sz) - e(sw))/c`.

So every weighted boundary integral is an explicit finite combination of `e(s z)`, `e(s w)`,
with polynomial coefficients in `z, w` and powers of `1/c`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset intervalIntegral

theorem hasDerivAt_pow_cexp (l : ℕ) (c : ℂ) (hc : c ≠ 0) (x : ℝ) :
    HasDerivAt (fun y : ℝ => ((y : ℂ)) ^ (l + 1) * Complex.exp (c * (y : ℂ)) / c)
      ((((l + 1 : ℕ) : ℂ) * (x : ℂ) ^ l * Complex.exp (c * (x : ℂ))) / c +
        (x : ℂ) ^ (l + 1) * Complex.exp (c * (x : ℂ))) x := by
  have hp := hasDerivAt_pow (l + 1) (x : ℂ)
  have he : HasDerivAt (fun z : ℂ => Complex.exp (c * z)) (Complex.exp (c * (x : ℂ)) * c)
      (x : ℂ) := by
    have := ((hasDerivAt_id (x : ℂ)).const_mul c).cexp
    simpa using this
  have h := (hp.mul he).div_const c
  have h2 : HasDerivAt (fun z : ℂ => z ^ (l + 1) * Complex.exp (c * z) / c)
      ((((l + 1 : ℕ) : ℂ) * (x : ℂ) ^ l * Complex.exp (c * (x : ℂ))) / c +
        (x : ℂ) ^ (l + 1) * Complex.exp (c * (x : ℂ))) (x : ℂ) := by
    convert h using 1
    simp only [Nat.add_sub_cancel]
    field_simp
  exact h2.comp_ofReal

theorem wExpIntegral_pow_eq_cexp (l : ℕ) (s w z : ℝ) :
    wExpIntegral (fun x : ℝ => ((x : ℂ)) ^ l) s w z =
      ∫ x in w..z, ((x : ℂ)) ^ l * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (s : ℂ) * (x : ℂ)) := by
  unfold wExpIntegral unitPhase
  refine intervalIntegral.integral_congr (fun x _ => ?_)
  show ((x : ℂ)) ^ l * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (((s * x : ℝ)) : ℂ)) =
    ((x : ℂ)) ^ l * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (s : ℂ) * (x : ℂ))
  have h : (((s * x : ℝ)) : ℂ) = (s : ℂ) * (x : ℂ) := by push_cast; ring
  rw [h]
  ring_nf

theorem wExpIntegral_pow_succ {s : ℝ} (hs : s ≠ 0) (l : ℕ) (w z : ℝ) :
    wExpIntegral (fun x : ℝ => ((x : ℂ)) ^ (l + 1)) s w z =
      ((z : ℂ) ^ (l + 1) * unitPhase (s * z) - (w : ℂ) ^ (l + 1) * unitPhase (s * w)) /
          (2 * (Real.pi : ℂ) * Complex.I * (s : ℂ)) -
        (((l + 1 : ℕ) : ℂ) / (2 * (Real.pi : ℂ) * Complex.I * (s : ℂ))) *
          wExpIntegral (fun x : ℝ => ((x : ℂ)) ^ l) s w z := by
  set c : ℂ := 2 * (Real.pi : ℂ) * Complex.I * (s : ℂ) with hcdef
  have hc : c ≠ 0 := by
    rw [hcdef]
    have : (s : ℂ) ≠ 0 := by exact_mod_cast hs
    have hpi : (Real.pi : ℂ) ≠ 0 := by exact_mod_cast Real.pi_ne_zero
    simp [this, hpi, Complex.I_ne_zero]
  have hphase : ∀ x : ℝ, unitPhase (s * x) = Complex.exp (c * (x : ℂ)) := by
    intro x
    unfold unitPhase
    congr 1
    rw [hcdef]
    push_cast
    ring
  have hJ : ∀ n : ℕ, wExpIntegral (fun x : ℝ => ((x : ℂ)) ^ n) s w z =
      ∫ x in w..z, ((x : ℂ)) ^ n * Complex.exp (c * (x : ℂ)) :=
    fun n => wExpIntegral_pow_eq_cexp n s w z
  rw [hJ, hJ, hphase, hphase]
  have hcont : ∀ n : ℕ, Continuous fun x : ℝ => ((x : ℂ)) ^ n * Complex.exp (c * (x : ℂ)) := by
    intro n
    first | fun_prop | continuity
  have hderiv : ∀ x ∈ Set.uIcc w z,
      HasDerivAt (fun y : ℝ => ((y : ℂ)) ^ (l + 1) * Complex.exp (c * (y : ℂ)) / c)
        ((((l + 1 : ℕ) : ℂ) * (x : ℂ) ^ l * Complex.exp (c * (x : ℂ))) / c +
          (x : ℂ) ^ (l + 1) * Complex.exp (c * (x : ℂ))) x :=
    fun x _ => hasDerivAt_pow_cexp l c hc x
  have hpt : ∀ x : ℝ,
      (((l + 1 : ℕ) : ℂ) * (x : ℂ) ^ l * Complex.exp (c * (x : ℂ))) / c +
          (x : ℂ) ^ (l + 1) * Complex.exp (c * (x : ℂ)) =
        (((l + 1 : ℕ) : ℂ) / c) * ((x : ℂ) ^ l * Complex.exp (c * (x : ℂ))) +
          (x : ℂ) ^ (l + 1) * Complex.exp (c * (x : ℂ)) := fun x => by ring
  have hint := intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv
    (by
      simp_rw [hpt]
      exact ((continuous_const.mul (hcont l)).add (hcont (l + 1))).intervalIntegrable _ _)
  simp_rw [hpt] at hint
  have hi1 : IntervalIntegrable
      (fun y : ℝ => ((l + 1 : ℕ) : ℂ) / c * (((y : ℂ)) ^ l * Complex.exp (c * (y : ℂ))))
      MeasureTheory.volume w z :=
    (continuous_const.mul (hcont l)).intervalIntegrable _ _
  have hi2 : IntervalIntegrable
      (fun y : ℝ => ((y : ℂ)) ^ (l + 1) * Complex.exp (c * (y : ℂ)))
      MeasureTheory.volume w z :=
    (hcont (l + 1)).intervalIntegrable _ _
  rw [intervalIntegral.integral_add hi1 hi2, intervalIntegral.integral_const_mul] at hint
  have e1 : ((z : ℂ) ^ (l + 1) * Complex.exp (c * (z : ℂ)) - (w : ℂ) ^ (l + 1) *
      Complex.exp (c * (w : ℂ))) / c =
      (z : ℂ) ^ (l + 1) * Complex.exp (c * (z : ℂ)) / c -
        (w : ℂ) ^ (l + 1) * Complex.exp (c * (w : ℂ)) / c := by ring
  rw [e1]
  linear_combination hint
