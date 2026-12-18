module

public import DirichletDivisor.FrequencyLocalized.CubicXSplit

@[expose] public section

set_option linter.style.whitespace false

/-!
# Boundary-term integrals against the quadratic sum, step 1 (Hiary Lemma 5.3, WP C5)

For a linear phase `e(t x)` the `x`-integral of `F(n; a - x, b) · e(t x)` over `[w, z]` is an
*exact* weighted quadratic sum:

  `∫_w^z F(n; a-x, b) e(t x) dx = ∑_{m<n} e(a m + b m²) · J(t - m; w, z)`,
  `J(s; w, z) = ∫_w^z e(s x) dx = (e(s z) - e(s w)) / (2π i s)`  (`s ≠ 0`), `= z - w` (`s = 0`).

This is the `l = 0`, no-weight case of Hiary's (5.12) antiderivative; the `x^l` weights and the
unit-subinterval Taylor expansion (5.11) are the next steps.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset intervalIntegral

/-- `J(s; w, z) = ∫_w^z e(s x) dx`. -/
noncomputable def expIntegral (s w z : ℝ) : ℂ := ∫ x in w..z, unitPhase (s * x)

theorem expIntegral_zero (w z : ℝ) : expIntegral 0 w z = ((z - w : ℝ) : ℂ) := by
  unfold expIntegral unitPhase
  simp

theorem expIntegral_of_ne {s : ℝ} (hs : s ≠ 0) (w z : ℝ) :
    expIntegral s w z = (unitPhase (s * z) - unitPhase (s * w)) /
      (2 * (Real.pi : ℂ) * Complex.I * (s : ℂ)) := by
  set c : ℂ := 2 * (Real.pi : ℂ) * Complex.I * (s : ℂ) with hcdef
  have hc : c ≠ 0 := by
    rw [hcdef]
    have : (s : ℂ) ≠ 0 := by exact_mod_cast hs
    have hpi : (Real.pi : ℂ) ≠ 0 := by exact_mod_cast Real.pi_ne_zero
    simp [this, hpi, Complex.I_ne_zero]
  have hfun : ∀ x : ℝ, unitPhase (s * x) = Complex.exp (c * (x : ℂ)) := by
    intro x
    unfold unitPhase
    congr 1
    rw [hcdef]
    push_cast
    ring
  unfold expIntegral
  simp_rw [hfun]
  rw [integral_exp_mul_complex hc]

theorem expIntegral_norm_le (s w z : ℝ) : ‖expIntegral s w z‖ ≤ |z - w| := by
  unfold expIntegral
  have h := intervalIntegral.norm_integral_le_of_norm_le_const
    (f := fun x : ℝ => unitPhase (s * x)) (a := w) (b := z) (C := 1)
    (fun x _ => by rw [unitPhase_norm])
  simpa using h

/-- For `s ≠ 0` the integral decays like `1/(π |s|)`. -/
theorem expIntegral_norm_le_inv {s : ℝ} (hs : s ≠ 0) (w z : ℝ) :
    ‖expIntegral s w z‖ ≤ 1 / (Real.pi * |s|) := by
  rw [expIntegral_of_ne hs, norm_div]
  have hden : ‖(2 * (Real.pi : ℂ) * Complex.I * (s : ℂ))‖ = 2 * Real.pi * |s| := by
    rw [norm_mul, norm_mul, norm_mul, Complex.norm_I, Complex.norm_real, Complex.norm_real]
    simp [abs_of_pos Real.pi_pos]
  rw [hden]
  have hnum : ‖unitPhase (s * z) - unitPhase (s * w)‖ ≤ 2 := by
    calc _ ≤ ‖unitPhase (s * z)‖ + ‖unitPhase (s * w)‖ := norm_sub_le _ _
      _ = 2 := by rw [unitPhase_norm, unitPhase_norm]; norm_num
  have hpos : 0 < 2 * Real.pi * |s| := by
    have := abs_pos.mpr hs
    positivity
  calc _ ≤ 2 / (2 * Real.pi * |s|) := div_le_div_of_nonneg_right hnum hpos.le
    _ = 1 / (Real.pi * |s|) := by
      have : Real.pi * |s| ≠ 0 := by
        have := abs_pos.mpr hs
        positivity
      field_simp

/-- **Exact reduction of the linear-phase boundary integral to a weighted quadratic sum.** -/
theorem integral_quadSumF_mul_phase (n : ℕ) (a b t w z : ℝ) :
    ∫ x in w..z, quadSumF n a b x * unitPhase (t * x) =
      ∑ m ∈ range n, unitPhase (a * (m : ℝ) + b * (m : ℝ) ^ 2) * expIntegral (t - (m : ℝ)) w z := by
  have key : ∀ (x : ℝ) (m : ℕ),
      unitPhase ((a - x) * (m : ℝ) + b * (m : ℝ) ^ 2) * unitPhase (t * x) =
        unitPhase (a * (m : ℝ) + b * (m : ℝ) ^ 2) * unitPhase ((t - (m : ℝ)) * x) := by
    intro x m
    rw [← unitPhase_add, ← unitPhase_add]
    congr 1
    ring
  have hpt : ∀ x : ℝ, quadSumF n a b x * unitPhase (t * x) =
      ∑ m ∈ range n, unitPhase (a * (m : ℝ) + b * (m : ℝ) ^ 2) * unitPhase ((t - (m : ℝ)) * x) := by
    intro x
    unfold quadSumF
    rw [Finset.sum_mul]
    exact sum_congr rfl fun m _ => key x m
  have hcont : ∀ m : ℕ, Continuous fun x : ℝ =>
      unitPhase (a * (m : ℝ) + b * (m : ℝ) ^ 2) * unitPhase ((t - (m : ℝ)) * x) := fun m =>
    continuous_const.mul (unitPhase_continuous.comp (continuous_const.mul continuous_id))
  simp_rw [hpt]
  rw [integral_sum_comm _ _ _ _
    (fun m _ => (hcont m).intervalIntegrable (μ := MeasureTheory.volume) _ _)]
  refine sum_congr rfl fun m _ => ?_
  rw [intervalIntegral.integral_const_mul]
  rfl

/-- Weighted phase integral `∫_w^z g(x) e(s x) dx`. -/
noncomputable def wExpIntegral (g : ℝ → ℂ) (s w z : ℝ) : ℂ :=
  ∫ x in w..z, g x * unitPhase (s * x)

theorem wExpIntegral_norm_le (g : ℝ → ℂ) (s w z C : ℝ) (hg : ∀ x ∈ Set.uIoc w z, ‖g x‖ ≤ C) :
    ‖wExpIntegral g s w z‖ ≤ C * |z - w| := by
  unfold wExpIntegral
  refine intervalIntegral.norm_integral_le_of_norm_le_const (fun x hx => ?_)
  show ‖g x * unitPhase (s * x)‖ ≤ C
  rw [norm_mul, unitPhase_norm, mul_one]
  exact hg x hx

/-- **Weighted version of the exact reduction.**  For continuous `g`,
`∫_w^z F(n; a-x, b) g(x) e(t x) dx = ∑_{m<n} e(a m + b m²) · ∫_w^z g(x) e((t-m) x) dx`. -/
theorem integral_quadSumF_mul_weight_phase (n : ℕ) (a b t w z : ℝ) (g : ℝ → ℂ)
    (hg : Continuous g) :
    ∫ x in w..z, quadSumF n a b x * (g x * unitPhase (t * x)) =
      ∑ m ∈ range n, unitPhase (a * (m : ℝ) + b * (m : ℝ) ^ 2) *
        wExpIntegral g (t - (m : ℝ)) w z := by
  have key : ∀ (x : ℝ) (m : ℕ),
      unitPhase ((a - x) * (m : ℝ) + b * (m : ℝ) ^ 2) * (g x * unitPhase (t * x)) =
        unitPhase (a * (m : ℝ) + b * (m : ℝ) ^ 2) * (g x * unitPhase ((t - (m : ℝ)) * x)) := by
    intro x m
    have h : unitPhase ((a - x) * (m : ℝ) + b * (m : ℝ) ^ 2) * unitPhase (t * x) =
        unitPhase (a * (m : ℝ) + b * (m : ℝ) ^ 2) * unitPhase ((t - (m : ℝ)) * x) := by
      rw [← unitPhase_add, ← unitPhase_add]
      congr 1
      ring
    calc _ = (unitPhase ((a - x) * (m : ℝ) + b * (m : ℝ) ^ 2) * unitPhase (t * x)) * g x := by
          ring
      _ = _ := by rw [h]; ring
  have hpt : ∀ x : ℝ, quadSumF n a b x * (g x * unitPhase (t * x)) =
      ∑ m ∈ range n, unitPhase (a * (m : ℝ) + b * (m : ℝ) ^ 2) *
        (g x * unitPhase ((t - (m : ℝ)) * x)) := by
    intro x
    unfold quadSumF
    rw [Finset.sum_mul]
    exact sum_congr rfl fun m _ => key x m
  have hcont : ∀ m : ℕ, Continuous fun x : ℝ =>
      unitPhase (a * (m : ℝ) + b * (m : ℝ) ^ 2) * (g x * unitPhase ((t - (m : ℝ)) * x)) :=
    fun m => continuous_const.mul
      (hg.mul (unitPhase_continuous.comp (continuous_const.mul continuous_id)))
  simp_rw [hpt]
  rw [integral_sum_comm _ _ _ _
    (fun m _ => (hcont m).intervalIntegrable (μ := MeasureTheory.volume) _ _)]
  refine sum_congr rfl fun m _ => ?_
  rw [intervalIntegral.integral_const_mul]
  rfl

/-- Polynomial weights `x^l`. -/
theorem integral_quadSumF_mul_pow_phase (n l : ℕ) (a b t w z : ℝ) :
    ∫ x in w..z, quadSumF n a b x * (((x : ℂ)) ^ l * unitPhase (t * x)) =
      ∑ m ∈ range n, unitPhase (a * (m : ℝ) + b * (m : ℝ) ^ 2) *
        wExpIntegral (fun x : ℝ => ((x : ℂ)) ^ l) (t - (m : ℝ)) w z :=
  integral_quadSumF_mul_weight_phase n a b t w z (fun x : ℝ => ((x : ℂ)) ^ l)
    (by fun_prop)

/-- `|x| ≤ R` on the interval gives `‖J_l‖ ≤ R^l |z - w|`. -/
theorem wExpIntegral_pow_norm_le (l : ℕ) (s w z R : ℝ) (hw : |w| ≤ R) (hz : |z| ≤ R) :
    ‖wExpIntegral (fun x : ℝ => ((x : ℂ)) ^ l) s w z‖ ≤ R ^ l * |z - w| := by
  refine wExpIntegral_norm_le _ s w z (R ^ l) (fun x hx => ?_)
  have hxR : |x| ≤ R := by
    obtain ⟨hw1, hw2⟩ := abs_le.mp hw
    obtain ⟨hz1, hz2⟩ := abs_le.mp hz
    rw [Set.mem_uIoc] at hx
    rw [abs_le]
    rcases hx with ⟨h1, h2⟩ | ⟨h1, h2⟩ <;> constructor <;> linarith
  rw [norm_pow, Complex.norm_real, Real.norm_eq_abs]
  exact pow_le_pow_left₀ (abs_nonneg _) hxR l

end ThreeTen
end DirichletDivisor
