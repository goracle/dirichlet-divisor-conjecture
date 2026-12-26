module

public import Mathlib

set_option linter.style.whitespace false

@[expose] public section

/-!
# Certified trapezoid quadrature for complex-valued `C²` functions (Lemma B)

`notes/old_notes/3-10_stationary_phase_plan.md` §1 evaluates the boundary-band B-process integrals by
quadrature on a short window around the saddle.  This file gives the certified rule.

* `trap_unit_exact` : on `[x, x + η]`,
  `∫ f = η (f(x) + f(x+η))/2 + ∫ W · f''`, `W(t) = ((t-x)² - η(t-x))/2`  (two IBPs);
* `trap_unit`       : `‖∫ f - η (f(x) + f(x+η))/2‖ ≤ η³ C / 8` when `‖f''‖ ≤ C`;
* `trap_composite`  : with nodes `a + iη`, `i ≤ n`, the composite trapezoid error is
  `≤ n η³ C / 8 = (b - a) η² C / 8`.

For `f = g · e(F)` on a window where the phase moves by `V`, `C ≍ (V/w)² G`, so
`η ≍ w N^{-A/2} / V` nodes suffice: `N^{A/2} V` evaluations, polylog when `V` is.
-/

namespace DirichletDivisor
namespace ThreeTen

open Complex intervalIntegral MeasureTheory

/-- Real derivative facts for the two IBP weights, transported to `ℂ`. -/
theorem hasDerivAt_lin_C (c t : ℝ) :
    HasDerivAt (fun s : ℝ => ((s - c : ℝ) : ℂ)) ((1 : ℝ) : ℂ) t :=
  ((hasDerivAt_id' t).sub_const c).ofReal_comp

theorem hasDerivAt_W_C (x η t : ℝ) :
    HasDerivAt (fun s : ℝ => ((((s - x) * (s - x) - η * (s - x)) / 2 : ℝ) : ℂ))
      ((t - (x + η / 2) : ℝ) : ℂ) t := by
  have hl : HasDerivAt (fun s : ℝ => s - x) 1 t := (hasDerivAt_id' t).sub_const x
  have hr : HasDerivAt (fun s : ℝ => ((s - x) * (s - x) - η * (s - x)) / 2)
      (t - (x + η / 2)) t := by
    have h := ((hl.mul hl).sub (hl.const_mul η)).div_const 2
    convert h using 1
    all_goals first
      | rfl
      | ring
      | (funext s; simp only [Pi.mul_apply, Pi.sub_apply]; ring)
  exact hr.ofReal_comp

/-- **Unit trapezoid, exact.**  `∫_x^{x+η} f = η (f(x) + f(x+η))/2 + ∫ W f''`. -/
theorem trap_unit_exact (f f' f'' : ℝ → ℂ) (x η : ℝ) (hη : 0 ≤ η)
    (hf : ∀ t ∈ Set.Icc x (x + η), HasDerivAt f (f' t) t)
    (hf' : ∀ t ∈ Set.Icc x (x + η), HasDerivAt f' (f'' t) t)
    (hc'' : ContinuousOn f'' (Set.Icc x (x + η))) :
    ∫ t in x..x + η, f t
      = (η : ℂ) * (f x + f (x + η)) / 2
        + ∫ t in x..x + η, ((((t - x) * (t - x) - η * (t - x)) / 2 : ℝ) : ℂ) * f'' t := by
  have hle : x ≤ x + η := by linarith
  have huIcc : Set.uIcc x (x + η) = Set.Icc x (x + η) := Set.uIcc_of_le hle
  have hfc : ContinuousOn f (Set.Icc x (x + η)) :=
    fun t ht => (hf t ht).continuousAt.continuousWithinAt
  have hf'c : ContinuousOn f' (Set.Icc x (x + η)) :=
    fun t ht => (hf' t ht).continuousAt.continuousWithinAt
  -- first IBP: `u = t - (x + η/2)`, `u' = 1`, `v = f`
  have h1 := integral_mul_deriv_eq_deriv_mul
    (u := fun s : ℝ => ((s - (x + η / 2) : ℝ) : ℂ)) (u' := fun _ => ((1 : ℝ) : ℂ))
    (v := f) (v' := f') (a := x) (b := x + η)
    (fun t _ => hasDerivAt_lin_C (x + η / 2) t)
    (fun t ht => hf t (huIcc ▸ ht))
    intervalIntegrable_const
    (by apply ContinuousOn.intervalIntegrable; rw [huIcc]; exact hf'c)
  -- second IBP: `w = ((t-x)² - η(t-x))/2`, `w' = u`, `v = f'`
  have h2 := integral_mul_deriv_eq_deriv_mul
    (u := fun s : ℝ => ((((s - x) * (s - x) - η * (s - x)) / 2 : ℝ) : ℂ))
    (u' := fun s : ℝ => ((s - (x + η / 2) : ℝ) : ℂ))
    (v := f') (v' := f'') (a := x) (b := x + η)
    (fun t _ => hasDerivAt_W_C x η t)
    (fun t ht => hf' t (huIcc ▸ ht))
    (by
      apply ContinuousOn.intervalIntegrable
      exact (Complex.continuous_ofReal.comp
        (by fun_prop : Continuous fun s : ℝ => s - (x + η / 2))).continuousOn)
    (by apply ContinuousOn.intervalIntegrable; rw [huIcc]; exact hc'')
  have hf_int : IntervalIntegrable f volume x (x + η) := by
    apply ContinuousOn.intervalIntegrable
    rw [huIcc]
    exact hfc
  simp only [Complex.ofReal_one, one_mul] at h1
  -- values of the weights at the endpoints
  have wa : ((((x - x) * (x - x) - η * (x - x)) / 2 : ℝ) : ℂ) = 0 := by
    push_cast
    ring
  have wb : (((((x + η) - x) * ((x + η) - x) - η * ((x + η) - x)) / 2 : ℝ) : ℂ) = 0 := by
    push_cast
    ring
  rw [wa, wb] at h2
  have ub : (((x + η) - (x + η / 2) : ℝ) : ℂ) = (η : ℂ) / 2 := by
    push_cast
    ring
  have ua : ((x - (x + η / 2) : ℝ) : ℂ) = -((η : ℂ) / 2) := by
    push_cast
    ring
  rw [ub, ua] at h1
  -- `h1 : ∫ u f' = η/2 f(b) + η/2 f(a) - ∫ f`, `h2 : ∫ w f'' = 0 - 0 - ∫ u f'`
  have key : ∫ t in x..x + η, f t
      = (η : ℂ) / 2 * f (x + η) - -((η : ℂ) / 2) * f x
        - ∫ t in x..x + η, ((t - (x + η / 2) : ℝ) : ℂ) * f' t := by
    rw [h1]
    ring
  rw [key]
  have h2' : ∫ t in x..x + η, ((t - (x + η / 2) : ℝ) : ℂ) * f' t
      = -∫ t in x..x + η, ((((t - x) * (t - x) - η * (t - x)) / 2 : ℝ) : ℂ) * f'' t := by
    rw [h2]
    ring
  rw [h2']
  ring

/-- `|W| ≤ η²/8` on `[x, x + η]`. -/
theorem abs_W_le (x η t : ℝ) (ht : t ∈ Set.Icc x (x + η)) :
    |((t - x) * (t - x) - η * (t - x)) / 2| ≤ η ^ 2 / 8 := by
  obtain ⟨h0, h1⟩ := ht
  rw [abs_le]
  constructor
  · nlinarith [sq_nonneg (t - x - η / 2)]
  · nlinarith [mul_nonneg (sub_nonneg.mpr h0) (sub_nonneg.mpr h1)]

/-- **Unit trapezoid, bound.** -/
theorem trap_unit (f f' f'' : ℝ → ℂ) (x η C : ℝ) (hη : 0 ≤ η)
    (hf : ∀ t ∈ Set.Icc x (x + η), HasDerivAt f (f' t) t)
    (hf' : ∀ t ∈ Set.Icc x (x + η), HasDerivAt f' (f'' t) t)
    (hc'' : ContinuousOn f'' (Set.Icc x (x + η)))
    (hC : ∀ t ∈ Set.Icc x (x + η), ‖f'' t‖ ≤ C) :
    ‖(∫ t in x..x + η, f t) - (η : ℂ) * (f x + f (x + η)) / 2‖ ≤ η ^ 3 * C / 8 := by
  have hle : x ≤ x + η := by linarith
  have huIcc : Set.uIcc x (x + η) = Set.Icc x (x + η) := Set.uIcc_of_le hle
  rw [trap_unit_exact f f' f'' x η hη hf hf' hc'', add_sub_cancel_left]
  have hWc : Continuous (fun t : ℝ => ((((t - x) * (t - x) - η * (t - x)) / 2 : ℝ) : ℂ)) :=
    Complex.continuous_ofReal.comp (by fun_prop)
  have hint : IntervalIntegrable
      (fun t => ‖((((t - x) * (t - x) - η * (t - x)) / 2 : ℝ) : ℂ) * f'' t‖) volume x (x + η) := by
    apply ContinuousOn.intervalIntegrable
    rw [huIcc]
    exact (hWc.continuousOn.mul hc'').norm
  calc ‖∫ t in x..x + η, ((((t - x) * (t - x) - η * (t - x)) / 2 : ℝ) : ℂ) * f'' t‖
      ≤ ∫ t in x..x + η, ‖((((t - x) * (t - x) - η * (t - x)) / 2 : ℝ) : ℂ) * f'' t‖ :=
        intervalIntegral.norm_integral_le_integral_norm hle
    _ ≤ ∫ _t in x..x + η, η ^ 2 / 8 * C := by
        apply intervalIntegral.integral_mono_on hle hint intervalIntegrable_const
        intro t ht
        rw [norm_mul, Complex.norm_real, Real.norm_eq_abs]
        have hC0 : 0 ≤ C := (norm_nonneg _).trans (hC t ht)
        exact mul_le_mul (abs_W_le x η t ht) (hC t ht) (norm_nonneg _) (by positivity)
    _ = η ^ 3 * C / 8 := by
        rw [intervalIntegral.integral_const, smul_eq_mul]
        ring

/-- **Composite trapezoid.**  Nodes `a + iη`; if `a + nη ≤ B` and the hypotheses hold on
`[a, B]`, the error is at most `n η³ C / 8`. -/
theorem trap_composite (f f' f'' : ℝ → ℂ) (a η B C : ℝ) (hη : 0 ≤ η)
    (hf : ∀ t ∈ Set.Icc a B, HasDerivAt f (f' t) t)
    (hf' : ∀ t ∈ Set.Icc a B, HasDerivAt f' (f'' t) t)
    (hc'' : ContinuousOn f'' (Set.Icc a B))
    (hC : ∀ t ∈ Set.Icc a B, ‖f'' t‖ ≤ C) (n : ℕ) (hn : a + n * η ≤ B) :
    ‖(∫ t in a..a + n * η, f t)
        - ∑ i ∈ Finset.range n, (η : ℂ) * (f (a + i * η) + f (a + (i + 1) * η)) / 2‖
      ≤ n * (η ^ 3 * C / 8) := by
  induction n with
  | zero => simp
  | succ n ih =>
    have hn' : a + (n : ℝ) * η ≤ B := by
      have : (0 : ℝ) ≤ η := hη
      push_cast at hn
      linarith
    have ih' := ih hn'
    have hx0 : a ≤ a + (n : ℝ) * η := by
      have : (0 : ℝ) ≤ (n : ℝ) * η := mul_nonneg (Nat.cast_nonneg n) hη
      linarith
    have hsub : Set.Icc (a + (n : ℝ) * η) (a + (n : ℝ) * η + η) ⊆ Set.Icc a B := by
      intro t ht
      push_cast at hn
      exact ⟨hx0.trans ht.1, by linarith [ht.2]⟩
    have hunit := trap_unit f f' f'' (a + (n : ℝ) * η) η C hη
      (fun t ht => hf t (hsub ht)) (fun t ht => hf' t (hsub ht))
      (hc''.mono hsub) (fun t ht => hC t (hsub ht))
    have hfc : ContinuousOn f (Set.Icc a B) :=
      fun t ht => (hf t ht).continuousAt.continuousWithinAt
    have i1 : IntervalIntegrable f volume a (a + (n : ℝ) * η) := by
      apply ContinuousOn.intervalIntegrable
      apply hfc.mono
      intro t ht
      rw [Set.uIcc_of_le hx0] at ht
      exact ⟨ht.1, ht.2.trans hn'⟩
    have i2 : IntervalIntegrable f volume (a + (n : ℝ) * η) (a + (n : ℝ) * η + η) := by
      apply ContinuousOn.intervalIntegrable
      apply hfc.mono
      intro t ht
      rw [Set.uIcc_of_le (show a + (n : ℝ) * η ≤ a + (n : ℝ) * η + η by linarith)] at ht
      exact hsub ht
    have hadd := integral_add_adjacent_intervals i1 i2
    have e1 : a + ((n + 1 : ℕ) : ℝ) * η = a + (n : ℝ) * η + η := by
      push_cast
      ring
    have e2 : a + ((n : ℝ) + 1) * η = a + (n : ℝ) * η + η := by ring
    rw [e1, ← hadd, Finset.sum_range_succ, e2]
    have hrw : (∫ t in a..a + (n : ℝ) * η, f t) + (∫ t in a + (n : ℝ) * η..a + (n : ℝ) * η + η, f t)
        - (∑ i ∈ Finset.range n, (η : ℂ) * (f (a + i * η) + f (a + (i + 1) * η)) / 2
          + (η : ℂ) * (f (a + (n : ℝ) * η) + f (a + (n : ℝ) * η + η)) / 2)
        = ((∫ t in a..a + (n : ℝ) * η, f t)
            - ∑ i ∈ Finset.range n, (η : ℂ) * (f (a + i * η) + f (a + (i + 1) * η)) / 2)
          + ((∫ t in a + (n : ℝ) * η..a + (n : ℝ) * η + η, f t)
            - (η : ℂ) * (f (a + (n : ℝ) * η) + f (a + (n : ℝ) * η + η)) / 2) := by
      ring
    rw [hrw]
    calc _ ≤ ‖(∫ t in a..a + (n : ℝ) * η, f t)
            - ∑ i ∈ Finset.range n, (η : ℂ) * (f (a + i * η) + f (a + (i + 1) * η)) / 2‖
          + ‖(∫ t in a + (n : ℝ) * η..a + (n : ℝ) * η + η, f t)
            - (η : ℂ) * (f (a + (n : ℝ) * η) + f (a + (n : ℝ) * η + η)) / 2‖ := norm_add_le _ _
      _ ≤ (n : ℝ) * (η ^ 3 * C / 8) + η ^ 3 * C / 8 := add_le_add ih' hunit
      _ = ((n + 1 : ℕ) : ℝ) * (η ^ 3 * C / 8) := by push_cast; ring

end ThreeTen
end DirichletDivisor
