module

public import DirichletDivisor.FrequencyLocalized.GaussianContourShift

@[expose] public section

set_option linter.style.whitespace false

/-!
# `x^r`-weighted quadratic-phase integrals reduce to the unweighted one

Hiary's remainder terms (4.20)–(4.22) put powers `x^r` (and `x^r e(αxK)`) in front of the Gaussian
`e(−yx − α₁x − α₂x²)` inside the `x`-integral of Lemma 5.5.  The repo's Lemma 5.5 has no such weight.

Since `d/dx e(ax − βx²) = 2πi (a − 2βx) e(ax − βx²)`, we have, for `β ≠ 0`,

  `x · e(ax − βx²) = (a/(2β)) e(ax − βx²) − (1/(4πiβ)) d/dx e(ax − βx²)`,

and integrating by parts

  `∫₀ʷ x^{r+1} φ = (a/(2β)) ∫₀ʷ x^r φ − (1/(4πiβ)) (w^r φ(w) − 0^r φ(0)) + (r/(4πiβ)) ∫₀ʷ x^{r−1} φ`,

with `φ(x) = quadPhase a β x`.  Here `a = α − θy` is linear in `y`, so the coefficient `a/(2β)` is a
polynomial in `y` of degree 1 and the endpoint term is `e(·)` of a quadratic in `y` of degree 1 —
both of the shape the `y`-integral (Airy) side already evaluates.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem quadPhase_real_continuous (a β : ℝ) :
    Continuous fun t : ℝ => quadPhase a β (t : ℂ) :=
  (quadPhase_differentiable a β).continuous.comp Complex.continuous_ofReal

theorem hasDerivAt_quadPhase_real (a β x : ℝ) :
    HasDerivAt (fun t : ℝ => quadPhase a β (t : ℂ))
      (2 * (Real.pi : ℂ) * Complex.I * ((a : ℂ) - 2 * (β : ℂ) * (x : ℂ)) *
        quadPhase a β (x : ℂ)) x := by
  have h1 : HasDerivAt (fun t : ℝ => (t : ℂ)) 1 x := by
    simpa using (hasDerivAt_id x).ofReal_comp
  have h2 : HasDerivAt (fun t : ℝ => 2 * (Real.pi : ℂ) * Complex.I *
      ((a : ℂ) * (t : ℂ) - (β : ℂ) * (t : ℂ) ^ 2))
      (2 * (Real.pi : ℂ) * Complex.I * ((a : ℂ) * 1 - (β : ℂ) * (2 * (x : ℂ) ^ 1 * 1))) x :=
    (((h1.const_mul (a : ℂ)).sub ((h1.pow 2).const_mul (β : ℂ))).const_mul
      (2 * (Real.pi : ℂ) * Complex.I))
  have h3 := h2.cexp
  unfold quadPhase
  convert h3 using 1
  ring

/-- **The `x`-power recurrence.** -/
theorem quadPhase_xpow_succ (a β w : ℝ) (hβ : β ≠ 0) (r : ℕ) :
    (∫ x in (0 : ℝ)..w, (x : ℂ) ^ (r + 1) * quadPhase a β (x : ℂ)) =
      ((a : ℂ) / (2 * (β : ℂ))) * (∫ x in (0 : ℝ)..w, (x : ℂ) ^ r * quadPhase a β (x : ℂ))
        - (1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) *
            ((w : ℂ) ^ r * quadPhase a β (w : ℂ) - (0 : ℂ) ^ r * quadPhase a β 0)
        + ((r : ℂ) / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) *
            (∫ x in (0 : ℝ)..w, (x : ℂ) ^ (r - 1) * quadPhase a β (x : ℂ)) := by
  have hβc : (β : ℂ) ≠ 0 := by exact_mod_cast hβ
  have hpi : (Real.pi : ℂ) ≠ 0 := by exact_mod_cast Real.pi_ne_zero
  have hden : (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ)) ≠ 0 := by
    simp [hβc, hpi, Complex.I_ne_zero]
  have hφc : Continuous fun t : ℝ => quadPhase a β (t : ℂ) := quadPhase_real_continuous a β
  have hder := hasDerivAt_quadPhase_real a β
  set D : ℝ → ℂ := fun x => 2 * (Real.pi : ℂ) * Complex.I * ((a : ℂ) - 2 * (β : ℂ) * (x : ℂ)) *
    quadPhase a β (x : ℂ) with hD
  have hDc : Continuous D := by
    rw [hD]
    have : Continuous fun x : ℝ => ((a : ℂ) - 2 * (β : ℂ) * (x : ℂ)) := by fun_prop
    exact (continuous_const.mul this).mul hφc
  -- pointwise identity
  have hpt : ∀ x : ℝ, (x : ℂ) ^ (r + 1) * quadPhase a β (x : ℂ) =
      ((a : ℂ) / (2 * (β : ℂ))) * ((x : ℂ) ^ r * quadPhase a β (x : ℂ)) -
        (1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) * ((x : ℂ) ^ r * D x) := by
    intro x
    rw [hD]
    field_simp
    ring
  have hc1 : Continuous fun x : ℝ => (x : ℂ) ^ r * quadPhase a β (x : ℂ) :=
    (by fun_prop : Continuous fun x : ℝ => (x : ℂ) ^ r).mul hφc
  have hc2 : Continuous fun x : ℝ => (x : ℂ) ^ r * D x :=
    (by fun_prop : Continuous fun x : ℝ => (x : ℂ) ^ r).mul hDc
  have hint1 : IntervalIntegrable (fun x : ℝ => (x : ℂ) ^ r * quadPhase a β (x : ℂ)) volume 0 w :=
    hc1.intervalIntegrable _ _
  have hint2 : IntervalIntegrable (fun x : ℝ => (x : ℂ) ^ r * D x) volume 0 w :=
    hc2.intervalIntegrable _ _
  have hlhs : (∫ x in (0 : ℝ)..w, (x : ℂ) ^ (r + 1) * quadPhase a β (x : ℂ)) =
      ((a : ℂ) / (2 * (β : ℂ))) * (∫ x in (0 : ℝ)..w, (x : ℂ) ^ r * quadPhase a β (x : ℂ)) -
        (1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) *
          ∫ x in (0 : ℝ)..w, (x : ℂ) ^ r * D x := by
    have : (fun x : ℝ => (x : ℂ) ^ (r + 1) * quadPhase a β (x : ℂ)) =
        fun x : ℝ => ((a : ℂ) / (2 * (β : ℂ))) * ((x : ℂ) ^ r * quadPhase a β (x : ℂ)) -
          (1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) * ((x : ℂ) ^ r * D x) :=
      funext hpt
    rw [this, intervalIntegral.integral_sub (hint1.const_mul _) (hint2.const_mul _),
      intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul]
  -- integration by parts
  have hu : ∀ x ∈ Set.uIcc (0 : ℝ) w, HasDerivAt (fun t : ℝ => (t : ℂ) ^ r)
      ((r : ℂ) * (x : ℂ) ^ (r - 1)) x := fun x _ =>
    (hasDerivAt_pow r (x : ℂ)).comp_ofReal
  have hv : ∀ x ∈ Set.uIcc (0 : ℝ) w, HasDerivAt (fun t : ℝ => quadPhase a β (t : ℂ)) (D x) x := fun x _ => hder x
  have hu' : IntervalIntegrable (fun x : ℝ => (r : ℂ) * (x : ℂ) ^ (r - 1)) volume 0 w :=
    (by fun_prop : Continuous fun x : ℝ => (r : ℂ) * (x : ℂ) ^ (r - 1)).intervalIntegrable _ _
  have hv' : IntervalIntegrable D volume 0 w := hDc.intervalIntegrable _ _
  have hparts := intervalIntegral.integral_mul_deriv_eq_deriv_mul hu hv hu' hv'
  have hparts' : (∫ x in (0 : ℝ)..w, (x : ℂ) ^ r * D x) =
      ((w : ℂ) ^ r * quadPhase a β (w : ℂ) - (0 : ℂ) ^ r * quadPhase a β 0) -
        (r : ℂ) * ∫ x in (0 : ℝ)..w, (x : ℂ) ^ (r - 1) * quadPhase a β (x : ℂ) := by
    rw [hparts]
    have e : (∫ x in (0 : ℝ)..w, (r : ℂ) * (x : ℂ) ^ (r - 1) * quadPhase a β (x : ℂ)) =
        (r : ℂ) * ∫ x in (0 : ℝ)..w, (x : ℂ) ^ (r - 1) * quadPhase a β (x : ℂ) := by
      rw [← intervalIntegral.integral_const_mul]
      exact intervalIntegral.integral_congr (fun x _ => by ring)
    rw [e]
    simp
  rw [hlhs, hparts']
  ring

end ThreeTen
end DirichletDivisor
