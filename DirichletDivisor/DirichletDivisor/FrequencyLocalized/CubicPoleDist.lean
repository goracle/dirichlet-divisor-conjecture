module

public import DirichletDivisor.FrequencyLocalized.CubicFarEval

@[expose] public section

set_option linter.style.whitespace false

/-!
# Pole-distance hypotheses for the far/near evaluators (WP C5)

The evaluators of `CubicFarEval` / `CubicZeroFreqEval` need, for the real frequency `t` and a real
centre `k₀`, a contraction ratio `ρ < 1` with `‖(k - k₀)/(t - k₀)‖ ≤ ρ` and a pole-inverse bound
`‖1/(t - k)‖ ≤ W` for all `k < s`.  Both follow from elementary distance information:

* if every `k < s` lies within `R` of `k₀` and `R < |t - k₀|`, take `ρ = R / |t - k₀|`;
* if every `k < s` is at distance `≥ δ > 0` from `t`, take `W = 1 / δ`.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Contraction ratio from a centre/radius description of the pole set. -/
theorem pole_ratio_bound (s : ℕ) (t k₀ R : ℝ) (hR0 : 0 ≤ R)
    (hR : ∀ k : ℕ, k < s → |(k : ℝ) - k₀| ≤ R) (hd : R < |t - k₀|) :
    0 ≤ R / |t - k₀| ∧ R / |t - k₀| < 1 ∧
      ∀ k : ℕ, k < s →
        ‖((k : ℂ) - (k₀ : ℂ)) / ((t : ℂ) - (k₀ : ℂ))‖ ≤ R / |t - k₀| := by
  have hpos : 0 < |t - k₀| := lt_of_le_of_lt hR0 hd
  refine ⟨div_nonneg hR0 hpos.le, (div_lt_one hpos).2 hd, fun k hk => ?_⟩
  have e : ((k : ℂ) - (k₀ : ℂ)) / ((t : ℂ) - (k₀ : ℂ)) =
      ((((k : ℝ) - k₀) / (t - k₀) : ℝ) : ℂ) := by
    push_cast
    ring
  rw [e, Complex.norm_real, Real.norm_eq_abs, abs_div]
  gcongr
  exact hR k hk

/-- The evaluator's `τ ≠ k₀` hypothesis follows from `R < |t - k₀|`. -/
theorem pole_tau_ne (t k₀ R : ℝ) (hR0 : 0 ≤ R) (hd : R < |t - k₀|) :
    (t : ℂ) ≠ (k₀ : ℂ) := by
  intro h
  have : t = k₀ := by exact_mod_cast h
  rw [this, sub_self, abs_zero] at hd
  linarith

/-- Pole-inverse bound from a minimum distance `δ` between `t` and `{0, …, s-1}`. -/
theorem pole_inv_bound (s : ℕ) (t δ : ℝ) (hδ0 : 0 < δ)
    (hδ : ∀ k : ℕ, k < s → δ ≤ |t - (k : ℝ)|) :
    ∀ k : ℕ, k < s → ‖1 / ((t : ℂ) - (k : ℂ))‖ ≤ 1 / δ := by
  intro k hk
  have e : 1 / ((t : ℂ) - (k : ℂ)) = ((1 / (t - (k : ℝ)) : ℝ) : ℂ) := by
    push_cast
    ring
  rw [e, Complex.norm_real, Real.norm_eq_abs, abs_div, abs_one]
  exact one_div_le_one_div_of_le hδ0 (hδ k hk)

/-- Non-vanishing of `t - m` from a positive minimum distance. -/
theorem pole_ne_of_dist (s : ℕ) (t δ : ℝ) (hδ0 : 0 < δ)
    (hδ : ∀ k : ℕ, k < s → δ ≤ |t - (k : ℝ)|) :
    ∀ m < s, t - (m : ℝ) ≠ 0 := by
  intro m hm h
  have := hδ m hm
  rw [h, abs_zero] at this
  linarith

end ThreeTen
end DirichletDivisor
