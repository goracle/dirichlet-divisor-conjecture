module

public import DirichletDivisor.FrequencyLocalized.QuadCentral

@[expose] public section

set_option linter.style.whitespace false

/-!
# Exact half-line Fresnel value (Hiary Lemma 5.5, Gaussian identity (5.33))

The bounds in `GaussianContourShift` only estimate the rotated-contour pieces.  Here the
`α = 0` case is turned into an exact limit: along the naturals,
`∫₀^n e(-β x²) dx → e^{-iπ/4} · (1/2) √(π/(2πβ)) = e^{-iπ/4} / (2 √(2β))`.
The ray integral is the real Gaussian half-line integral, and the vertical closing
segment is `O(1/(βn))` by `quad_vertical_le`.
-/

open Complex MeasureTheory intervalIntegral Filter Topology

namespace DirichletDivisor
namespace ThreeTen

/-- The real Gaussian ray integral `∫₀^R e^{-2πβ r²} dr` tends to the half-line value. -/
theorem gaussian_ray_tendsto (β : ℝ) (hβ : 0 < β) :
    Tendsto (fun n : ℕ => ∫ r in (0 : ℝ)..((n : ℝ) * Real.sqrt 2),
        Real.exp (-(2 * Real.pi * β) * r ^ 2)) atTop
      (𝓝 (Real.sqrt (Real.pi / (2 * Real.pi * β)) / 2)) := by
  have hb : 0 < 2 * Real.pi * β := by positivity
  have hint : IntegrableOn (fun r : ℝ => Real.exp (-(2 * Real.pi * β) * r ^ 2))
      (Set.Ioi 0) :=
    (integrable_exp_neg_mul_sq hb).integrableOn
  have h1 := MeasureTheory.intervalIntegral_tendsto_integral_Ioi (0 : ℝ) hint tendsto_id
  rw [integral_gaussian_Ioi] at h1
  have hs : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
  have hlim : Tendsto (fun n : ℕ => (n : ℝ) * Real.sqrt 2) atTop atTop :=
    tendsto_natCast_atTop_atTop.atTop_mul_const hs
  exact h1.comp hlim

/-- **Exact half-line Fresnel limit** (`α = 0`): `∫₀^n e(-βx²) dx → u · (1/2)√(π/(2πβ))`,
`u = e^{-iπ/4}`. -/
theorem fresnel_half_line_tendsto (β : ℝ) (hβ : 0 < β) :
    Tendsto (fun n : ℕ => ∫ x in (0 : ℝ)..(n : ℝ), quadPhase 0 β (x : ℂ)) atTop
      (𝓝 (uRot * ((Real.sqrt (Real.pi / (2 * Real.pi * β)) / 2 : ℝ) : ℂ))) := by
  have hs : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
  have h2 : Real.sqrt 2 * Real.sqrt 2 = 2 := Real.mul_self_sqrt (by norm_num)
  have hK : ∀ n : ℕ, (n : ℝ) * Real.sqrt 2 * (Real.sqrt 2 / 2) = n := by
    intro n; linear_combination ((n : ℝ) / 2) * h2
  -- the error term
  set g : ℕ → ℝ := fun n => ∫ r in (0 : ℝ)..((n : ℝ) * Real.sqrt 2),
      Real.exp (-(2 * Real.pi * β) * r ^ 2) with hg
  have hray : ∀ n : ℕ, (∫ r in (0 : ℝ)..((n : ℝ) * Real.sqrt 2),
      quadPhase 0 β ((r : ℂ) * uRot)) = ((g n : ℝ) : ℂ) := by
    intro n
    rw [hg]
    simp only
    rw [intervalIntegral.integral_ofReal.symm]
    refine intervalIntegral.integral_congr fun r _ => ?_
    simp only
    rw [quadPhase_zero_ray]
    congr 2
    ring
  have herr : Tendsto (fun n : ℕ => (∫ x in (0 : ℝ)..(n : ℝ), quadPhase 0 β (x : ℂ)) -
      uRot * ((g n : ℝ) : ℂ)) atTop (𝓝 0) := by
    have hbound : ∀ n : ℕ, 1 ≤ n →
        ‖(∫ x in (0 : ℝ)..(n : ℝ), quadPhase 0 β (x : ℂ)) - uRot * ((g n : ℝ) : ℂ)‖ ≤
          1 / (2 * Real.pi * (2 * β * (n : ℝ))) := by
      intro n hn
      have hnpos : (0 : ℝ) < n := by exact_mod_cast hn
      have hR : 0 < (n : ℝ) * Real.sqrt 2 := by positivity
      have hα : (0 : ℝ) < 2 * β * ((n : ℝ) * Real.sqrt 2 * (Real.sqrt 2 / 2)) := by
        rw [hK n]; positivity
      have hrot := quad_rotation 0 β ((n : ℝ) * Real.sqrt 2) hβ hR hα
      rw [hK n, hray n] at hrot
      simpa using hrot
    have hlim : Tendsto (fun n : ℕ => 1 / (2 * Real.pi * (2 * β * (n : ℝ)))) atTop (𝓝 0) := by
      have h := (tendsto_natCast_atTop_atTop (R := ℝ)).const_mul_atTop
        (by positivity : (0 : ℝ) < 2 * Real.pi * (2 * β))
      have h' := h.inv_tendsto_atTop
      refine h'.congr fun n => ?_
      simp only [Pi.inv_apply, one_div]
      congr 1
      ring
    refine squeeze_zero_norm' ?_ hlim
    filter_upwards [eventually_ge_atTop 1] with n hn
    exact hbound n hn
  have hmain : Tendsto (fun n : ℕ => uRot * ((g n : ℝ) : ℂ)) atTop
      (𝓝 (uRot * ((Real.sqrt (Real.pi / (2 * Real.pi * β)) / 2 : ℝ) : ℂ))) :=
    ((Complex.continuous_ofReal.tendsto _).comp (gaussian_ray_tendsto β hβ)).const_mul uRot
  have := herr.add hmain
  simpa using this

end ThreeTen
end DirichletDivisor
