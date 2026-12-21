module

public import DirichletDivisor.FrequencyLocalized.QuadFresnelExact

@[expose] public section

set_option linter.style.whitespace false

/-!
# Exact half-line limit with a linear phase (Hiary Lemma 5.5, Gaussian identity (5.33))

Completing the square, `e(αx - βx²) = e(α²/(4β)) · e(-β(x - α/(2β))²)`, so
`∫₀^t e(αx - βx²) dx → e(α²/(4β)) · (F∞ + ∫₀^{α/(2β)} e(-βu²) du)` as `t → ∞`,
where `F∞ = e^{-iπ/4}·(1/2)√(π/(2πβ))` is the exact half-line Fresnel value.
-/

open Complex MeasureTheory intervalIntegral Filter Topology

namespace DirichletDivisor
namespace ThreeTen

/-- Half-line Fresnel limit along the reals (same as `fresnel_half_line_tendsto`). -/
theorem fresnel_half_line_tendsto_real (β : ℝ) (hβ : 0 < β) :
    Tendsto (fun t : ℝ => ∫ x in (0 : ℝ)..t, quadPhase 0 β (x : ℂ)) atTop
      (𝓝 (uRot * ((Real.sqrt (Real.pi / (2 * Real.pi * β)) / 2 : ℝ) : ℂ))) := by
  have hs : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
  have h2 : Real.sqrt 2 * Real.sqrt 2 = 2 := Real.mul_self_sqrt (by norm_num)
  have hK : ∀ t : ℝ, t * Real.sqrt 2 * (Real.sqrt 2 / 2) = t := by
    intro t; linear_combination (t / 2) * h2
  have hb : 0 < 2 * Real.pi * β := by positivity
  have hint : IntegrableOn (fun r : ℝ => Real.exp (-(2 * Real.pi * β) * r ^ 2))
      (Set.Ioi 0) :=
    (integrable_exp_neg_mul_sq hb).integrableOn
  have h1 := MeasureTheory.intervalIntegral_tendsto_integral_Ioi (0 : ℝ) hint tendsto_id
  rw [integral_gaussian_Ioi] at h1
  have hlim : Tendsto (fun t : ℝ => t * Real.sqrt 2) atTop atTop :=
    tendsto_id.atTop_mul_const hs
  set g : ℝ → ℝ := fun t => ∫ r in (0 : ℝ)..(t * Real.sqrt 2),
      Real.exp (-(2 * Real.pi * β) * r ^ 2) with hg
  have hgt : Tendsto g atTop (𝓝 (Real.sqrt (Real.pi / (2 * Real.pi * β)) / 2)) :=
    h1.comp hlim
  have hray : ∀ t : ℝ, (∫ r in (0 : ℝ)..(t * Real.sqrt 2),
      quadPhase 0 β ((r : ℂ) * uRot)) = ((g t : ℝ) : ℂ) := by
    intro t
    rw [hg]
    rw [intervalIntegral.integral_ofReal.symm]
    refine intervalIntegral.integral_congr fun r _ => ?_
    rw [quadPhase_zero_ray]
    congr 2
    ring
  have herr : Tendsto (fun t : ℝ => (∫ x in (0 : ℝ)..t, quadPhase 0 β (x : ℂ)) -
      uRot * ((g t : ℝ) : ℂ)) atTop (𝓝 0) := by
    have hbound : ∀ t : ℝ, 1 ≤ t →
        ‖(∫ x in (0 : ℝ)..t, quadPhase 0 β (x : ℂ)) - uRot * ((g t : ℝ) : ℂ)‖ ≤
          1 / (2 * Real.pi * (2 * β * t)) := by
      intro t ht
      have htpos : (0 : ℝ) < t := by linarith
      have hR : 0 < t * Real.sqrt 2 := by positivity
      have hα : (0 : ℝ) < 2 * β * (t * Real.sqrt 2 * (Real.sqrt 2 / 2)) := by
        rw [hK t]; positivity
      have hrot := quad_rotation 0 β (t * Real.sqrt 2) hβ hR hα
      rw [hK t, hray t] at hrot
      simpa using hrot
    have hlim2 : Tendsto (fun t : ℝ => 1 / (2 * Real.pi * (2 * β * t))) atTop (𝓝 0) := by
      have h := tendsto_id.const_mul_atTop (by positivity : (0 : ℝ) < 2 * Real.pi * (2 * β))
      have h' := h.inv_tendsto_atTop
      refine h'.congr fun t => ?_
      simp only [Pi.inv_apply, one_div, id]
      congr 1
      ring
    refine squeeze_zero_norm' ?_ hlim2
    filter_upwards [eventually_ge_atTop 1] with t ht
    exact hbound t ht
  have hmain : Tendsto (fun t : ℝ => uRot * ((g t : ℝ) : ℂ)) atTop
      (𝓝 (uRot * ((Real.sqrt (Real.pi / (2 * Real.pi * β)) / 2 : ℝ) : ℂ))) :=
    ((Complex.continuous_ofReal.tendsto _).comp hgt).const_mul uRot
  have := herr.add hmain
  simpa using this

/-- Completing the square for the quadratic phase. -/
theorem quadPhase_complete_square (α β x : ℝ) (hβ : β ≠ 0) :
    quadPhase α β (x : ℂ) =
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (((α ^ 2 / (4 * β) : ℝ)) : ℂ)) *
        quadPhase 0 β (((x - α / (2 * β) : ℝ)) : ℂ) := by
  unfold quadPhase
  rw [← Complex.exp_add]
  congr 1
  have hβc : (β : ℂ) ≠ 0 := by exact_mod_cast hβ
  push_cast
  field_simp
  ring

/-- **Exact half-line limit with a linear phase.** -/
theorem quad_half_line_tendsto (α β : ℝ) (hβ : 0 < β) :
    Tendsto (fun t : ℝ => ∫ x in (0 : ℝ)..t, quadPhase α β (x : ℂ)) atTop
      (𝓝 (Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (((α ^ 2 / (4 * β) : ℝ)) : ℂ)) *
        (uRot * ((Real.sqrt (Real.pi / (2 * Real.pi * β)) / 2 : ℝ) : ℂ) +
          ∫ x in (0 : ℝ)..(α / (2 * β)), quadPhase 0 β (x : ℂ)))) := by
  set τ : ℝ := α / (2 * β) with hτ
  set c : ℂ := Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (((α ^ 2 / (4 * β) : ℝ)) : ℂ))
    with hc
  have hcont : Continuous fun x : ℝ => quadPhase 0 β (x : ℂ) :=
    (quadPhase_differentiable 0 β).continuous.comp Complex.continuous_ofReal
  have hI : ∀ a b : ℝ, IntervalIntegrable (fun x : ℝ => quadPhase 0 β (x : ℂ))
      MeasureTheory.volume a b := fun a b => hcont.intervalIntegrable a b
  have hneg : (∫ x in (-τ)..0, quadPhase 0 β (x : ℂ)) =
      ∫ x in (0 : ℝ)..τ, quadPhase 0 β (x : ℂ) := by
    have h := intervalIntegral.integral_comp_neg (a := 0) (b := τ)
      (fun x : ℝ => quadPhase 0 β (x : ℂ))
    simp only [neg_zero] at h
    rw [← h]
    refine intervalIntegral.integral_congr fun x _ => ?_
    exact quadPhase_zero_even β x
  have hshift : ∀ t : ℝ, (∫ x in (0 : ℝ)..t, quadPhase α β (x : ℂ)) =
      c * ((∫ x in (0 : ℝ)..τ, quadPhase 0 β (x : ℂ)) +
        ∫ x in (0 : ℝ)..(t - τ), quadPhase 0 β (x : ℂ)) := by
    intro t
    have h1 : (∫ x in (0 : ℝ)..t, quadPhase α β (x : ℂ)) =
        c * ∫ x in (0 : ℝ)..t, quadPhase 0 β (((x - τ : ℝ)) : ℂ) := by
      rw [← intervalIntegral.integral_const_mul]
      refine intervalIntegral.integral_congr fun x _ => ?_
      exact quadPhase_complete_square α β x hβ.ne'
    have h2 := intervalIntegral.integral_comp_sub_right
      (fun x : ℝ => quadPhase 0 β (x : ℂ)) (a := 0) (b := t) τ
    rw [h1, h2, zero_sub, ← intervalIntegral.integral_add_adjacent_intervals
      (hI (-τ) 0) (hI 0 (t - τ)), hneg]
  have hlim : Tendsto (fun t : ℝ => t - τ) atTop atTop := by
    simpa [sub_eq_add_neg] using tendsto_atTop_add_const_right atTop (-τ) tendsto_id
  have hF := (fresnel_half_line_tendsto_real β hβ).comp hlim
  have hmain := (hF.add (tendsto_const_nhds
    (x := ∫ x in (0 : ℝ)..τ, quadPhase 0 β (x : ℂ)))).const_mul c
  refine hmain.congr fun t => ?_
  change c * ((∫ x in (0 : ℝ)..(t - τ), quadPhase 0 β (x : ℂ)) +
    ∫ x in (0 : ℝ)..τ, quadPhase 0 β (x : ℂ)) = _
  rw [hshift t, add_comm]


/-- The exact value of `∫₀^∞ e(αx - βx²) dx` (as an improper limit). -/
noncomputable def quadHalfLineValue (α β : ℝ) : ℂ :=
  Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (((α ^ 2 / (4 * β) : ℝ)) : ℂ)) *
    (uRot * ((Real.sqrt (Real.pi / (2 * Real.pi * β)) / 2 : ℝ) : ℂ) +
      ∫ x in (0 : ℝ)..(α / (2 * β)), quadPhase 0 β (x : ℂ))

theorem quad_half_line_tendsto' (α β : ℝ) (hβ : 0 < β) :
    Tendsto (fun t : ℝ => ∫ x in (0 : ℝ)..t, quadPhase α β (x : ℂ)) atTop
      (𝓝 (quadHalfLineValue α β)) :=
  quad_half_line_tendsto α β hβ

/-- **Finite interval versus the exact half-line value.**  If `α < 2βK`, then
`‖∫₀^K e(αx - βx²) dx - V‖ ≤ 1/(√2 π g) + 1/(2π g)`, `g = 2βK - α`. -/
theorem quad_finite_interval_error (α β K : ℝ) (hβ : 0 < β) (hg : α < 2 * β * K) :
    ‖(∫ x in (0 : ℝ)..K, quadPhase α β (x : ℂ)) - quadHalfLineValue α β‖ ≤
      1 / (Real.sqrt 2 * Real.pi * (2 * β * K - α)) +
        1 / (2 * Real.pi * (2 * β * K - α)) := by
  have hlim := quad_half_line_tendsto' α β hβ
  have hcont : Continuous fun x : ℝ => quadPhase α β (x : ℂ) :=
    (quadPhase_differentiable α β).continuous.comp Complex.continuous_ofReal
  have hI : ∀ a b : ℝ, IntervalIntegrable (fun x : ℝ => quadPhase α β (x : ℂ))
      MeasureTheory.volume a b := fun a b => hcont.intervalIntegrable a b
  have hev : ∀ᶠ t : ℝ in atTop,
      ‖(∫ x in (0 : ℝ)..K, quadPhase α β (x : ℂ)) -
          ∫ x in (0 : ℝ)..t, quadPhase α β (x : ℂ)‖ ≤
        1 / (Real.sqrt 2 * Real.pi * (2 * β * K - α)) +
          1 / (2 * Real.pi * (2 * β * K - α)) := by
    filter_upwards [eventually_ge_atTop K] with t ht
    have hb := quad_interval_le α β K t hβ ht hg
    rw [norm_sub_rev, intervalIntegral.integral_interval_sub_left (hI 0 t) (hI 0 K)]
    exact hb
  have h2 : Tendsto (fun t : ℝ =>
      ‖(∫ x in (0 : ℝ)..K, quadPhase α β (x : ℂ)) -
          ∫ x in (0 : ℝ)..t, quadPhase α β (x : ℂ)‖) atTop
      (𝓝 ‖(∫ x in (0 : ℝ)..K, quadPhase α β (x : ℂ)) - quadHalfLineValue α β‖) :=
    (tendsto_const_nhds.sub hlim).norm
  exact le_of_tendsto h2 hev

end ThreeTen
end DirichletDivisor
