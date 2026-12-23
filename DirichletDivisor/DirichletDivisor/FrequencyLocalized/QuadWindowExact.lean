module

public import DirichletDivisor.FrequencyLocalized.QuadOuterEval

@[expose] public section

set_option linter.style.whitespace false

/-!
# Exact window identity for the inner `x`-integral

For `β > 0`, `w ≥ 0`:
`∫₀^w e(αx - βx²) dx = V(α,β) - e(αw - βw²) · V(α - 2βw, β)`,
where `V = quadHalfLineValue` is the exact half-line value.  This writes the finite window
integral as a difference of two half-line values, so the `β ≥ L` regimes (stationary point inside
or outside `[0,w]`) need no contour rotation: each half-line value is handled by the
`QuadOuter*` machinery.
-/

open Complex MeasureTheory intervalIntegral Filter Topology

namespace DirichletDivisor
namespace ThreeTen

/-- Shifting the variable by `w` factors out a constant phase and replaces `α` by `α - 2βw`. -/
theorem quadPhase_shift (α β w s : ℝ) :
    quadPhase α β ((w + s : ℝ) : ℂ) =
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * w - β * w ^ 2 : ℝ) : ℂ)) *
        quadPhase (α - 2 * β * w) β (s : ℂ) := by
  unfold quadPhase
  rw [← Complex.exp_add]
  congr 1
  push_cast
  ring

theorem quad_integral_shift (α β w t : ℝ) :
    (∫ x in w..(w + t), quadPhase α β (x : ℂ)) =
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * w - β * w ^ 2 : ℝ) : ℂ)) *
        ∫ s in (0 : ℝ)..t, quadPhase (α - 2 * β * w) β (s : ℂ) := by
  have h := intervalIntegral.integral_comp_add_left
    (fun x : ℝ => quadPhase α β (x : ℂ)) (a := (0 : ℝ)) (b := t) w
  simp only [add_zero] at h
  rw [← h]
  rw [← intervalIntegral.integral_const_mul]
  exact intervalIntegral.integral_congr (fun s _ => quadPhase_shift α β w s)

/-- **Exact window identity.** -/
theorem quad_window_exact (α β w : ℝ) (hβ : 0 < β) :
    (∫ x in (0 : ℝ)..w, quadPhase α β (x : ℂ)) =
      quadHalfLineValue α β -
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * w - β * w ^ 2 : ℝ) : ℂ)) *
          quadHalfLineValue (α - 2 * β * w) β := by
  set E : ℂ := Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * w - β * w ^ 2 : ℝ) : ℂ))
    with hE
  have hcont : Continuous fun x : ℝ => quadPhase α β (x : ℂ) :=
    (quadPhase_differentiable α β).continuous.comp Complex.continuous_ofReal
  have hI : ∀ a b : ℝ, IntervalIntegrable (fun x : ℝ => quadPhase α β (x : ℂ))
      MeasureTheory.volume a b := fun a b => hcont.intervalIntegrable a b
  have h1 : Tendsto (fun t : ℝ => ∫ x in (0 : ℝ)..(w + t), quadPhase α β (x : ℂ)) atTop
      (𝓝 (quadHalfLineValue α β)) :=
    (quad_half_line_tendsto' α β hβ).comp (tendsto_atTop_add_const_left atTop w tendsto_id)
  have h2 : Tendsto (fun t : ℝ => E * ∫ s in (0 : ℝ)..t,
      quadPhase (α - 2 * β * w) β (s : ℂ)) atTop
      (𝓝 (E * quadHalfLineValue (α - 2 * β * w) β)) :=
    (quad_half_line_tendsto' (α - 2 * β * w) β hβ).const_mul E
  have h3 := h1.sub h2
  have h4 : ∀ t : ℝ,
      (∫ x in (0 : ℝ)..(w + t), quadPhase α β (x : ℂ)) -
          E * ∫ s in (0 : ℝ)..t, quadPhase (α - 2 * β * w) β (s : ℂ) =
        ∫ x in (0 : ℝ)..w, quadPhase α β (x : ℂ) := by
    intro t
    rw [← quad_integral_shift α β w t,
      ← intervalIntegral.integral_add_adjacent_intervals (hI 0 w) (hI w (w + t))]
    ring
  have h5 : Tendsto (fun _ : ℝ => ∫ x in (0 : ℝ)..w, quadPhase α β (x : ℂ)) atTop
      (𝓝 (quadHalfLineValue α β - E * quadHalfLineValue (α - 2 * β * w) β)) := by
    refine h3.congr (fun t => h4 t)
  exact tendsto_nhds_unique tendsto_const_nhds h5

end ThreeTen
end DirichletDivisor
