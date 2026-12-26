module

public import DirichletDivisor.FrequencyLocalized.QuadDyadicFar

@[expose] public section

set_option linter.style.whitespace false

/-!
# Window identities (route (B), brick 7): reflection and tail identity
-/

open Complex MeasureTheory intervalIntegral Filter Topology

namespace DirichletDivisor
namespace ThreeTen

/-- The edge phase `E = e(αw - βw²)`. -/
noncomputable def edgePhase (α β w : ℝ) : ℂ :=
  Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (((α * w - β * w ^ 2 : ℝ)) : ℂ))

theorem quadPhase_reflect (α β w x : ℝ) :
    quadPhase α β ((w - x : ℝ) : ℂ) = edgePhase α β w * quadPhase (2 * β * w - α) β (x : ℂ) := by
  unfold quadPhase edgePhase
  rw [← Complex.exp_add]
  congr 1
  push_cast
  ring

/-- **Reflection.**  `∫₀^w e(αx-βx²) = E · ∫₀^w e((2βw-α)x - βx²)`. -/
theorem window_reflect (α β w : ℝ) :
    (∫ x in (0 : ℝ)..w, quadPhase α β (x : ℂ)) =
      edgePhase α β w * ∫ x in (0 : ℝ)..w, quadPhase (2 * β * w - α) β (x : ℂ) := by
  have h := intervalIntegral.integral_comp_sub_left (fun x : ℝ => quadPhase α β (x : ℂ))
    (a := 0) (b := w) w
  simp only [sub_zero, sub_self] at h
  rw [← h, ← intervalIntegral.integral_const_mul]
  refine intervalIntegral.integral_congr (fun x _ => ?_)
  exact quadPhase_reflect α β w x

theorem quadPhase_shift_edge (α β w x : ℝ) :
    quadPhase α β ((w + x : ℝ) : ℂ) = edgePhase α β w * quadPhase (α - 2 * β * w) β (x : ℂ) := by
  unfold quadPhase edgePhase
  rw [← Complex.exp_add]
  congr 1
  push_cast
  ring

/-- **Tail identity.**  `∫₀^w e(αx-βx²) = V(α) - E(α) V(α - 2βw)`. -/
theorem window_eq_halfline (α β w : ℝ) (hβ : 0 < β) :
    (∫ x in (0 : ℝ)..w, quadPhase α β (x : ℂ)) =
      quadHalfLineValue α β - edgePhase α β w * quadHalfLineValue (α - 2 * β * w) β := by
  have h1 := quad_half_line_tendsto' α β hβ
  have h2 := (quad_half_line_tendsto' (α - 2 * β * w) β hβ).comp
    (tendsto_atTop_add_const_right atTop (-w) tendsto_id)
  have hcont : ∀ γ : ℝ, Continuous fun x : ℝ => quadPhase γ β (x : ℂ) := fun γ =>
    (quadPhase_differentiable γ β).continuous.comp Complex.continuous_ofReal
  have hfin : ∀ T : ℝ, (∫ x in (0 : ℝ)..T, quadPhase α β (x : ℂ)) =
      (∫ x in (0 : ℝ)..w, quadPhase α β (x : ℂ)) +
        edgePhase α β w * ∫ x in (0 : ℝ)..(T - w), quadPhase (α - 2 * β * w) β (x : ℂ) := by
    intro T
    rw [← intervalIntegral.integral_add_adjacent_intervals (b := w)
      ((hcont α).intervalIntegrable _ _) ((hcont α).intervalIntegrable _ _)]
    congr 1
    have := intervalIntegral.integral_comp_add_left (fun x : ℝ => quadPhase α β (x : ℂ)) w
      (a := 0) (b := T - w)
    simp only [add_zero, add_sub_cancel] at this
    rw [← this, ← intervalIntegral.integral_const_mul]
    refine intervalIntegral.integral_congr (fun x _ => ?_)
    exact quadPhase_shift_edge α β w x
  have h3 : Tendsto (fun T : ℝ => (∫ x in (0 : ℝ)..w, quadPhase α β (x : ℂ)) +
      edgePhase α β w * ∫ x in (0 : ℝ)..(T - w), quadPhase (α - 2 * β * w) β (x : ℂ)) atTop
      (𝓝 ((∫ x in (0 : ℝ)..w, quadPhase α β (x : ℂ)) +
        edgePhase α β w * quadHalfLineValue (α - 2 * β * w) β)) := by
    refine tendsto_const_nhds.add (tendsto_const_nhds.mul ?_)
    refine h2.congr (fun T => ?_)
    simp [sub_eq_add_neg]
  have h4 := tendsto_nhds_unique h1 (h3.congr (fun T => (hfin T).symm))
  rw [h4]; ring

/-- The full Gaussian value `G(q) = e(q²/4β) e^{-iπ/4}/√(2β)` (`= V(q) + V(-q)`). -/
noncomputable def gaussFull (q β : ℝ) : ℂ :=
  Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (((q ^ 2 / (4 * β) : ℝ)) : ℂ)) *
    (uRot * ((Real.sqrt (Real.pi / (2 * Real.pi * β)) : ℝ) : ℂ))

theorem halfLine_add_neg (q β : ℝ) :
    quadHalfLineValue q β + quadHalfLineValue (-q) β = gaussFull q β := by
  unfold quadHalfLineValue gaussFull
  have hneg : (-q) ^ 2 / (4 * β) = q ^ 2 / (4 * β) := by ring
  have hint : (∫ x in (0 : ℝ)..(-q / (2 * β)), quadPhase 0 β (x : ℂ)) =
      -∫ x in (0 : ℝ)..(q / (2 * β)), quadPhase 0 β (x : ℂ) := by
    have h := intervalIntegral.integral_comp_neg (fun x : ℝ => quadPhase 0 β (x : ℂ))
      (a := 0) (b := q / (2 * β))
    simp only [neg_zero] at h
    have h2 : (∫ x in (0 : ℝ)..(q / (2 * β)), quadPhase 0 β ((-x : ℝ) : ℂ)) =
        ∫ x in (0 : ℝ)..(q / (2 * β)), quadPhase 0 β (x : ℂ) :=
      intervalIntegral.integral_congr (fun x _ => by
        simpa using (quadPhase_zero_even β x))
    rw [h2] at h
    rw [neg_div, intervalIntegral.integral_symm (-(q / (2 * β))) 0, ← h]
  rw [hneg]
  rw [show (-q) / (2 * β) = -q / (2 * β) from rfl, hint]
  rw [← mul_add]
  congr 1
  push_cast
  ring

end ThreeTen
end DirichletDivisor
