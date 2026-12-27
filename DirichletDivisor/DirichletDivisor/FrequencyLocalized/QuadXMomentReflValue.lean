module

public import DirichletDivisor.FrequencyLocalized.QuadXMomentShiftValue

@[expose] public section

set_option linter.style.whitespace false

/-!
# The reflected x-moment value (for `q₂ > 0`)
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem xmoment_refl_of (η α β θ c K xa xb d : ℝ) (j r : ℕ) (V : ℂ)
    (hv : ‖(∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 (η - θ * xb) 0 j y *
        ∫ x in (0 : ℝ)..(xb - xa), (x : ℂ) ^ r *
          quadPhase ((2 * β * xb - α) - (-θ) * y) β (x : ℂ)) - V‖ ≤ d) :
    ‖(∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 η 0 j y *
        ∫ x in xa..xb, ((xb - x : ℝ) : ℂ) ^ r * quadPhase (α - θ * y) β (x : ℂ)) -
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * xb - β * xb ^ 2 : ℝ) : ℂ)) * V‖ ≤ d := by
  set ec : ℂ := Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * xb - β * xb ^ 2 : ℝ) : ℂ)) with hec
  have hec1 : ‖ec‖ = 1 := norm_exp_two_pi_I_mul_real _

  have hinner : ∀ y : ℝ, airyPhaseTerm c 0 η 0 j y *
        (∫ x in xa..xb, ((xb - x : ℝ) : ℂ) ^ r * quadPhase (α - θ * y) β (x : ℂ)) =
      ec * (airyPhaseTerm c 0 (η - θ * xb) 0 j y *
        ∫ x in (0 : ℝ)..(xb - xa), (x : ℂ) ^ r *
          quadPhase ((2 * β * xb - α) - (-θ) * y) β (x : ℂ)) := by
    intro y
    have h1 : (∫ x in xa..xb, ((xb - x : ℝ) : ℂ) ^ r * quadPhase (α - θ * y) β (x : ℂ)) =
        quadPhase (α - θ * y) β (xb : ℂ) *
          ∫ x in (0 : ℝ)..(xb - xa), (x : ℂ) ^ r *
            quadPhase (2 * β * xb - (α - θ * y)) β (x : ℂ) := by
      have := intervalIntegral.integral_comp_sub_left
        (fun t : ℝ => (t : ℂ) ^ r * quadPhase (α - θ * y) β ((xb - t : ℝ) : ℂ)) (a := xa) (b := xb) xb
      simp only [sub_self, sub_sub_cancel] at this
      rw [this, ← intervalIntegral.integral_const_mul]
      refine intervalIntegral.integral_congr (fun x _ => ?_)
      show _ = _
      rw [quadPhase_sub_shift]
      ring
    rw [h1]
    have h2 : airyPhaseTerm c 0 η 0 j y * quadPhase (α - θ * y) β (xb : ℂ) =
        ec * airyPhaseTerm c 0 (η - θ * xb) 0 j y := by
      rw [airy_mul_quadPhase_edge, airyPhaseTerm_const_factor c 0 (η - θ * xb) (α * xb - β * xb ^ 2)]
    calc _ = (airyPhaseTerm c 0 η 0 j y * quadPhase (α - θ * y) β (xb : ℂ)) *
          ∫ x in (0 : ℝ)..(xb - xa), (x : ℂ) ^ r *
            quadPhase (2 * β * xb - (α - θ * y)) β (x : ℂ) := by ring
      _ = _ := by
          rw [h2, show 2 * β * xb - (α - θ * y) = (2 * β * xb - α) - (-θ) * y by ring]; ring
  have hfun : (fun y : ℝ => airyPhaseTerm c 0 η 0 j y *
        ∫ x in xa..xb, ((xb - x : ℝ) : ℂ) ^ r * quadPhase (α - θ * y) β (x : ℂ)) =
      fun y => ec * (airyPhaseTerm c 0 (η - θ * xb) 0 j y *
        ∫ x in (0 : ℝ)..(xb - xa), (x : ℂ) ^ r *
          quadPhase ((2 * β * xb - α) - (-θ) * y) β (x : ℂ)) := funext hinner
  rw [hfun, intervalIntegral.integral_const_mul, ← mul_sub, norm_mul, hec1, one_mul]
  exact hv

/-- The explicit reflected x-moment value (`θ = 1`, unified band). -/
noncomputable def xmomentReflVal (η α β c K xa xb ε εA : ℝ) (j r R m : ℕ) : ℂ :=
  Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * xb - β * xb ^ 2 : ℝ) : ℂ)) *
    xmomentVal (η - 1 * xb) (2 * β * xb - α) β (-1) c K (xb - xa) εA j r
      (fun i => bandValAll (η - 1 * xb) (2 * β * xb - α) β c K (xb - xa) ε εA (j + i) R m)

noncomputable def xmomentReflErr (η α β c K xa xb ε εA : ℝ) (j r R m : ℕ) : ℝ :=
  xmomentErr (η - 1 * xb) (2 * β * xb - α) β (-1) c K (xb - xa) εA j r
      (fun i => bandErrAll (η - 1 * xb) (2 * β * xb - α) β c K (xb - xa) ε εA (j + i) R m)

theorem xmoment_refl_value (η α β c K xa xb ε εA : ℝ) (j r R m : ℕ) (hβ : 0 < β)
    (hK : 0 < K) (hxab : xa ≤ xb) (hε : 0 < ε) (hεA : 0 < εA) :
    ‖(∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 η 0 j y *
        ∫ x in xa..xb, ((xb - x : ℝ) : ℂ) ^ r * quadPhase (α - 1 * y) β (x : ℂ)) -
      xmomentReflVal η α β c K xa xb ε εA j r R m‖ ≤
      xmomentReflErr η α β c K xa xb ε εA j r R m := by
  have h := xmoment_outer_value (η - 1 * xb) (2 * β * xb - α) β (-1) c K (xb - xa) εA j r hβ
    hK.le (by linarith) hεA
    (fun i => bandValAll (η - 1 * xb) (2 * β * xb - α) β c K (xb - xa) ε εA (j + i) R m)
    (fun i => bandErrAll (η - 1 * xb) (2 * β * xb - α) β c K (xb - xa) ε εA (j + i) R m)
    (fun i _ => lemma55_band_all _ _ β c K (xb - xa) ε εA (j + i) R m hβ hK (by linarith) hε hεA)
  have h' : ‖(∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 (η - 1 * xb) 0 j y *
        ∫ x in (0 : ℝ)..(xb - xa), (x : ℂ) ^ r *
          quadPhase ((2 * β * xb - α) - (-1) * y) β (x : ℂ)) - _‖ ≤ _ := h
  have := xmoment_refl_of η α β 1 c K xa xb _ j r _ h'
  unfold xmomentReflVal xmomentReflErr
  exact this

end ThreeTen
end DirichletDivisor
