module

public import DirichletDivisor.FrequencyLocalized.QuadXMomentShift
public import DirichletDivisor.FrequencyLocalized.QuadXMomentValue
public import DirichletDivisor.FrequencyLocalized.Lemma55BandAll

@[expose] public section

set_option linter.style.whitespace false

/-!
# The shifted x-moment value and the unified band
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem xmoment_shifted_of (η α β θ c K xa xb d : ℝ) (j r : ℕ) (V : ℂ)
    (hv : ‖(∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 (η - θ * xa) 0 j y *
        ∫ x in (0 : ℝ)..(xb - xa), (x : ℂ) ^ r * quadPhase ((α - 2 * β * xa) - θ * y) β (x : ℂ)) - V‖ ≤ d) :
    ‖(∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 η 0 j y *
        ∫ x in xa..xb, ((x - xa : ℝ) : ℂ) ^ r * quadPhase (α - θ * y) β (x : ℂ)) -
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * xa - β * xa ^ 2 : ℝ) : ℂ)) * V‖ ≤ d := by
  set ec : ℂ := Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * xa - β * xa ^ 2 : ℝ) : ℂ)) with hec
  have hec1 : ‖ec‖ = 1 := norm_exp_two_pi_I_mul_real _

  have hinner : ∀ y : ℝ, airyPhaseTerm c 0 η 0 j y *
        (∫ x in xa..xb, ((x - xa : ℝ) : ℂ) ^ r * quadPhase (α - θ * y) β (x : ℂ)) =
      ec * (airyPhaseTerm c 0 (η - θ * xa) 0 j y *
        ∫ x in (0 : ℝ)..(xb - xa), (x : ℂ) ^ r * quadPhase ((α - 2 * β * xa) - θ * y) β (x : ℂ)) := by
    intro y
    have h1 : (∫ x in xa..xb, ((x - xa : ℝ) : ℂ) ^ r * quadPhase (α - θ * y) β (x : ℂ)) =
        quadPhase (α - θ * y) β (xa : ℂ) *
          ∫ x in (0 : ℝ)..(xb - xa), (x : ℂ) ^ r *
            quadPhase ((α - θ * y) - 2 * β * xa) β (x : ℂ) := by
      have := intervalIntegral.integral_comp_add_left
        (fun x : ℝ => ((x - xa : ℝ) : ℂ) ^ r * quadPhase (α - θ * y) β (x : ℂ)) xa
        (a := 0) (b := xb - xa)
      simp only [add_zero, add_sub_cancel] at this
      rw [← this, ← intervalIntegral.integral_const_mul]
      refine intervalIntegral.integral_congr (fun x _ => ?_)
      show _ = _
      rw [quadPhase_add_shift, show xa + x - xa = x by ring]
      ring
    rw [h1]
    have h2 : airyPhaseTerm c 0 η 0 j y * quadPhase (α - θ * y) β (xa : ℂ) =
        ec * airyPhaseTerm c 0 (η - θ * xa) 0 j y := by
      rw [airy_mul_quadPhase_edge, airyPhaseTerm_const_factor c 0 (η - θ * xa) (α * xa - β * xa ^ 2)]
    calc _ = (airyPhaseTerm c 0 η 0 j y * quadPhase (α - θ * y) β (xa : ℂ)) *
          ∫ x in (0 : ℝ)..(xb - xa), (x : ℂ) ^ r * quadPhase ((α - θ * y) - 2 * β * xa) β (x : ℂ) := by ring
      _ = _ := by rw [h2, show (α - θ * y) - 2 * β * xa = (α - 2 * β * xa) - θ * y by ring]; ring
  have hfun : (fun y : ℝ => airyPhaseTerm c 0 η 0 j y *
        ∫ x in xa..xb, ((x - xa : ℝ) : ℂ) ^ r * quadPhase (α - θ * y) β (x : ℂ)) =
      fun y => ec * (airyPhaseTerm c 0 (η - θ * xa) 0 j y *
        ∫ x in (0 : ℝ)..(xb - xa), (x : ℂ) ^ r * quadPhase ((α - 2 * β * xa) - θ * y) β (x : ℂ)) :=
    funext hinner
  rw [hfun, intervalIntegral.integral_const_mul, ← mul_sub, norm_mul, hec1, one_mul]
  exact hv

/-- The explicit shifted x-moment value (`θ = -1`, unified band). -/
noncomputable def xmomentShiftVal (η α β c K xa xb ε εA : ℝ) (j r R m : ℕ) : ℂ :=
  Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * xa - β * xa ^ 2 : ℝ) : ℂ)) *
    xmomentVal (η - (-1) * xa) (α - 2 * β * xa) β (-1) c K (xb - xa) εA j r
      (fun i => bandValAll (η - (-1) * xa) (α - 2 * β * xa) β c K (xb - xa) ε εA (j + i) R m)

noncomputable def xmomentShiftErr (η α β c K xa xb ε εA : ℝ) (j r R m : ℕ) : ℝ :=
  xmomentErr (η - (-1) * xa) (α - 2 * β * xa) β (-1) c K (xb - xa) εA j r
      (fun i => bandErrAll (η - (-1) * xa) (α - 2 * β * xa) β c K (xb - xa) ε εA (j + i) R m)

theorem xmoment_shifted_value (η α β c K xa xb ε εA : ℝ) (j r R m : ℕ) (hβ : 0 < β)
    (hK : 0 < K) (hxab : xa ≤ xb) (hε : 0 < ε) (hεA : 0 < εA) :
    ‖(∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 η 0 j y *
        ∫ x in xa..xb, ((x - xa : ℝ) : ℂ) ^ r * quadPhase (α - (-1) * y) β (x : ℂ)) -
      xmomentShiftVal η α β c K xa xb ε εA j r R m‖ ≤
      xmomentShiftErr η α β c K xa xb ε εA j r R m := by
  have h := xmoment_outer_value (η - (-1) * xa) (α - 2 * β * xa) β (-1) c K (xb - xa) εA j r hβ
    hK.le (by linarith) hεA
    (fun i => bandValAll (η - (-1) * xa) (α - 2 * β * xa) β c K (xb - xa) ε εA (j + i) R m)
    (fun i => bandErrAll (η - (-1) * xa) (α - 2 * β * xa) β c K (xb - xa) ε εA (j + i) R m)
    (fun i _ => lemma55_band_all _ _ β c K (xb - xa) ε εA (j + i) R m hβ hK (by linarith) hε hεA)
  exact xmoment_shifted_of η α β (-1) c K xa xb _ j r _ h

end ThreeTen
end DirichletDivisor
