module

public import DirichletDivisor.FrequencyLocalized.QuadExpTaylor
public import DirichletDivisor.FrequencyLocalized.MordellEdgeMoment

@[expose] public section

set_option linter.style.whitespace false

/-!
# Shifted windows (WP2/WP4 assembly)

A window `[xa, xb]` with weight `(x - xa)^r` reduces to `[0, w]` with weight `x'^r` by `x = xa + x'`:
`quadPhase a β (xa + x') = quadPhase a β xa · quadPhase (a - 2β xa) β x'`, and the `y`-dependent constant
`quadPhase (α - θy) β xa` is absorbed in the Airy phase (shift `η ↦ η - θ xa`).
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem quadPhase_add_shift (a β xa x' : ℝ) :
    quadPhase a β ((xa + x' : ℝ) : ℂ) =
      quadPhase a β (xa : ℂ) * quadPhase (a - 2 * β * xa) β (x' : ℂ) := by
  unfold quadPhase
  rw [← Complex.exp_add]
  congr 1
  push_cast
  ring

theorem airyPhaseTerm_const_factor (c η4 η3 η0 : ℝ) (j : ℕ) (y : ℝ) :
    airyPhaseTerm c η4 η3 η0 j y =
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (η0 : ℂ)) * airyPhaseTerm c η4 η3 0 j y := by
  unfold airyPhaseTerm
  have : Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η4 : ℂ) * (y : ℂ) ^ 2 +
      (η3 : ℂ) * (y : ℂ) + (η0 : ℂ))) =
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (η0 : ℂ)) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η4 : ℂ) * (y : ℂ) ^ 2 +
          (η3 : ℂ) * (y : ℂ) + ((0 : ℝ) : ℂ))) := by
    rw [← Complex.exp_add]; congr 1; push_cast; ring
  rw [this]; ring

theorem norm_exp_two_pi_I_mul_real (t : ℝ) :
    ‖Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (t : ℂ))‖ = 1 := by
  rw [Complex.norm_exp]
  simp

theorem xmoment_outer_shifted (η α β θ c K xa xb δ : ℝ) (j r : ℕ)
    (hβ : 0 < β) (hK : 0 ≤ K) (hxab : xa ≤ xb) (hθ : θ < 0) (hδ : 0 < δ) :
    ∃ v : ℂ, ‖(∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 η 0 j y *
        ∫ x in xa..xb, ((x - xa : ℝ) : ℂ) ^ r * quadPhase (α - θ * y) β (x : ℂ)) - v‖ ≤ δ := by
  set ec : ℂ := Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * xa - β * xa ^ 2 : ℝ) : ℂ)) with hec
  have hec1 : ‖ec‖ = 1 := norm_exp_two_pi_I_mul_real _
  obtain ⟨v, hv⟩ := xmoment_outer_approx (η - θ * xa) (α - 2 * β * xa) β θ c K (xb - xa) δ j r
    hβ hK (by linarith) hθ hδ
  refine ⟨ec * v, ?_⟩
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

theorem quadPhase_sub_shift (a β xb t : ℝ) :
    quadPhase a β ((xb - t : ℝ) : ℂ) =
      quadPhase a β (xb : ℂ) * quadPhase (2 * β * xb - a) β (t : ℂ) := by
  unfold quadPhase
  rw [← Complex.exp_add]
  congr 1
  push_cast
  ring

/-- The reflected window: weight `(xb - x)^r` on `[xa, xb]` with a *positive* slope parameter `θ > 0`. -/
theorem xmoment_outer_reflected (η α β θ c K xa xb δ : ℝ) (j r : ℕ)
    (hβ : 0 < β) (hK : 0 ≤ K) (hxab : xa ≤ xb) (hθ : 0 < θ) (hδ : 0 < δ) :
    ∃ v : ℂ, ‖(∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 η 0 j y *
        ∫ x in xa..xb, ((xb - x : ℝ) : ℂ) ^ r * quadPhase (α - θ * y) β (x : ℂ)) - v‖ ≤ δ := by
  set ec : ℂ := Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * xb - β * xb ^ 2 : ℝ) : ℂ)) with hec
  have hec1 : ‖ec‖ = 1 := norm_exp_two_pi_I_mul_real _
  obtain ⟨v, hv⟩ := xmoment_outer_approx (η - θ * xb) (2 * β * xb - α) β (-θ) c K (xb - xa) δ j r
    hβ hK (by linarith) (by linarith) hδ
  refine ⟨ec * v, ?_⟩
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

end ThreeTen
end DirichletDivisor
