module

public import DirichletDivisor.FrequencyLocalized.QuadFresnelTail

@[expose] public section

set_option linter.style.whitespace false

/-!
# First-order value of the half-line integral for `a < 0` (Hiary Lemma 5.5)

For `a < 0` the quadratic factor `e(a²/(4β))` cancels the Gaussian phase `φ(s) = e(-βs²)`
at `s = -a/(2β)`, so the Fresnel tail expansion becomes the clean statement
`V(a,β) = ∫₀^∞ e(ax - βx²) dx = 1/(2πi·(-a)) + O(β/|a|³)`.
-/

open Complex MeasureTheory intervalIntegral Filter Topology

namespace DirichletDivisor
namespace ThreeTen

/-- `‖e(a²/(4β))‖ = 1`. -/
theorem quadHalfLine_phase_norm (a β : ℝ) :
    ‖Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (((a ^ 2 / (4 * β) : ℝ)) : ℂ))‖ = 1 := by
  rw [show (2 * (Real.pi : ℂ) * Complex.I * (((a ^ 2 / (4 * β) : ℝ)) : ℂ)) =
      (((2 * Real.pi * (a ^ 2 / (4 * β)) : ℝ)) : ℂ) * Complex.I by push_cast; ring]
  exact Complex.norm_exp_ofReal_mul_I _

/-- The cancellation `e(a²/(4β)) · e(-β s²) = 1` at `s = -a/(2β)`. -/
theorem quadHalfLine_phase_cancel (a β : ℝ) (hβ : 0 < β) :
    Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (((a ^ 2 / (4 * β) : ℝ)) : ℂ)) *
        quadPhase 0 β (((-a / (2 * β) : ℝ)) : ℂ) = 1 := by
  unfold quadPhase
  rw [← Complex.exp_add]
  have hb : (β : ℂ) ≠ 0 := by exact_mod_cast hβ.ne'
  convert Complex.exp_zero using 2
  push_cast
  field_simp
  ring

/-- **First-order half-line value for `a < 0`.**  With `s = -a/(2β)`,
`‖V(a,β) - 1/(2πi(-a))‖ ≤ 2 (4πβ)⁻² / s³`. -/
theorem quadHalfLineValue_neg_first_order (a β : ℝ) (hβ : 0 < β) (ha : a < 0) :
    ‖quadHalfLineValue a β -
        1 / (2 * (Real.pi : ℂ) * Complex.I * ((-a : ℝ) : ℂ))‖ ≤
      2 * (1 / (4 * Real.pi * β) ^ 2) / (-a / (2 * β)) ^ 3 := by
  set s : ℝ := -a / (2 * β) with hs
  have hspos : 0 < s := by
    rw [hs]
    have : 0 < -a := by linarith
    positivity
  set E0 : ℂ := Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (((a ^ 2 / (4 * β) : ℝ)) : ℂ))
    with hE0
  have hτ : a / (2 * β) = -s := by rw [hs]; ring
  have hV : quadHalfLineValue a β = E0 * (fresnelInf β - fresnelPrim β s) := by
    rw [quadHalfLineValue_eq, hτ, fresnelPrim_neg, ← sub_eq_add_neg]
  have hcancel : E0 * quadPhase 0 β (s : ℂ) = 1 := quadHalfLine_phase_cancel a β hβ
  have hK := fresnelK_ne_zero β hβ
  have hs0 : (s : ℂ) ≠ 0 := by exact_mod_cast hspos.ne'
  have hKs : fresnelK β * (s : ℂ) = 2 * (Real.pi : ℂ) * Complex.I * ((-a : ℝ) : ℂ) := by
    unfold fresnelK
    rw [hs]
    have hb : (β : ℂ) ≠ 0 := by exact_mod_cast hβ.ne'
    push_cast
    field_simp
    ring
  have hmain : quadHalfLineValue a β -
      1 / (2 * (Real.pi : ℂ) * Complex.I * ((-a : ℝ) : ℂ)) =
      E0 * ((fresnelInf β - fresnelPrim β s) -
        quadPhase 0 β (s : ℂ) / (fresnelK β * (s : ℂ))) := by
    have h1 : E0 * (quadPhase 0 β (s : ℂ) / (fresnelK β * (s : ℂ))) =
        1 / (fresnelK β * (s : ℂ)) := by
      rw [← mul_div_assoc, hcancel]
    rw [hV, ← hKs]
    linear_combination h1
  rw [hmain, norm_mul, quadHalfLine_phase_norm, one_mul]
  have h := fresnelInf_sub_prim_first_order β s hβ hspos
  have hn : ‖1 / fresnelK β ^ 2‖ = 1 / (4 * Real.pi * β) ^ 2 := by
    rw [norm_div, norm_one, norm_pow, fresnelK_norm β hβ]
  rw [hn] at h
  exact h

/-- The cancellation `e(a²/(4β)) · e(-β s²) = 1` at `s = a/(2β)`. -/
theorem quadHalfLine_phase_cancel_pos (a β : ℝ) (hβ : 0 < β) :
    Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (((a ^ 2 / (4 * β) : ℝ)) : ℂ)) *
        quadPhase 0 β (((a / (2 * β) : ℝ)) : ℂ) = 1 := by
  unfold quadPhase
  rw [← Complex.exp_add]
  have hb : (β : ℂ) ≠ 0 := by exact_mod_cast hβ.ne'
  convert Complex.exp_zero using 2
  push_cast
  field_simp
  ring

/-- **First-order half-line value for `a > 0`.**  With `s = a/(2β)`,
`‖V(a,β) - (2 e(a²/(4β)) F∞ - 1/(2πi a))‖ ≤ 2 (4πβ)⁻² / s³`: the full Gaussian value
plus the endpoint term. -/
theorem quadHalfLineValue_pos_first_order (a β : ℝ) (hβ : 0 < β) (ha : 0 < a) :
    ‖quadHalfLineValue a β -
        (2 * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (((a ^ 2 / (4 * β) : ℝ)) : ℂ)) *
            fresnelInf β -
          1 / (2 * (Real.pi : ℂ) * Complex.I * (a : ℂ)))‖ ≤
      2 * (1 / (4 * Real.pi * β) ^ 2) / (a / (2 * β)) ^ 3 := by
  set s : ℝ := a / (2 * β) with hs
  have hspos : 0 < s := by rw [hs]; positivity
  set E0 : ℂ := Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (((a ^ 2 / (4 * β) : ℝ)) : ℂ))
    with hE0
  have hV : quadHalfLineValue a β = E0 * (fresnelInf β + fresnelPrim β s) := by
    rw [quadHalfLineValue_eq]
  have hcancel : E0 * quadPhase 0 β (s : ℂ) = 1 := quadHalfLine_phase_cancel_pos a β hβ
  have hK := fresnelK_ne_zero β hβ
  have hs0 : (s : ℂ) ≠ 0 := by exact_mod_cast hspos.ne'
  have hKs : fresnelK β * (s : ℂ) = 2 * (Real.pi : ℂ) * Complex.I * (a : ℂ) := by
    unfold fresnelK
    rw [hs]
    have hb : (β : ℂ) ≠ 0 := by exact_mod_cast hβ.ne'
    push_cast
    field_simp
    ring
  have h1 : E0 * (quadPhase 0 β (s : ℂ) / (fresnelK β * (s : ℂ))) =
      1 / (fresnelK β * (s : ℂ)) := by
    rw [← mul_div_assoc, hcancel]
  have hmain : quadHalfLineValue a β -
      (2 * E0 * fresnelInf β - 1 / (2 * (Real.pi : ℂ) * Complex.I * (a : ℂ))) =
      -(E0 * ((fresnelInf β - fresnelPrim β s) -
        quadPhase 0 β (s : ℂ) / (fresnelK β * (s : ℂ)))) := by
    rw [hV, ← hKs]
    linear_combination (-1 : ℂ) * h1
  rw [hmain, norm_neg, norm_mul, quadHalfLine_phase_norm, one_mul]
  have h := fresnelInf_sub_prim_first_order β s hβ hspos
  have hn : ‖1 / fresnelK β ^ 2‖ = 1 / (4 * Real.pi * β) ^ 2 := by
    rw [norm_div, norm_one, norm_pow, fresnelK_norm β hβ]
  rw [hn] at h
  exact h

end ThreeTen
end DirichletDivisor
