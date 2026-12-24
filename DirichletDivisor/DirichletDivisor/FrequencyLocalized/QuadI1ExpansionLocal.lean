module

public import DirichletDivisor.FrequencyLocalized.QuadIbp

@[expose] public section

set_option linter.style.whitespace false

/-!
# The `x`-expansion under a window-local lower bound

`quad_D_lower_box` derives `δ ≤ |(α₁-θy) - 2βx|` from the crude global condition
`δ + Y + 2|β|w ≤ |α₁|`, which forces the window to sit near the origin relative to the pole.  On the
paper's `I₁` region the relevant fact is instead `|α₁ - θy| ≥ D` on the window, with no constraint
relating `|y|` to `|α₁|`.

These are the same three steps (`quad_D_lower_box`, `quad_halfline_expansion_box`,
`quad_I1_expansion`) with the window-local hypothesis `δ + 2|β|w ≤ |α₁ - θy|` in place of the global
one.  Only the triangle-inequality step changes; the expansion itself is unchanged.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem quad_D_lower_local (α1 θ β y x w δ : ℝ) (hx0 : 0 ≤ x) (hxw : x ≤ w)
    (hloc : δ + 2 * |β| * w ≤ |α1 - θ * y|) :
    δ ≤ ‖((α1 - θ * y : ℝ) : ℂ) - 2 * (β : ℂ) * (x : ℂ)‖ := by
  have hc : ((α1 - θ * y : ℝ) : ℂ) - 2 * (β : ℂ) * (x : ℂ) =
      (((α1 - θ * y) - 2 * β * x : ℝ) : ℂ) := by push_cast; ring
  rw [hc, Complex.norm_real, Real.norm_eq_abs]
  have h2 : |2 * β * x| ≤ 2 * |β| * w := by
    rw [abs_mul, abs_mul, abs_of_nonneg hx0, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
    nlinarith [mul_le_mul_of_nonneg_left hxw (abs_nonneg β)]
  have h3 : |α1 - θ * y| - |2 * β * x| ≤ |(α1 - θ * y) - 2 * β * x| :=
    abs_sub_abs_le_abs_sub _ _
  linarith

theorem quad_halfline_expansion_local (α1 θ β w y δ : ℝ) (hw : 0 ≤ w) (hδ : 0 < δ)
    (hloc : δ + 2 * |β| * w ≤ |α1 - θ * y|) (R : ℕ) :
    ‖(∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) -
        ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
          (quadIbpK (α1 - θ * y) β (quadIbpH (α1 - θ * y) β) r w *
              quadPhase (α1 - θ * y) β (w : ℂ) -
            quadIbpK (α1 - θ * y) β (quadIbpH (α1 - θ * y) β) r 0 *
              quadPhase (α1 - θ * y) β ((0 : ℝ) : ℂ))‖ ≤
      ‖quadIbpC β R‖ / δ ^ (2 * R) * w :=
  quad_halfline_expansion (α1 - θ * y) β w δ hw hδ
    (fun x hx => quad_D_lower_local α1 θ β y x w δ hx.1 hx.2 hloc) R

/-- **Window-local `I₁` `y`-integral of the `x`-expansion.** -/
theorem quad_I1_expansion_local (α1 θ β w δ B a b : ℝ) (wt : ℝ → ℂ)
    (hab : a ≤ b) (hw : 0 ≤ w) (hδ : 0 < δ)
    (hloc : ∀ y ∈ Set.Icc a b, δ + 2 * |β| * w ≤ |α1 - θ * y|) (R : ℕ)
    (hwt : ∀ y ∈ Set.Icc a b, ‖wt y‖ ≤ B)
    (hi1 : IntervalIntegrable
      (fun y => wt y * ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ))
      MeasureTheory.volume a b)
    (hi2 : IntervalIntegrable
      (fun y => wt y * ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
          (quadIbpK (α1 - θ * y) β (quadIbpH (α1 - θ * y) β) r w *
              quadPhase (α1 - θ * y) β (w : ℂ) -
            quadIbpK (α1 - θ * y) β (quadIbpH (α1 - θ * y) β) r 0 *
              quadPhase (α1 - θ * y) β ((0 : ℝ) : ℂ)))
      MeasureTheory.volume a b) :
    ‖(∫ y in a..b, wt y * ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) -
        ∫ y in a..b, wt y * ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
          (quadIbpK (α1 - θ * y) β (quadIbpH (α1 - θ * y) β) r w *
              quadPhase (α1 - θ * y) β (w : ℂ) -
            quadIbpK (α1 - θ * y) β (quadIbpH (α1 - θ * y) β) r 0 *
              quadPhase (α1 - θ * y) β ((0 : ℝ) : ℂ))‖ ≤
      B * (‖quadIbpC β R‖ / δ ^ (2 * R) * w) * (b - a) := by
  rw [← intervalIntegral.integral_sub hi1 hi2]
  refine le_trans (intervalIntegral.norm_integral_le_of_norm_le_const
    (C := B * (‖quadIbpC β R‖ / δ ^ (2 * R) * w)) ?_) (le_of_eq ?_)
  · intro y hy
    beta_reduce
    rw [Set.uIoc_of_le hab] at hy
    have hy' : y ∈ Set.Icc a b := ⟨hy.1.le, hy.2⟩
    have hexp := quad_halfline_expansion_local α1 θ β w y δ hw hδ (hloc y hy') R
    rw [← mul_sub, norm_mul]
    exact mul_le_mul (hwt y hy') hexp (norm_nonneg _)
      (le_trans (norm_nonneg _) (hwt y hy'))
  · rw [abs_of_nonneg (sub_nonneg.mpr hab)]

end ThreeTen
end DirichletDivisor
