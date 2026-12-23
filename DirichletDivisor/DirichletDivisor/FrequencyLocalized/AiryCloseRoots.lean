module

public import DirichletDivisor.FrequencyLocalized.AiryIntervalEval
public import DirichletDivisor.FrequencyLocalized.AiryTwoRootStretch

@[expose] public section

set_option linter.style.whitespace false

/-!
# Two close real roots (near-degenerate saddle, `β < L/π`)

When the roots `r₁ ≤ r₂` of `φ'` are close, one does not need a saddle evaluation: the window
`[r₁ - d, r₂ + d]` is bounded trivially (length `r₂ - r₁ + 2d`) and the two outer stretches are
bounded by the van der Corput first-derivative bound (`airy_stretch_left/right`).  Combined with
`airy_no_saddle_any` (no real roots), the double-root bounds, and `airy_eval_real_saddle_regime`
(`β ≥ max 1 (L/π)`), this dispatches the whole discriminant range.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- **Two close roots, trivial window.** -/
theorem airy_close_roots_bound (c η4 η3 η0 r1 r2 d A B : ℝ) (j : ℕ) (hc : c ≠ 0)
    (hη4 : η4 = -(3 * c * (r1 + r2) / 2)) (hη3 : η3 = 3 * c * (r1 * r2))
    (hd : 0 < d) (hr : r1 ≤ r2) (hA : 0 ≤ A) (hAl : A ≤ r1 - d) (hB : r2 + d ≤ B) :
    ‖∫ y in A..B, airyPhaseTerm c η4 η3 η0 j y‖ ≤
      2 * (r1 - d) ^ j * (3 / (2 * Real.pi * (3 * |c| * d ^ 2))) +
      (r2 + d) ^ j * (r2 - r1 + 2 * d) +
      2 * B ^ j * (3 / (2 * Real.pi * (3 * |c| * d ^ 2))) := by
  have hcont := airyPhaseTerm_continuous c η4 η3 η0 j
  have hI : ∀ x y : ℝ, IntervalIntegrable (airyPhaseTerm c η4 η3 η0 j)
      MeasureTheory.volume x y := fun x y => hcont.intervalIntegrable x y
  have hmid : r1 - d ≤ r2 + d := by linarith
  have hsplit : (∫ y in A..B, airyPhaseTerm c η4 η3 η0 j y) =
      (∫ y in A..(r1 - d), airyPhaseTerm c η4 η3 η0 j y) +
      (∫ y in (r1 - d)..(r2 + d), airyPhaseTerm c η4 η3 η0 j y) +
      (∫ y in (r2 + d)..B, airyPhaseTerm c η4 η3 η0 j y) := by
    have e1 := intervalIntegral.integral_add_adjacent_intervals (hI A (r1 - d)) (hI (r1 - d) (r2 + d))
    have e2 := intervalIntegral.integral_add_adjacent_intervals (hI A (r2 + d)) (hI (r2 + d) B)
    rw [← e2, ← e1]
  have hL := airy_stretch_left c η4 η3 η0 r1 r2 d A (r1 - d) j hc hη4 hη3 hd hr hA hAl le_rfl
  have hR := airy_stretch_right c η4 η3 η0 r1 r2 d (r2 + d) B j hc hη4 hη3 hd hr
    (by linarith [hA, hAl, hd, hmid]) (by linarith) le_rfl
  have hM := airy_trivial_bound c η4 η3 η0 (r1 - d) (r2 + d) j hmid (by linarith)
  have hM' : ‖∫ y in (r1 - d)..(r2 + d), airyPhaseTerm c η4 η3 η0 j y‖ ≤
      (r2 + d) ^ j * (r2 - r1 + 2 * d) := by
    refine hM.trans (le_of_eq ?_)
    ring
  have hR' : ‖∫ y in (r2 + d)..B, airyPhaseTerm c η4 η3 η0 j y‖ ≤
      2 * B ^ j * (3 / (2 * Real.pi * (3 * |c| * d ^ 2))) := hR
  rw [hsplit]
  have h3 := norm_add3_le' (∫ y in A..(r1 - d), airyPhaseTerm c η4 η3 η0 j y)
    (∫ y in (r1 - d)..(r2 + d), airyPhaseTerm c η4 η3 η0 j y)
    (∫ y in (r2 + d)..B, airyPhaseTerm c η4 η3 η0 j y)
  linarith

end ThreeTen
end DirichletDivisor
