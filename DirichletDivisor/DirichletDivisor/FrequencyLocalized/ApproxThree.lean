module

public import DirichletDivisor.FrequencyLocalized.ApproxPartition

@[expose] public section

set_option linter.style.whitespace false

/-!
# Three adjacent windows, and degenerate windows

The `y`-split produces three adjacent windows whose approximations must be combined, and whose outer
two may be degenerate (`ysplit_closed`'s bounds are conditional on non-degeneracy).  A degenerate
window contributes nothing: its integral is zero, so any non-negative bound holds.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- A degenerate window is approximable with any non-negative error. -/
theorem approx_degenerate (f : ℝ → ℂ) (a : ℝ) (e : ℝ) (he : 0 ≤ e) :
    ∃ v : ℂ, ‖(∫ y in a..a, f y) - v‖ ≤ e := by
  refine ⟨0, ?_⟩
  rw [intervalIntegral.integral_same]
  simpa using he

/-- A window that is approximable when non-degenerate is approximable outright. -/
theorem approx_window_or_degenerate (f : ℝ → ℂ) (a b e : ℝ) (hab : a ≤ b) (he : 0 ≤ e)
    (h : a < b → ∃ v : ℂ, ‖(∫ y in a..b, f y) - v‖ ≤ e) :
    ∃ v : ℂ, ‖(∫ y in a..b, f y) - v‖ ≤ e := by
  rcases hab.lt_or_eq with hlt | heq
  · exact h hlt
  · subst heq
    exact approx_degenerate f a e he

/-- **Three adjacent windows.** -/
theorem approx_three_adjacent (f : ℝ → ℂ) (A M1 M2 B : ℝ) (e1 e2 e3 : ℝ)
    (hint1 : IntervalIntegrable f MeasureTheory.volume A M1)
    (hint2 : IntervalIntegrable f MeasureTheory.volume M1 M2)
    (hint3 : IntervalIntegrable f MeasureTheory.volume M2 B)
    (h1 : ∃ v : ℂ, ‖(∫ y in A..M1, f y) - v‖ ≤ e1)
    (h2 : ∃ v : ℂ, ‖(∫ y in M1..M2, f y) - v‖ ≤ e2)
    (h3 : ∃ v : ℂ, ‖(∫ y in M2..B, f y) - v‖ ≤ e3) :
    ∃ v : ℂ, ‖(∫ y in A..B, f y) - v‖ ≤ e1 + e2 + e3 := by
  obtain ⟨v1, hv1⟩ := h1
  obtain ⟨v2, hv2⟩ := h2
  obtain ⟨v3, hv3⟩ := h3
  refine ⟨v1 + v2 + v3, ?_⟩
  have hadd1 := intervalIntegral.integral_add_adjacent_intervals
    (μ := MeasureTheory.volume) hint1 hint2
  have hadd2 := intervalIntegral.integral_add_adjacent_intervals
    (μ := MeasureTheory.volume) (hint1.trans hint2) hint3
  rw [← hadd2, ← hadd1]
  have e : (∫ y in A..M1, f y) + (∫ y in M1..M2, f y) + (∫ y in M2..B, f y) -
      (v1 + v2 + v3) =
      ((∫ y in A..M1, f y) - v1) + ((∫ y in M1..M2, f y) - v2) +
        ((∫ y in M2..B, f y) - v3) := by ring
  rw [e]
  calc ‖((∫ y in A..M1, f y) - v1) + ((∫ y in M1..M2, f y) - v2) +
        ((∫ y in M2..B, f y) - v3)‖
      ≤ ‖((∫ y in A..M1, f y) - v1) + ((∫ y in M1..M2, f y) - v2)‖ +
          ‖(∫ y in M2..B, f y) - v3‖ := norm_add_le _ _
    _ ≤ (‖(∫ y in A..M1, f y) - v1‖ + ‖(∫ y in M1..M2, f y) - v2‖) +
          ‖(∫ y in M2..B, f y) - v3‖ := by
        exact add_le_add_right (norm_add_le _ _) _
    _ ≤ e1 + e2 + e3 := by
        have := add_le_add (add_le_add hv1 hv2) hv3
        linarith

end ThreeTen
end DirichletDivisor
