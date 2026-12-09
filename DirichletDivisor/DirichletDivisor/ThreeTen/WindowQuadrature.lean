module

public import DirichletDivisor.ThreeTen.Quadrature

set_option linter.style.whitespace false

@[expose] public section

/-!
# The boundary-band window integral by certified quadrature

For a saddle near the `a = Y` endpoint, the window integrand `g = w · e(F)` (with
`w = χφ` vanishing off `(a, a + nη)`) is integrated by the composite trapezoid rule.

* `window_trap` : `‖∫_ℝ g − Σ_{i<n} η (g(a+iη) + g(a+(i+1)η))/2‖ ≤ n η³ C / 8`, where `C`
  bounds `‖g''‖` on `[a, a + nη]`.

This supplies `(Wmain, εW)` for `row_assembly` in the band.  The bound on `g''` from the
phase velocity across the window is part of the concrete instantiation (next step).
-/

namespace DirichletDivisor
namespace ThreeTen

open Complex intervalIntegral MeasureTheory

/-- **Band window by trapezoid.** -/
theorem window_trap (g g' g'' : ℝ → ℂ) (a η C : ℝ) (n : ℕ) (hη : 0 ≤ η)
    (hg : ∀ t ∈ Set.Icc a (a + n * η), HasDerivAt g (g' t) t)
    (hg' : ∀ t ∈ Set.Icc a (a + n * η), HasDerivAt g' (g'' t) t)
    (hc'' : ContinuousOn g'' (Set.Icc a (a + n * η)))
    (hC : ∀ t ∈ Set.Icc a (a + n * η), ‖g'' t‖ ≤ C)
    (hsupp : ∀ x, x ≤ a ∨ a + n * η ≤ x → g x = 0) :
    ‖(∫ x, g x)
        - ∑ i ∈ Finset.range n, (η : ℂ) * (g (a + i * η) + g (a + (i + 1) * η)) / 2‖
      ≤ n * (η ^ 3 * C / 8) := by
  have hle : a ≤ a + n * η := by
    have : (0 : ℝ) ≤ n * η := mul_nonneg (Nat.cast_nonneg n) hη
    linarith
  have hfull : ∫ x in a..a + n * η, g x = ∫ x, g x := by
    rw [intervalIntegral.integral_of_le hle]
    apply setIntegral_eq_integral_of_forall_compl_eq_zero
    intro x hx
    apply hsupp
    rw [Set.mem_Ioc, not_and_or, not_lt, not_le] at hx
    rcases hx with h | h
    · exact Or.inl h
    · exact Or.inr h.le
  rw [← hfull]
  exact trap_composite g g' g'' a η (a + n * η) C hη hg hg' hc'' hC n le_rfl

end ThreeTen
end DirichletDivisor
