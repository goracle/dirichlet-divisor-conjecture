module

public import DirichletDivisor.FrequencyLocalized.AiryCloseRoots

@[expose] public section

set_option linter.style.whitespace false

/-!
# Roots of `φ'` from the discriminant (dispatcher for the Airy integral `(5.27)`)

For `φ'(y) = 3c y² + 2η₄ y + η₃` with `c ≠ 0` and discriminant `Δ := η₄² - 3cη₃ ≥ 0`, the roots are
`r_{1,2} = -η₄/(3c) ∓ √Δ/(3|c|)`, in the parametrization `η₄ = -3c(r₁+r₂)/2`, `η₃ = 3c r₁ r₂`
used by all the `AiryTwoRootStretch` / `AiryCloseRoots` lemmas.  The root separation is
`r₂ - r₁ = 2√Δ/(3|c|)`, which is `≤ 2d` exactly when `√Δ ≤ 3|c|d` (the close-roots regime).
-/

namespace DirichletDivisor
namespace ThreeTen

theorem airy_roots_of_disc (c η4 η3 : ℝ) (hc : c ≠ 0) (hD : 0 ≤ η4 ^ 2 - 3 * c * η3) :
    ∃ r1 r2 : ℝ, r1 ≤ r2 ∧ η4 = -(3 * c * (r1 + r2) / 2) ∧ η3 = 3 * c * (r1 * r2) ∧
      r2 - r1 = 2 * (Real.sqrt (η4 ^ 2 - 3 * c * η3) / (3 * |c|)) := by
  have hcp : 0 < |c| := abs_pos.2 hc
  set h : ℝ := Real.sqrt (η4 ^ 2 - 3 * c * η3) / (3 * |c|) with hh
  set m : ℝ := -η4 / (3 * c) with hm
  have h0 : 0 ≤ h := by positivity
  have hm1 : 3 * c * m = -η4 := by rw [hm]; field_simp
  have hh2 : h ^ 2 = (η4 ^ 2 - 3 * c * η3) / (9 * c ^ 2) := by
    rw [hh, div_pow, Real.sq_sqrt hD, mul_pow, sq_abs]
    ring
  have hm2 : m ^ 2 = η4 ^ 2 / (9 * c ^ 2) := by
    rw [hm, div_pow, mul_pow]
    ring_nf
  refine ⟨m - h, m + h, by linarith, ?_, ?_, by ring⟩
  · linarith
  · have e : (m - h) * (m + h) = m ^ 2 - h ^ 2 := by ring
    rw [e, hh2, hm2]
    field_simp
    ring

end ThreeTen
end DirichletDivisor
