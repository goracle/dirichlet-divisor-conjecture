module

public import DirichletDivisor.FrequencyLocalized.QuadOuterAiry

@[expose] public section

set_option linter.style.whitespace false

/-!
# Recentering the Airy-type integral (5.27)

`∫ y^j e(c y³ + η₄ y² + η₃ y + η₀) dy` over `[a,b]` equals, after `y = y₀ + u`, the integral of
`(y₀+u)^j e(c u³ + η₄' u² + η₃' u + η₀')` over `[a-y₀, b-y₀]`, with
`η₄' = 3 c y₀ + η₄`, `η₃' = 3 c y₀² + 2 η₄ y₀ + η₃`, `η₀' = c y₀³ + η₄ y₀² + η₃ y₀ + η₀`.
Choosing `y₀` at the stationary point (`η₃' = 0`) brings the cubic phase to the shape handled by
`saddle_total_error` (`c u³ ± β u²`).
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem airyPhaseTerm_recentre_pt (c η4 η3 η0 y0 : ℝ) (j : ℕ) (u : ℝ) :
    airyPhaseTerm c η4 η3 η0 j (y0 + u) =
      (((y0 + u : ℝ) : ℂ) ^ j) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
          ((c : ℂ) * (u : ℂ) ^ 3 + ((3 * c * y0 + η4 : ℝ) : ℂ) * (u : ℂ) ^ 2 +
            ((3 * c * y0 ^ 2 + 2 * η4 * y0 + η3 : ℝ) : ℂ) * (u : ℂ) +
            ((c * y0 ^ 3 + η4 * y0 ^ 2 + η3 * y0 + η0 : ℝ) : ℂ))) := by
  unfold airyPhaseTerm
  congr 2
  push_cast
  ring

theorem airyPhaseTerm_integral_recentre (c η4 η3 η0 y0 : ℝ) (j : ℕ) (a b : ℝ) :
    (∫ y in a..b, airyPhaseTerm c η4 η3 η0 j y) =
      ∫ u in (a - y0)..(b - y0),
        (((y0 + u : ℝ) : ℂ) ^ j) *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((c : ℂ) * (u : ℂ) ^ 3 + ((3 * c * y0 + η4 : ℝ) : ℂ) * (u : ℂ) ^ 2 +
              ((3 * c * y0 ^ 2 + 2 * η4 * y0 + η3 : ℝ) : ℂ) * (u : ℂ) +
              ((c * y0 ^ 3 + η4 * y0 ^ 2 + η3 * y0 + η0 : ℝ) : ℂ))) := by
  have h := intervalIntegral.integral_comp_add_left
    (fun y : ℝ => airyPhaseTerm c η4 η3 η0 j y) y0 (a := a - y0) (b := b - y0)
  rw [show y0 + (a - y0) = a by ring, show y0 + (b - y0) = b by ring] at h
  rw [← h]
  exact intervalIntegral.integral_congr (fun u _ => airyPhaseTerm_recentre_pt c η4 η3 η0 y0 j u)

end ThreeTen
end DirichletDivisor
