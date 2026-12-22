module

public import DirichletDivisor.FrequencyLocalized.QuadOuterSplitBudget

@[expose] public section

set_option linter.style.whitespace false

/-!
# The main term of the outer split is `2 F∞ ·` an Airy integral (5.27)

On the piece where `α - θy` has the sign that keeps the `2 e(a²/4β) F∞` term, the integrand
`y^j e(c y³) · 2 e((α-θy)²/(4β)) F∞` equals `2 F∞ · airyPhaseTerm c η₄ η₃ η₀ j y`
with `η₄ = θ²/(4β)`, `η₃ = -αθ/(2β)`, `η₀ = α²/(4β)`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem quadOuter_mainTerm_pt (α β θ c : ℝ) (hβ : β ≠ 0) (j : ℕ) (y : ℝ) :
    (((y : ℂ) ^ j) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
      (2 * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
          ((((α - θ * y) ^ 2 / (4 * β) : ℝ)) : ℂ)) * fresnelInf β) =
    2 * fresnelInf β *
      airyPhaseTerm c (θ ^ 2 / (4 * β)) (-(α * θ) / (2 * β)) (α ^ 2 / (4 * β)) j y := by
  unfold airyPhaseTerm
  have hβc : (β : ℂ) ≠ 0 := by exact_mod_cast hβ
  have hexp :
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3)) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
          ((((α - θ * y) ^ 2 / (4 * β) : ℝ)) : ℂ)) =
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
        ((c : ℂ) * (y : ℂ) ^ 3 + (((θ ^ 2 / (4 * β) : ℝ)) : ℂ) * (y : ℂ) ^ 2 +
          (((-(α * θ) / (2 * β) : ℝ)) : ℂ) * (y : ℂ) + (((α ^ 2 / (4 * β) : ℝ)) : ℂ))) := by
    rw [← Complex.exp_add]
    congr 1
    push_cast
    field_simp
    ring
  calc
    _ = ((y : ℂ) ^ j) * (Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
          ((c : ℂ) * (y : ℂ) ^ 3)) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
          ((((α - θ * y) ^ 2 / (4 * β) : ℝ)) : ℂ))) * (2 * fresnelInf β) := by ring
    _ = _ := by
      rw [hexp]
      ring

theorem quadOuter_mainTerm_integral (α β θ c : ℝ) (hβ : β ≠ 0) (j : ℕ) (a b : ℝ) :
    ∫ y in a..b,
        (((y : ℂ) ^ j) *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
          (2 * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
              ((((α - θ * y) ^ 2 / (4 * β) : ℝ)) : ℂ)) * fresnelInf β) =
      2 * fresnelInf β *
        ∫ y in a..b,
          airyPhaseTerm c (θ ^ 2 / (4 * β)) (-(α * θ) / (2 * β)) (α ^ 2 / (4 * β)) j y := by
  rw [← intervalIntegral.integral_const_mul]
  exact intervalIntegral.integral_congr (fun y _ => quadOuter_mainTerm_pt α β θ c hβ j y)

end ThreeTen
end DirichletDivisor
