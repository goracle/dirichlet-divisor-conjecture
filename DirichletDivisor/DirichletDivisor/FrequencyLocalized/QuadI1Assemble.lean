module

public import DirichletDivisor.FrequencyLocalized.QuadIbp
public import DirichletDivisor.FrequencyLocalized.QuadAiryPolyWeight

@[expose] public section


namespace DirichletDivisor
namespace ThreeTen

/-- **One I1 boundary term, fully evaluated.**  With weight `y^j e(φ(y))`, the `y`-integral of the
boundary term `k_r(x0) ψ(x0)` at `α := α1 - θ y` equals `(c_r/2πi) Σ coef' u ∫ airyPhaseTerm (u+j)`
for the shifted phase `(η3 - θ x0, η0 + α1 x0 - β x0²)`, up to an explicit Taylor error. -/
theorem quad_bdy_y_eval (c η4 η3 η0 α1 θ β x0 a b Y : ℝ) (hab : a ≤ b)
    (hα : α1 - 2 * β * x0 ≠ 0) (hθ : |θ| = 1) (hy : ∀ y ∈ Set.Icc a b, |y| ≤ Y)
    (hY0 : 0 ≤ Y) (hY : Y ≤ |α1 - 2 * β * x0| / 2) (r m j : ℕ) :
    ∃ (m' : ℕ) (coef' : ℕ → ℂ),
      ‖(∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β x0 r y) -
          (quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)) * ∑ u ∈ Finset.range m',
            coef' u * ∫ y in a..b,
              airyPhaseTerm c η4 (η3 + (-(θ * x0))) (η0 + (α1 * x0 - β * x0 ^ 2)) (u + j) y‖ ≤
        (‖quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)‖ *
          (Y ^ j * (((2 * r + 1 : ℕ) : ℝ) * (4 / |α1 - 2 * β * x0|) ^ (2 * r + 1 - 1) *
            (2 * (Y / |α1 - 2 * β * x0|) ^ m / |α1 - 2 * β * x0|)))) * (b - a) := by
  obtain ⟨m', coef', h⟩ := airy_boundary_y_eval c η4 η3 η0 (-(θ * x0)) (α1 * x0 - β * x0 ^ 2)
    a b (α1 - 2 * β * x0) θ Y (quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)) hab hα hθ hy hY0 hY
    (2 * r + 1) m j
  refine ⟨m', coef', ?_⟩
  have hpt : ∀ y : ℝ, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β x0 r y =
      ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
        (quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I) *
          (1 / (((α1 - 2 * β * x0 : ℝ) : ℂ) - (θ : ℂ) * (y : ℂ))) ^ (2 * r + 1) *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((((-(θ * x0) : ℝ)) : ℂ) * (y : ℂ) + (((α1 * x0 - β * x0 ^ 2 : ℝ)) : ℂ)))) := by
    intro y
    unfold quadBdy
    rw [quad_boundary_term_eq]
  simp_rw [hpt]
  exact h

end ThreeTen
end DirichletDivisor
